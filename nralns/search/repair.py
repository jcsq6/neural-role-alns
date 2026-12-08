"""Learned repair decode under a frozen encode (Appendix C.1, Eq. (C.1)).

The sequential insertion decode of the repair head used in backbone pretraining: after a destroy
operator removes a set of customers, the head scores (customer, insertion-slot)
pairs and inserts one customer per step until the set is empty. Every node, route
and search embedding is read frozen at the pre-destroy encode; only the slot list,
the exact insertion deltas and the four partial-solution scalars refresh after each
insertion.

:class:`BatchedRepairDecoder` advances a group of rollouts in lockstep, scoring every
active rollout's candidates in one :class:`~nralns.model.RepairHead` call per step.
Backbone pretraining trains through it (sampling decode, cost anchor Eq. (C.2)) and
selects checkpoints with it (greedy decode); the learned-repair evaluation cells run it inside the
search loop. The segmented selection / log-likelihood primitives live in
:mod:`nralns.model`; this module owns the candidate model, the exact insertion delta, the
edge-state lookup for slots and the decode diagnostics pretraining logs.

A slot is capacity-feasible under the double-precision load check of
:func:`_repair_gap_ids_batch`; a rollout's ``capacity_slack`` (the capacity tolerance of
``nralns evaluate --capacity-tolerance-q``, ``0.5 / Q``) relaxes it so that every route
whose integer demands sum exactly to ``Q`` can be rebuilt. Pretraining never sets it.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
from torch import Tensor
from torch_geometric.utils import scatter, softmax

from ..graph import N_RELATIONS, EdgeClass, EdgeSlots, Relation, edge_geom
from ..instance import CVRPInstance
from ..model import (
    ALNSPolicy,
    SharedRepr,
    segment_argmax,
    segment_log_prob,
    segment_select,
)
from .operators import load_limit
from .state import Snapshot


def _long(seq: list[int], device: torch.device) -> Tensor:
    """1-D int64 tensor on ``device`` from a Python int list.

    ``np.asarray`` + ``from_numpy`` is materially cheaper per call than
    ``torch.tensor(list)`` in the repair decode's per-step hot path.
    """
    return torch.from_numpy(np.asarray(seq, dtype=np.int64)).to(device)


# ---------------------------------------------------------------------------
# Working-solution structs
# ---------------------------------------------------------------------------
@dataclass
class _Route:
    """A working route during repair. ``rid`` is the pre-destroy route id (whose
    frozen token g_r is reused) or ``None`` for a route opened during repair."""

    rid: int | None
    seq: list[int]
    load: float


@dataclass
class _Candidate:
    """One feasible (customer, insertion-slot) pair the repair head scores in a step.

    The slot sits between routed-adjacent endpoints ``a`` and ``b`` (depot = 0).
    When ``route_idx`` indexes the working ``partial`` list, accepting the candidate
    splices ``cust`` in at ``pos`` (between ``a`` and ``b``); when ``route_idx is
    None`` it opens a fresh route for ``cust`` instead. ``rid`` is the pre-destroy
    route id whose frozen token g_r the slot reuses (``None`` -> learned empty-route
    token), independent of ``route_idx`` -- a repair-opened route also carries
    ``rid=None``.

    A step builds a list of these (array-of-structs, readable to enumerate and to
    apply), then converts it to columnar tensors at the single scoring boundary.
    """

    cust: int
    a: int
    b: int
    rid: int | None
    route_idx: int | None
    pos: int

    @property
    def is_open(self) -> bool:
        return self.route_idx is None


# ---------------------------------------------------------------------------
# Working-solution helpers
# ---------------------------------------------------------------------------
def _build_partial(inst: CVRPInstance, routes: list[list[int]],
                   removed: set[int]) -> list[_Route]:
    """The destroyed solution: sigma_0 with ``removed`` spliced out (empty routes dropped)."""
    partial: list[_Route] = []
    for rid, route in enumerate(routes):
        seq = [c for c in route if c not in removed]
        if seq:
            partial.append(_Route(rid=rid, seq=seq, load=sum(inst.demand_of(c) for c in seq)))
    return partial


def _apply_insertion(partial: list[_Route], chosen: _Candidate, inst: CVRPInstance) -> None:
    """Splice the accepted candidate into the working solution (in place).

    Opens a fresh route for ``chosen.cust`` when ``chosen.is_open``; otherwise inserts
    it at ``chosen.pos`` of its route and bumps that route's load.
    """
    if chosen.is_open:
        partial.append(_Route(rid=None, seq=[chosen.cust], load=inst.demand_of(chosen.cust)))
    else:
        route = partial[chosen.route_idx]  # ty:ignore[invalid-argument-type]
        route.seq.insert(chosen.pos, chosen.cust)
        route.load += inst.demand_of(chosen.cust)


def _feasible_gap_ids(dc: float, allowed_c: set[int] | list[int], by_endpoint: list[list[int]],
                      gaps: list[tuple], seen: list[int], stamp: int, limit: float) -> list[int]:
    selected: list[int] = []
    for u in allowed_c:
        for gi in by_endpoint[u]:
            if seen[gi] != stamp:
                seen[gi] = stamp
                if gaps[gi][0] + dc <= limit:                    # capacity-feasible
                    selected.append(gi)
    selected.sort()
    return selected


def _repair_gap_ids_batch(customers: list[int], demands: list[float],
                          allowed: Mapping[int, set[int]] | list[set[int]],
                          by_endpoint: list[list[int]], gaps: list[tuple],
                          distance: np.ndarray, exact_topk: int,
                          capacity_slack: float | None = None,
                          ) -> tuple[list[list[int]], list[int]]:
    """Candidate gaps of every pending customer, plus its feasible-alternative count.

    A customer's candidates are the capacity-feasible gaps touching one of its
    ``allowed`` endpoints (the kNN / former-route union), supplemented by its
    ``exact_topk`` cheapest capacity-feasible routed gaps (exact-delta ties broken by
    gap id), as one list sorted by gap id; the caller adds the always-present
    route-opening slot. ``feasible_count`` counts every capacity-feasible gap plus
    route opening. The all-gap delta / feasibility scan runs in NumPy once for the
    whole pending set.

    A gap is capacity-feasible for customer ``c`` when the route's load (the double sum
    of its customers' float32 demand ratios) plus ``c``'s ratio, in double precision,
    is at most :func:`~nralns.search.operators.load_limit` of ``capacity_slack``:
    ``1 + 1e-9`` by default, which rejects some routes whose integer demands sum
    exactly to the capacity; ``capacity_slack = 0.5 / Q`` (the capacity tolerance)
    accepts every exactly-full route and still rejects every over-full one.
    """
    q = len(customers)
    if q == 0:
        return [], []
    g = len(gaps)
    if g == 0:
        return [[] for _ in customers], [1] * q

    cust = np.asarray(customers, dtype=np.intp)
    dc = np.fromiter((demands[c - 1] for c in customers), dtype=np.float64, count=q)
    load = np.fromiter((gap[0] for gap in gaps), dtype=np.float64, count=g)
    a = np.fromiter((gap[3] for gap in gaps), dtype=np.intp, count=g)
    b = np.fromiter((gap[4] for gap in gaps), dtype=np.intp, count=g)

    limit = load_limit(capacity_slack)
    feasible = load[:, None] + dc[None, :] <= limit
    feasible_count = (feasible.sum(axis=0, dtype=np.int64) + 1).tolist()
    delta = (distance[a[:, None], cust[None, :]]
             + distance[cust[None, :], b[:, None]]
             - distance[a, b][:, None])

    # Repeated argmin; NumPy's first-index tie rule orders by (delta, gap id).
    ranked = np.where(feasible, delta, np.inf)
    top_all: list[list[int]] = [[] for _ in customers]
    columns = np.arange(q, dtype=np.intp)
    for _ in range(min(exact_topk, g)):
        winner = ranked.argmin(axis=0)
        value = ranked[winner, columns]
        valid = np.isfinite(value)
        if not bool(valid.any()):
            break
        valid_columns = columns[valid]
        valid_winners = winner[valid]
        for j, gi in zip(valid_columns.tolist(), valid_winners.tolist()):
            top_all[j].append(gi)
        ranked[valid_winners, valid_columns] = np.inf

    selected_all: list[list[int]] = []
    seen = [0] * g
    for j, c in enumerate(customers):
        stamp = j + 1
        selected = _feasible_gap_ids(
            demands[c - 1], allowed[c], by_endpoint, gaps, seen, stamp, limit)
        for gi in top_all[j]:
            if seen[gi] != stamp:
                seen[gi] = stamp
                selected.append(gi)
        selected.sort()
        selected_all.append(selected)
    return selected_all, feasible_count


def _distance_array(inst: CVRPInstance) -> np.ndarray:
    """Cached float64 host distances for vectorized exact-top-k bookkeeping."""
    distance = inst._cache.get("distance_numpy_f64")
    if distance is None:
        # Exact deltas are ranked in double precision (as Python floats would be),
        # so near-tied candidates keep the scalar reference's order.
        distance = np.asarray(inst.distance.detach().cpu(), dtype=np.float64)
        inst._cache["distance_numpy_f64"] = distance
    return distance


def _enumerate_repair_candidates(snap: Snapshot, partial: list[_Route],
                                 pending: list[int]) -> list[_Candidate]:
    """Feasible (customer, insertion-slot) pairs under the decoder's candidate restriction.

    For every pending customer, the endpoint-restricted slots are supplemented by
    the exact-top-k capacity-feasible routed gaps, plus route opening. The model-free
    baselines (:func:`_repair_baseline_cost`) score this same bounded union.
    """
    candidates: list[_Candidate] = []
    gaps: list[tuple[float, int, int, int, int]] = []
    by_endpoint: list[list[int]] = [[] for _ in range(snap.inst.n_nodes + 1)]
    for ri, r in enumerate(partial):
        full = [0, *r.seq, 0]
        for pos in range(len(r.seq) + 1):
            a, b_end = full[pos], full[pos + 1]
            gi = len(gaps)
            gaps.append((r.load, ri, pos, a, b_end))
            by_endpoint[a].append(gi)
            by_endpoint[b_end].append(gi)
    demand_cache = snap.inst._cache
    demands = demand_cache.get("demand_list")
    if demands is None:
        demands = snap.inst.demand.tolist()
        demand_cache["demand_list"] = demands
    selected_all, _ = _repair_gap_ids_batch(
        pending, demands, snap.allowed_slots, by_endpoint, gaps,
        _distance_array(snap.inst), snap.cfg.repair_exact_topk)
    for c, selected in zip(pending, selected_all):
        for gi in selected:
            _, ri, pos, a, b_end = gaps[gi]
            r = partial[ri]
            candidates.append(_Candidate(c, a, b_end, rid=r.rid, route_idx=ri, pos=pos))
        candidates.append(_Candidate(c, 0, 0, rid=None, route_idx=None, pos=0))  # route-opening
    return candidates


def _cand_delta(cand: _Candidate, dist: Tensor) -> float:
    """Exact insertion cost Delta(a, c, b) of splicing ``cand.cust`` between a and b."""
    return float(dist[cand.a, cand.cust] + dist[cand.cust, cand.b] - dist[cand.a, cand.b])


def _fresh_edge_states(model: ALNSPolicy, inst: CVRPInstance,
                       ua: Tensor, vb: Tensor) -> Tensor:
    """Eq. (4) edge-state init for repair slots whose (a, b) pair carried no slot in A(t).

    The slot is a routed adjacency (RT) under the same-route relation (SR); a depot
    endpoint adds the DEP relation. ``ua``/``vb`` are local endpoint ids on ``inst``.
    """
    device = ua.device
    rho = torch.zeros(len(ua), N_RELATIONS, device=device)
    rho[:, int(Relation.RT)] = 1.0
    rho[:, int(Relation.SR)] = 1.0
    rho[(ua == 0) | (vb == 0), int(Relation.DEP)] = 1.0
    fresh = EdgeSlots(
        q_idx=ua, k_idx=vb,
        cls=torch.full((len(ua),), int(EdgeClass.NN), dtype=torch.long, device=device),
        rho=rho, geom=edge_geom(inst.all_coords(), inst.distance, ua, vb),
    )
    return model.backbone.edge_init(fresh)


# ---------------------------------------------------------------------------
# Repair decode diagnostics
# ---------------------------------------------------------------------------
class SegmentDecodeStats:
    """On-device diagnostics accumulator for a batched, segmented sequential decode.

    Keeps running sums on-device and reduces them to floats once, in :meth:`as_means`,
    so a whole lockstep group's per-step diagnostics cost no per-step host sync. It
    emits the per-decision decode fields plus the score-vs.-``-Delta`` calibration
    diagnostics that backbone pretraining logs. ``n_decisions`` / ``n_open`` are host-side counts
    the apply loop owns.
    """

    def __init__(self, device: torch.device, *, score_clip: float) -> None:
        self.score_clip = score_clip
        self.n_decisions = 0
        self.n_open = 0
        self.n_score_pairs = 0
        self.n_regret_gaps = 0
        self.n_top2 = 0
        self._logp = torch.zeros((), device=device)
        self._entropy = torch.zeros((), device=device)
        self._chosen_p = torch.zeros((), device=device)
        self._max_p = torch.zeros((), device=device)
        self._chosen_delta = torch.zeros((), device=device)
        self._best_delta = torch.zeros((), device=device)
        self._top1_match = torch.zeros((), device=device)
        self._top2_margin = torch.zeros((), device=device)
        self._saturated = torch.zeros((), device=device)
        self._score_min = torch.full((), float("inf"), device=device)
        self._score_max = torch.full((), float("-inf"), device=device)
        self._sum_score = torch.zeros((), device=device)
        self._sum_neg_delta = torch.zeros((), device=device)
        self._sum_score2 = torch.zeros((), device=device)
        self._sum_neg_delta2 = torch.zeros((), device=device)
        self._sum_score_neg_delta = torch.zeros((), device=device)
        self._sum_regret_score = torch.zeros((), device=device)
        self._sum_regret_true = torch.zeros((), device=device)
        self._sum_regret_score2 = torch.zeros((), device=device)
        self._sum_regret_true2 = torch.zeros((), device=device)
        self._sum_regret_cross = torch.zeros((), device=device)
        self._score_chunks: list[Tensor] = []
        self._neg_delta_chunks: list[Tensor] = []

    @staticmethod
    def _safe_corr(n: int, sx: Tensor, sy: Tensor, sx2: Tensor, sy2: Tensor,
                   sxy: Tensor) -> float:
        """Pearson correlation from running sums, returning 0 when undefined."""
        if n < 2:
            return 0.0
        nf = float(n)
        cov = sxy - sx * sy / nf
        vx = sx2 - sx.square() / nf
        vy = sy2 - sy.square() / nf
        denom = (vx.clamp_min(0.0) * vy.clamp_min(0.0)).sqrt()
        if float(denom) <= 1e-12:
            return 0.0
        return float(cov / denom.clamp_min(1e-12))

    @staticmethod
    def _average_ranks(x: Tensor) -> Tensor:
        """Tie-aware ranks in ``[0, n)`` for Spearman correlation."""
        n = x.numel()
        if n == 0:
            return x.new_zeros(0)
        order = torch.argsort(x)
        xs = x[order]
        change = torch.ones(n, dtype=torch.bool, device=x.device)
        change[1:] = xs[1:] != xs[:-1]
        group = change.cumsum(0) - 1
        counts = torch.bincount(group, minlength=int(group[-1]) + 1).to(dtype=x.dtype)
        starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
        avg = starts + (counts - 1.0) * 0.5
        ranks_sorted = avg[group]
        ranks = torch.empty_like(ranks_sorted)
        ranks[order] = ranks_sorted
        return ranks

    def _spearman(self) -> float:
        """Rank correlation between raw scores S and true ``-Delta``."""
        if self.n_score_pairs < 2 or not self._score_chunks:
            return 0.0
        score = torch.cat(self._score_chunks)
        neg_delta = torch.cat(self._neg_delta_chunks)
        sr = self._average_ranks(score)
        dr = self._average_ranks(neg_delta)
        return self._safe_corr(
            score.numel(), sr.sum(), dr.sum(), sr.square().sum(), dr.square().sum(),
            (sr * dr).sum())

    @torch.no_grad()
    def record_step(self, scores: Tensor, logits: Tensor, winner: Tensor, seg: Tensor,
                    num_segments: int, delta: Tensor, cust_seg: Tensor,
                    num_cust: int) -> None:
        """Accumulate one lockstep step's segmented softmax + insertion-delta facts.

        ``scores`` (P,) are raw repair scores ``S``; ``logits`` are the temperature-
        scaled scores used by the softmax policy; ``winner`` (num_segments,) are the
        selected flat indices; ``seg`` (P,) maps candidates to repair decisions;
        ``delta`` (P,) is each candidate's true insertion cost. Besides the policy
        diagnostics it records score-vs.-``-Delta`` calibration, top-1 agreement with
        cheapest insertion, and regret-gap alignment.
        """
        probs = softmax(logits, seg, num_nodes=num_segments)   # per-segment softmax
        self._chosen_p = self._chosen_p + probs[winner].sum()
        self._max_p = self._max_p + scatter(probs, seg, dim=0, dim_size=num_segments, reduce="max").sum()
        self._entropy = self._entropy + scatter(
            -(probs * probs.clamp_min(1e-12).log()), seg, dim=0, dim_size=num_segments, reduce="sum").sum()
        self._logp = self._logp + probs[winner].clamp_min(1e-12).log().sum()
        self._chosen_delta = self._chosen_delta + delta[winner].sum()
        self._best_delta = self._best_delta + scatter(
            delta, seg, dim=0, dim_size=num_segments, reduce="min").sum()
        neg_delta = -delta
        self._score_chunks.append(scores.detach())
        self._neg_delta_chunks.append(neg_delta.detach())
        self.n_score_pairs += int(scores.numel())
        self._sum_score = self._sum_score + scores.sum()
        self._sum_neg_delta = self._sum_neg_delta + neg_delta.sum()
        self._sum_score2 = self._sum_score2 + scores.square().sum()
        self._sum_neg_delta2 = self._sum_neg_delta2 + neg_delta.square().sum()
        self._sum_score_neg_delta = self._sum_score_neg_delta + (scores * neg_delta).sum()
        self._score_min = torch.minimum(self._score_min, scores.min())
        self._score_max = torch.maximum(self._score_max, scores.max())
        self._saturated = self._saturated + (
            scores.abs() >= 0.95 * self.score_clip).sum()

        # Raw-score separation between the two best available actions in each
        # repair decision. Single-alternative decisions are excluded rather than
        # contributing an artificial infinite margin.
        best_action_idx = segment_argmax(scores, seg, num_segments)
        runner = scores.clone()
        runner[best_action_idx] = float("-inf")
        top2_margin = scores[best_action_idx] - scatter(
            runner, seg, dim=0, dim_size=num_segments, reduce="max")
        finite_top2 = torch.isfinite(top2_margin)
        if bool(finite_top2.any()):
            self._top2_margin = self._top2_margin + top2_margin[finite_top2].sum()
            self.n_top2 += int(finite_top2.sum())

        score_best = segment_argmax(scores, seg, num_segments)
        delta_best = segment_argmax(neg_delta, seg, num_segments)
        self._top1_match = self._top1_match + (score_best == delta_best).sum()

        best_score_idx = segment_argmax(scores, cust_seg, num_cust)
        best_score = scores[best_score_idx]
        score_runner = scores.clone()
        score_runner[best_score_idx] = float("-inf")
        learned_gap = best_score - scatter(
            score_runner, cust_seg, dim=0, dim_size=num_cust, reduce="max")

        best_delta_idx = segment_argmax(neg_delta, cust_seg, num_cust)
        best_neg_delta = neg_delta[best_delta_idx]
        delta_runner = neg_delta.clone()
        delta_runner[best_delta_idx] = float("-inf")
        true_gap = best_neg_delta - scatter(
            delta_runner, cust_seg, dim=0, dim_size=num_cust, reduce="max")
        finite = torch.isfinite(learned_gap) & torch.isfinite(true_gap)
        if bool(finite.any()):
            lg = learned_gap[finite]
            tg = true_gap[finite]
            self.n_regret_gaps += int(lg.numel())
            self._sum_regret_score = self._sum_regret_score + lg.sum()
            self._sum_regret_true = self._sum_regret_true + tg.sum()
            self._sum_regret_score2 = self._sum_regret_score2 + lg.square().sum()
            self._sum_regret_true2 = self._sum_regret_true2 + tg.square().sum()
            self._sum_regret_cross = self._sum_regret_cross + (lg * tg).sum()
        self.n_decisions += num_segments

    def record_open(self, n_open: int) -> None:
        """Bump the opened-route count (host-side, from the apply loop)."""
        self.n_open += n_open

    def as_means(self) -> dict[str, float]:
        """Per-decision means of the accumulated decode diagnostics (the single
        reduction to floats happens here)."""
        nd = max(self.n_decisions, 1)
        n = max(self.n_score_pairs, 1)
        mean_x = self._sum_neg_delta / n
        mean_y = self._sum_score / n
        var_x = (self._sum_neg_delta2 / n - mean_x.square()).clamp_min(0.0)
        var_y = (self._sum_score2 / n - mean_y.square()).clamp_min(0.0)
        cov_xy = self._sum_score_neg_delta / n - mean_x * mean_y
        alpha = cov_xy / var_x.clamp_min(1e-12)
        beta = mean_y - alpha * mean_x
        affine_mse = (
            self._sum_score2 / n + alpha.square() * self._sum_neg_delta2 / n
            + beta.square() + 2.0 * alpha * beta * mean_x
            - 2.0 * alpha * self._sum_score_neg_delta / n - 2.0 * beta * mean_y
        ).clamp_min(0.0)
        return {
            "logp_per_decision": float(self._logp) / nd,
            "entropy": float(self._entropy) / nd,
            "chosen_probability": float(self._chosen_p) / nd,
            "max_probability": float(self._max_p) / nd,
            "open_route_rate": self.n_open / nd,
            "chosen_delta": float(self._chosen_delta) / nd,
            "best_delta": float(self._best_delta) / nd,
            "score_spearman": self._spearman(),
            "top1_cheapest_agreement": float(self._top1_match) / nd,
            "feasible_alternatives": self.n_score_pairs / nd,
            "top2_score_margin": float(self._top2_margin) / max(self.n_top2, 1),
            "score_min": float(self._score_min) if self.n_score_pairs else 0.0,
            "score_max": float(self._score_max) if self.n_score_pairs else 0.0,
            "score_range": (float(self._score_max - self._score_min)
                            if self.n_score_pairs else 0.0),
            "score_saturation_frac": float(self._saturated) / n,
            "calibration_alpha": float(alpha),
            "calibration_beta": float(beta),
            "score_delta_std_ratio": float(var_y.sqrt() / var_x.sqrt().clamp_min(1e-12)),
            "regret_gap_corr": self._safe_corr(
                self.n_regret_gaps, self._sum_regret_score, self._sum_regret_true,
                self._sum_regret_score2, self._sum_regret_true2, self._sum_regret_cross),
            "anchor_affine_mse": float(affine_mse),
        }


def _repair_baseline_cost(snap: Snapshot, removed: list[int], *, mode: str,
                          generator: torch.Generator | None = None) -> float:
    """Model-free repair baselines on the decoder's feasible candidate set.

    ``true_cheapest`` is the classical greedy-insertion heuristic scored on the exact
    insertion ``Delta`` (the distance-only mirror of the model's greedy decode);
    ``random`` inserts a uniformly random feasible candidate each step.
    """
    partial = _build_partial(snap.inst, snap.routes, set(removed))
    pending = list(removed)
    dist = snap.inst.distance
    while pending:
        candidates = _enumerate_repair_candidates(snap, partial, pending)
        if mode == "true_cheapest":
            idx = min(range(len(candidates)), key=lambda i: _cand_delta(candidates[i], dist))
        elif mode == "random":
            idx_t = torch.randint(len(candidates), (), generator=generator, device=snap.inst.device)
            idx = int(idx_t)
        else:
            raise ValueError(f"unknown repair baseline mode {mode!r}")

        _apply_insertion(partial, candidates[idx], snap.inst)
        pending.remove(candidates[idx].cust)

    return snap.inst.solution_cost([r.seq for r in partial])


# ---------------------------------------------------------------------------
# Batched sequential repair decode: all R = sum_b K rollouts advanced in lockstep
# ---------------------------------------------------------------------------
@dataclass
class _Rollout:
    """One in-flight repair decode within a batched group.

    The K sampling repairs of an instance share its frozen encode (graph id
    ``b``), its ``Snapshot`` (hence ``allowed_slots``), and its destroy arm; they
    differ only in the stochastic decode, so each carries its own working
    ``partial`` solution and shrinking ``pending`` set. ``r`` is the rollout's row
    in the group-level ``(R, *)`` accumulators. ``capacity_slack`` is the capacity
    tolerance of the rollout's load check (``None``: the default check; see
    :func:`_repair_gap_ids_batch`).
    """

    r: int
    b: int
    snap: Snapshot
    arm_idx: int
    partial: list[_Route]
    pending: list[int]
    n_removed: int
    capacity_slack: float | None = None


def make_rollout(r: int, b: int, snap: Snapshot, arm_idx: int,
                 removed: list[int], capacity_slack: float | None = None) -> _Rollout:
    """One repair rollout over ``removed`` torn out of ``snap``'s incumbent, with the
    capacity tolerance ``capacity_slack`` (``None``: the default load check)."""
    return _Rollout(r=r, b=b, snap=snap, arm_idx=arm_idx,
                    partial=_build_partial(snap.inst, snap.routes, set(removed)),
                    pending=list(removed), n_removed=len(removed),
                    capacity_slack=capacity_slack)


def build_rollout_blocks(entries: Iterable[tuple[int, Snapshot, int, list[int]]],
                         n_per: int) -> tuple[list[_Rollout], list[tuple[int, list[int]]]]:
    """``n_per`` identical-removal rollouts per entry, as one lockstep group.

    ``entries`` yields ``(b, snap, arm_idx, removed)`` with a non-empty
    ``removed``; the ``n_per`` rollouts of an entry occupy a contiguous block of
    rows so :meth:`BatchedRepairDecoder.rollout_group` decodes the whole panel in
    one call. Returns ``(rollouts, blocks)`` with each block ``(b, rollout
    rows)`` -- the construction behind the pretraining RLOO groups (Eq. (C.3)) and validation panels.
    """
    rollouts: list[_Rollout] = []
    blocks: list[tuple[int, list[int]]] = []
    for b, snap, arm_idx, removed in entries:
        rows = list(range(len(rollouts), len(rollouts) + n_per))
        for _ in range(n_per):
            rollouts.append(make_rollout(len(rollouts), b, snap, arm_idx, removed))
        blocks.append((b, rows))
    return rollouts, blocks


# Column layout of each per-candidate row tuple in ``_StepCandidates.cand``.
# The first ``_N_TENSOR_COLS`` columns are the equal-length integer features fused
# into one host->device copy in :meth:`rollout_group`; the trailing two
# (``route_idx``, ``pos``) are read host-side only, when applying the winner.
(_COL_CUST_G, _COL_A_G, _COL_B_G, _COL_RT_ROW, _COL_LSEG, _COL_INST_OF,
 _COL_A_LOC, _COL_B_LOC, _COL_C_LOC, _COL_ARM, _COL_ROUTE_IDX, _COL_POS) = range(12)
_N_TENSOR_COLS = 10


@dataclass
class _StepCandidates:
    """Host-side candidate descriptors for one lockstep decode step.

    Built by :meth:`BatchedRepairDecoder._enumerate_step`; converted to columnar
    device tensors at the single scoring boundary in
    :meth:`BatchedRepairDecoder.rollout_group`. ``cand`` holds one row tuple per flat
    candidate position ``p in [0, P)`` (column order given by the ``_COL_*``
    constants); the other lists are indexed by ``p`` (``edge_*``), by pending
    customer (``pend_*``), or are per-step maps (``inst_ids``). One tuple per
    candidate keeps the enumeration (the decode's dominant host cost) to one append.
    """

    active_b: list[int] = field(default_factory=list)     # graph id per active rollout segment
    r_of: list[int] = field(default_factory=list)         # active rollout segment -> rollout row
    cand: list[tuple[int, ...]] = field(default_factory=list)  # per-candidate row (see _COL_*)
    # Factors of the four-scalar repair state, expanded per candidate by
    # :func:`_materialize_repair_state`: per route, per rollout and per customer.
    route_state: list[tuple[float, float]] = field(default_factory=list)
    route_base: list[int] = field(default_factory=list)  # active segment -> first route_state row
    step_fraction: list[float] = field(default_factory=list)  # active segment -> inserted/q
    # Candidate rows are grouped by customer: (normalized count, row count) per customer.
    customer_state: list[tuple[float, int]] = field(default_factory=list)  # (feasible norm, rows)
    edge_found_pos: list[int] = field(default_factory=list)                  # positions reusing a dynamic edge
    edge_found_row: list[int] = field(default_factory=list)                  # the dynamic edge rows they reuse
    edge_miss: list[tuple[int, int, int, int]] = field(default_factory=list)  # (pos, instance slot, a, b)
    pend_rows: list[int] = field(default_factory=list)   # global rows of every pending customer
    pend_seg: list[int] = field(default_factory=list)    # segment index of each pend_rows entry
    inst_ids: dict[int, int] = field(default_factory=dict)  # graph id b -> group-local instance slot


def _materialize_repair_state(step: _StepCandidates, cand: np.ndarray) -> np.ndarray:
    """Build the per-candidate four-scalar block by indexed NumPy broadcasts."""
    p = cand.shape[0]
    state = np.empty((p, 4), dtype=np.float32)
    lseg = cand[:, _COL_LSEG]
    route_idx = cand[:, _COL_ROUTE_IDX]

    # A route-opening slot has load 0 and size 0.
    state[:, 0] = 1.0
    state[:, 1] = 0.0
    routed = route_idx >= 0
    if bool(routed.any()):
        route_state = np.asarray(step.route_state, dtype=np.float32)
        route_base = np.asarray(step.route_base, dtype=np.int64)
        route_row = route_base[lseg[routed]] + route_idx[routed]
        state[routed, :2] = route_state[route_row]

    state[:, 2] = np.asarray(step.step_fraction, dtype=np.float32)[lseg]
    customer_state = np.asarray(step.customer_state, dtype=np.float64)
    if customer_state.size == 0:
        raise ValueError("non-empty candidate rows require customer repair state")
    counts = customer_state[:, 1].astype(np.intp)
    if int(counts.sum()) != p:
        raise ValueError(
            f"customer repair-state rows sum to {int(counts.sum())}, expected {p}")
    state[:, 3] = np.repeat(customer_state[:, 0], counts).astype(np.float32, copy=False)
    return state


class BatchedRepairDecoder:
    """The sequential repair decode (Eq. (C.1)), advancing a group of rollouts at once.

    Every active rollout's candidates are scored in one :class:`~nralns.model.RepairHead`
    call per step (segmented by rollout), and the per-step selection uses segment ops
    (argmax for greedy, Gumbel-max for sampling, segment log-sum-exp for the
    log-likelihood), so the only host<->device sync per step is one ``.tolist()`` of the
    winning candidates: the partial solutions stay Python ``list[_Route]`` objects.

    Per-instance quantities (the exact insertion delta from each instance's distance
    matrix, and the Eq. (4) edge-state fallback for slots absent from the dynamic edge
    set) are grouped by instance rather than recomputed per rollout.
    """

    def __init__(self, model: ALNSPolicy, t_out: SharedRepr) -> None:
        self.model = model
        self.t_out = t_out
        self.layout = t_out.layout
        self.empty_token = model.backbone.empty_route_token
        self.edge_row = t_out.edge_row_lookup()
        self.edge_stride = t_out.edge_stride
        # Per-instance Eq. (4) fresh-edge-state table, lazily built once and reused
        # across this decoder's inner steps (see :meth:`_fresh_edge_table`).
        self._fresh_table: dict[int, Tensor] = {}
        # Per-instance fresh-edge tables zero-padded + stacked for the vectorized
        # edge-miss gather (see :meth:`_padded_fresh_tables`).
        self._fresh_pad: dict[int, Tensor] = {}
        # The last active instance group's stacked tables (usually unchanged across steps).
        self._fresh_group_key: tuple[int, tuple[int, ...]] | None = None
        self._fresh_group: Tensor | None = None
        # Per-instance distance matrices zero-padded to a common width (:meth:`_padded_distances`).
        self._dist_pad: dict[int, Tensor] = {}

    def _padded_distances(self, inst_by_b: dict[int, CVRPInstance], insts: list[int],
                          m: int) -> Tensor:
        """Stack the group's per-instance distance matrices, zero-padded to width ``m``.

        Each instance's ``(n+1, n+1)`` matrix is padded once to the group-common
        ``(m, m)`` and cached, so a step's exact insertion ``Delta`` reads a single
        ``(n_inst, m, m)`` gather (the valid local ids of instance ``b`` are ``< n_b+1
        <= m``, so the padding rows are never indexed).
        """
        cache = self._dist_pad
        mats: list[Tensor] = []
        for b in insts:
            pad = cache.get(b)
            if pad is None or pad.size(0) != m:
                d = inst_by_b[b].distance
                pad = d.new_zeros(m, m)
                pad[:d.size(0), :d.size(1)] = d
                cache[b] = pad
            mats.append(pad)
        return torch.stack(mats)

    # local id -> global flattened row mapping is owned by the LayoutAuthority
    # (:mod:`nralns.graph`): :meth:`_enumerate_step` fetches its cached per-instance list
    # (``global_row_list``) once per rollout, so this decoder never re-derives the layout.
    def _enumerate_step(self, active: list[_Rollout]) -> _StepCandidates:
        """Enumerate every active rollout's feasible candidates for one lockstep step.

        Pure host-side bookkeeping (the same candidate restriction as
        :func:`_enumerate_repair_candidates`): for each rollout's pending customers it
        records, per feasible slot, the global embedding rows, the local ids (for the
        per-instance Delta), the rollout segment, and whether the slot reuses a dynamic
        edge state or needs the Eq. (4) fallback. The descriptors are turned into
        device tensors at the scoring boundary in :meth:`rollout_group`.

        A customer's slots (and its always-present route-opening slot) are emitted
        consecutively, so candidates sharing a ``(rollout, customer)`` form a contiguous
        run -- the invariant :meth:`_customer_groups` relies on for its per-customer
        calibration diagnostics.
        """
        sc = _StepCandidates()
        edge_get = self.edge_row.get
        stride = self.edge_stride
        # Bound appends and a running candidate index ``P``: the per-candidate loop is hot.
        cand_append = sc.cand.append
        route_state_append = sc.route_state.append
        customer_state_append = sc.customer_state.append
        edge_miss_append = sc.edge_miss.append
        efound_pos_append = sc.edge_found_pos.append
        efound_row_append = sc.edge_found_row.append
        pend_rows_append = sc.pend_rows.append
        pend_seg_append = sc.pend_seg.append
        P = 0
        for li, s in enumerate(active):
            sc.active_b.append(s.b)
            sc.r_of.append(s.r)
            b = s.b
            ii = sc.inst_ids.setdefault(b, len(sc.inst_ids))
            inst = s.snap.inst
            grow = self.layout.global_row_list(b)                   # local -> global row, once per rollout
            route_token_base = inst.n_nodes + 1
            depot_row = grow[0]
            arm_idx = s.arm_idx
            pending = s.pending
            n = inst.n_nodes
            sc.route_base.append(len(sc.route_state))
            sc.step_fraction.append(min(max(
                (s.n_removed - len(pending)) / max(s.n_removed, 1), 0.0), 1.0))
            for c in pending:                                       # pooled-uninserted rows
                pend_rows_append(grow[c]); pend_seg_append(li)
            # Gap descriptors in route/gap order (independent of the inserted customer),
            # plus an endpoint -> gap-index table for the allowed-endpoint candidates.
            gaps: list[tuple[float, int, int, int, int, int, int, int, int | None]] = []
            gaps_append = gaps.append
            by_endpoint: list[list[int]] = [[] for _ in range(inst.n_nodes + 1)]
            for ri, route in enumerate(s.partial):
                seq = route.seq
                rtok = -1 if route.rid is None else grow[route_token_base + route.rid]
                load = route.load
                load_norm = min(max(load, 0.0), 1.0)
                route_state_append((
                    1.0 - load_norm,
                    min(max(len(seq) / max(n, 1), 0.0), 1.0)))
                a = 0
                pos = 0
                for bb in seq:
                    ag = grow[a]
                    bg = grow[bb]
                    gi = len(gaps)
                    gaps_append((load, rtok, ri, a, bb, ag, bg, pos,
                                 edge_get(ag * stride + bg)))
                    by_endpoint[a].append(gi)
                    by_endpoint[bb].append(gi)
                    a = bb
                    pos += 1
                ag = grow[a]
                gi = len(gaps)
                gaps_append((load, rtok, ri, a, 0, ag, depot_row, pos,
                             edge_get(ag * stride + depot_row)))
                by_endpoint[a].append(gi)
                by_endpoint[0].append(gi)
            allowed = s.snap.allowed_slots
            demand_cache = inst._cache
            demands = demand_cache.get("demand_list")
            if demands is None:
                demands = inst.demand.tolist()
                demand_cache["demand_list"] = demands
            selected_all, feasible_counts = _repair_gap_ids_batch(
                pending, demands, allowed, by_endpoint, gaps,
                _distance_array(inst), s.snap.cfg.repair_exact_topk, s.capacity_slack)
            feasible_denom = math.log1p(2 * max(n, 1) + 1)
            for c, selected, feasible_count in zip(
                    pending, selected_all, feasible_counts):
                cg = grow[c]
                feasible_norm = math.log1p(feasible_count) / feasible_denom
                feasible_norm = min(max(feasible_norm, 0.0), 1.0)
                customer_state_append((feasible_norm, len(selected) + 1))
                for gi in selected:
                    _, rtok, ri, a, bb, ag, bg, pos, erow = gaps[gi]
                    if erow is None:
                        edge_miss_append((P, ii, a, bb))
                    else:
                        efound_pos_append(P); efound_row_append(erow)
                    cand_append((cg, ag, bg, rtok, li, ii, a, bb, c, arm_idx, ri, pos))
                    P += 1
                cand_append((cg, depot_row, depot_row, -1, li, ii, 0, 0, c, arm_idx, -1, 0))
                P += 1                                              # route-opening slot
        return sc

    @staticmethod
    def _customer_groups(c_loc: Tensor, lseg: Tensor, P: int,
                         device: torch.device) -> tuple[Tensor, int]:
        """Dense ``(rollout, customer)`` grouping of a step's candidates.

        Each candidate's ``(rollout segment, customer local id)`` identifies its customer
        group; the groups form contiguous runs (see :meth:`_enumerate_step`), so a single
        change-point cumsum assigns dense group ids without a host round-trip. Feeds
        :class:`SegmentDecodeStats`' per-customer calibration diagnostics. Returns
        ``(cust_seg, num_cust)``: the per-candidate group id and the group count.
        """
        key = lseg * (c_loc.max() + 1) + c_loc                  # unique per (rollout, customer)
        change = torch.ones(P, dtype=torch.bool, device=device)
        change[1:] = key[1:] != key[:-1]                        # run boundaries
        cust_seg = change.cumsum(0) - 1                         # contiguous dense group ids
        num_cust = int(cust_seg[-1]) + 1
        return cust_seg, num_cust

    def rollout_group(self, rollouts: list[_Rollout], *, kind: Literal["greedy", "sampling"],
                      temp: float = 1.0,
                      generator: torch.Generator | None = None,
                      collect_stats: bool = True,
                      work_out: list[dict[str, float] | None] | None = None,
                      ) -> tuple[list[float], Tensor, Tensor, dict[str, float], int]:
        """Decode every rollout in ``rollouts`` to completion, in lockstep.

        Returns ``(costs, log_prob, anchor, metrics, n_decisions)``: ``costs[r]`` the
        final solution cost of rollout r; ``log_prob`` (R,) its summed decode
        log-likelihood (zero for the greedy kind); ``anchor`` (R,) its mean cost-anchor
        error of Eq. (C.2); ``metrics`` the pooled decode diagnostics
        (:class:`SegmentDecodeStats`, or only the decision count and open-route rate
        with ``collect_stats=False``); ``n_decisions`` the number of insertion steps
        across the group. ``work_out``, a length-R list, receives each rollout's work
        counters (``repair_insertions``, ``candidate_evaluations``).
        """
        t_out = self.t_out
        ns = t_out.node_state
        device = ns.device
        R = len(rollouts)
        inst_by_b = {s.b: s.snap.inst for s in rollouts}
        dist_dim = max((s.snap.inst.distance.size(0) for s in rollouts), default=1)  # padded Delta width
        log_prob = ns.new_zeros(R)
        anchor_sum = ns.new_zeros(R)
        step_count = ns.new_zeros(R)
        stats = (SegmentDecodeStats(device, score_clip=self.model.repair_head.cfg.score_clip)
                 if collect_stats else None)
        per_candidate_evals = [0] * R if work_out is not None else None
        n_decisions = 0
        n_open_total = 0

        active = [s for s in rollouts if s.pending]
        while active:
            A = len(active)

            # --- enumerate candidates across all active rollouts (Python/CPU) ----
            step = self._enumerate_step(active)
            cand = step.cand                                            # per-candidate row tuples
            if per_candidate_evals is not None:
                for row in cand:
                    per_candidate_evals[step.r_of[row[_COL_LSEG]]] += 1
            edge_found_pos, edge_found_row, edge_miss = step.edge_found_pos, step.edge_found_row, step.edge_miss
            pend_rows, pend_seg = step.pend_rows, step.pend_seg
            inst_ids = step.inst_ids

            P = len(cand)
            # Materialize the per-candidate rows as one (P, 12) int64 array, then fuse the
            # leading ``_N_TENSOR_COLS`` feature columns into a single host->device copy;
            # the trailing route_idx/pos columns stay host-side.
            cand_np = np.asarray(cand, dtype=np.int64)                  # (P, 12)
            cols = torch.from_numpy(
                np.ascontiguousarray(cand_np[:, :_N_TENSOR_COLS].T)).to(device)
            (cust_g_t, a_g_t, b_g_t, rt_row_t, lseg_t, inst_of_t,
             a_loc_t, b_loc_t, c_loc_t, arm_t) = cols
            repair_state = torch.from_numpy(
                _materialize_repair_state(step, cand_np)).to(
                    device=device, dtype=ns.dtype)

            # --- exact insertion Delta, gathered from one stacked padded distance ------
            # tensor indexed by the per-candidate instance slot + local endpoint ids.
            insts = list(inst_ids.keys())                              # graph ids, ordered by slot ii
            dpad = self._padded_distances(inst_by_b, insts, dist_dim)
            delta = (dpad[inst_of_t, a_loc_t, c_loc_t]
                     + dpad[inst_of_t, c_loc_t, b_loc_t]
                     - dpad[inst_of_t, a_loc_t, b_loc_t]).unsqueeze(-1)   # (P, 1)

            # --- gather frozen embeddings (one shot) and build slot/route inputs ----
            h_c, h_a, h_b = ns[cust_g_t], ns[a_g_t], ns[b_g_t]
            g_route = self.empty_token.unsqueeze(0).expand(P, ns.size(1)).clone()
            has_tok = rt_row_t >= 0
            if bool(has_tok.any()):
                g_route[has_tok] = ns[rt_row_t[has_tok]]
            e_ab = self._edge_states(P, edge_found_pos, edge_found_row, edge_miss,
                                     [inst_by_b[b] for b in insts], dist_dim)

            # --- per-rollout context, gathered to the per-candidate rows by lseg -----
            z_full = t_out.search_tokens()                              # (B, d)
            z_t = z_full[_long(step.active_b, device)]                   # (A, d)
            pend_rows_t = _long(pend_rows, device)
            pend_seg_t = _long(pend_seg, device)
            pooled_uninserted = scatter(ns[pend_rows_t], pend_seg_t, dim=0, dim_size=A, reduce="mean")

            psi = self.model.repair_head.slot_embed(h_a, h_b, e_ab, g_route)
            scores = self.model.repair_head(
                h_c=h_c, psi_ab=psi, delta=delta, repair_state=repair_state,
                z_t=z_t, arm_idx=arm_t,
                pooled_uninserted=pooled_uninserted, batch=lseg_t)

            # --- cost anchor (per-rollout mean over its candidates) ------------------
            se = (scores + delta.squeeze(-1)) ** 2                      # (scores - (-Delta))^2
            anchor_step = scatter(se, lseg_t, dim=0, dim_size=A, reduce="mean")
            r_idx = _long(step.r_of, device)
            anchor_sum = anchor_sum.index_add(0, r_idx, anchor_step)
            step_count = step_count.index_add(0, r_idx, torch.ones(A, device=device))

            # --- pick a candidate per rollout (greedy = argmax, sampling = Gumbel-max).
            # The temperature is folded into ``logits`` once so the same scaled logits
            # drive selection, the log-likelihood, and the diagnostics.
            logits = scores / temp
            winner = segment_select(logits, lseg_t, A, kind=kind, generator=generator)
            if kind == "sampling":                                      # accumulate log-likelihood
                step_lp = segment_log_prob(logits, winner, lseg_t, A)  # (A,) per active rollout
                log_prob = log_prob.index_add(0, r_idx, step_lp)
            if stats is not None:
                cust_seg, num_cust = self._customer_groups(c_loc_t, lseg_t, P, device)
                stats.record_step(
                    scores, logits, winner, lseg_t, A, delta.squeeze(-1), cust_seg, num_cust)

            # --- apply the chosen insertion per rollout (one sync via .tolist()) -----
            still: list[_Rollout] = []
            n_open = 0
            for w in winner.tolist():
                row = cand[w]
                s = active[row[_COL_LSEG]]
                r_idx_w = row[_COL_ROUTE_IDX]
                chosen = _Candidate(
                    cust=row[_COL_C_LOC], a=row[_COL_A_LOC], b=row[_COL_B_LOC], rid=None,
                    route_idx=None if r_idx_w < 0 else r_idx_w,
                    pos=row[_COL_POS])
                n_open += int(chosen.is_open)
                _apply_insertion(s.partial, chosen, s.snap.inst)
                s.pending.remove(chosen.cust)
                if s.pending:
                    still.append(s)
            n_decisions += A
            n_open_total += n_open
            if stats is not None:
                stats.record_open(n_open)
            active = still

        anchor = anchor_sum / step_count.clamp_min(1.0)
        costs = [rollouts[r].snap.inst.solution_cost([rt.seq for rt in rollouts[r].partial])
                 for r in range(R)]
        if stats is not None:
            metrics = stats.as_means()
            n_decisions = stats.n_decisions
        else:
            metrics = {
                "n_decisions": n_decisions,
                "open_route_rate": n_open_total / max(n_decisions, 1),
            }
        if work_out is not None:
            assert per_candidate_evals is not None
            for r, insertions in enumerate(step_count.tolist()):
                work_out[r] = {
                    "repair_insertions": insertions,
                    "candidate_evaluations": float(per_candidate_evals[r]),
                }
        return costs, log_prob, anchor, metrics, n_decisions

    def _edge_states(self, P: int, found_pos: list[int], found_row: list[int],
                     miss: list[tuple[int, int, int, int]], insts: list[CVRPInstance],
                     dist_dim: int) -> Tensor:
        """Per-candidate dynamic edge state e_ab (frozen reuse + Eq. (4) fallback).

        Found slots reuse their refined dynamic edge state; misses fall back to a
        fresh Eq. (4) init driven by each instance's own coords/distance; route-opening
        slots keep a zero edge state. ``insts[ii]`` is the instance for group-local
        instance slot ``ii``.
        """
        t_out = self.t_out
        device = t_out.edge_state.device
        out = t_out.edge_state.new_zeros(P, t_out.edge_state.size(1))
        if found_row:
            out[_long(found_pos, device)] = t_out.edge_state[_long(found_row, device)]
        if not miss:
            return out
        # A miss's fresh state depends only on (instance, a, b): without grad it is
        # gathered from per-instance endpoint-pair tables; the grad path (backbone
        # pretraining) calls edge_init per instance so the gradient reaches its parameters.
        if not torch.is_grad_enabled():
            # np.asarray of the row tuples is much cheaper than torch.tensor on them.
            miss_t = torch.from_numpy(np.ascontiguousarray(
                np.asarray(miss, dtype=np.int64).T)).to(device)           # (4, n_miss)
            pos, ii_col, a_col, b_col = miss_t
            fresh = self._padded_fresh_tables(insts, dist_dim)            # (n_inst, m, m, d_e)
            out[pos] = fresh[ii_col, a_col, b_col]
            return out
        by_ii: dict[int, list[tuple[int, int, int]]] = {}
        for p, ii, a, bb in miss:
            by_ii.setdefault(ii, []).append((p, a, bb))
        for ii, items in by_ii.items():
            pos = _long([p for p, _, _ in items], device)
            ua = _long([a for _, a, _ in items], device)
            vb = _long([b for _, _, b in items], device)
            out[pos] = _fresh_edge_states(self.model, insts[ii], ua, vb)
        return out

    def _padded_fresh_tables(self, insts: list[CVRPInstance], m: int) -> Tensor:
        """Stack the group's per-instance Eq. (4) fresh-edge tables, padded to width ``m``.

        Each instance's ``(n+1, n+1, d_e)`` table (:meth:`_fresh_edge_table`) is padded
        once to ``(m, m, d_e)`` and cached, so a step's edge-miss fallback reads a single
        ``(n_inst, m, m, d_e)`` gather. Valid local endpoint ids are ``< n+1 <= m``, so
        the padding region is never indexed.
        """
        group_key = (m, tuple(id(inst) for inst in insts))
        if self._fresh_group_key == group_key and self._fresh_group is not None:
            return self._fresh_group
        cache = self._fresh_pad
        mats: list[Tensor] = []
        for inst in insts:
            key = id(inst)
            pad = cache.get(key)
            if pad is None or pad.size(0) != m:
                tbl = self._fresh_edge_table(inst)                        # (n+1, n+1, d_e)
                pad = tbl.new_zeros(m, m, tbl.size(-1))
                pad[:tbl.size(0), :tbl.size(1)] = tbl
                cache[key] = pad
            mats.append(pad)
        stacked = torch.stack(mats)
        self._fresh_group_key = group_key
        self._fresh_group = stacked
        return stacked

    def _fresh_edge_table(self, inst: CVRPInstance) -> Tensor:
        """Eq. (4) fresh edge state for *every* endpoint pair of ``inst``, cached.

        Returns an ``(n+1, n+1, d_e)`` table indexed by ``[a, b]`` (LOCAL ids). The
        fresh state is a pure function of the instance geometry and the (rollout-frozen)
        ``edge_init`` parameters, so it is built once per decoder and shared by all of
        its repair steps. Built only under ``no_grad`` (see :meth:`_edge_states`).
        """
        key = id(inst)
        table = self._fresh_table.get(key)
        if table is None:
            device = self.t_out.edge_state.device
            m = inst.n_nodes + 1
            idx = torch.arange(m, device=device)
            u = idx.repeat_interleave(m)                 # (m*m,) row-major a
            v = idx.repeat(m)                            # (m*m,)       b
            table = _fresh_edge_states(self.model, inst, u, v).view(m, m, -1)
            self._fresh_table[key] = table
        return table
