"""Batched ALNS search loop (Section 3.6, Algorithm 1).

One :class:`ALNSInstance` advances a batch of CVRP rollouts in lockstep, one
destroy-repair-accept iteration at a time, so the network sees one flattened graph
per step rather than B independent searches.

One iteration (:meth:`ALNSInstance.step`):

1. **Encode.** Re-run the dynamic stack over the current solutions; the static
   stream is encoded once in ``__init__`` and cached.
2. **Select** a flat arm per rollout with the caller's selector. The arm is factored
   as (destroy head x decode mode x destruction bucket); the decode-mode component
   only matters to the learned repair decode of the repair head (Appendix C.1), but it is
   always drawn and enters the next search token.
3. **Destroy.** Each selected learned head runs once over the whole batch; a rollout
   slices out its own customer logits and samples a removal order (Eq. (10)).
4. **Repair.** Reinsert every removal set (the learned decode here; the classical
   insertions in :mod:`nralns.search.variants`).
5. **Accept** by simulated annealing (Eqs. (12)-(13)) and update the incumbent and
   the best-so-far solution.

Everything runs under ``torch.no_grad``: the operators are frozen during search.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import cast

import torch
from torch import Tensor
from torch_geometric.utils import scatter

from ..graph import collate
from ..instance import CVRPInstance
from ..model import ALNSPolicy, DestroyHead, SharedRepr, StaticCache
from ..rng import (
    GeneratorSource,
    StepGenerators,
    component_generator,
    resolve_step_generators,
)
from .repair import BatchedRepairDecoder, _long, _Rollout, make_rollout
from .state import Snapshot

AcceptFn = Callable[[float, float, float, float], bool]


def make_sa_accept(tau0: float, tau_end: float) -> AcceptFn:
    """Simulated-annealing acceptance on the relative worsening (Eqs. (12)-(13)).

    A non-worsening proposal is always accepted; a proposal ``rel = (new-old)/old``
    worse is accepted iff ``u < exp(-rel / tau(frac))`` with the geometric cooling
    ``tau(frac) = tau0 * (tau_end/tau0)**frac``. ``frac`` is the iteration fraction
    and ``u`` a pre-drawn U(0,1) sample, so the rule itself is a pure function.
    """
    ratio = tau_end / max(tau0, 1e-12)

    def accept(old_cost: float, new_cost: float, frac: float, u: float) -> bool:
        if new_cost <= old_cost:
            return True
        tau = tau0 * (ratio ** frac)
        rel = (new_cost - old_cost) / max(old_cost, 1e-9)
        return u < math.exp(-rel / max(tau, 1e-12))

    return accept


def _sample_removal_order(logits: Tensor, q: int, temp: float,
                          generator: torch.Generator | None) -> list[int]:
    """A size-``q`` removal order drawn by Plackett-Luce sampling (Eq. (10)).

    The top ``q`` of the logits scaled by the role temperature ``temp`` and perturbed
    with i.i.d. Gumbel(0,1) noise (the Gumbel-top-k trick); the descending order of the
    perturbed scores is the removal sequence. ``logits`` are one instance's
    per-customer logits in local order (row i -> customer i+1); returns LOCAL ids.
    """
    n = logits.numel()
    q = min(q, n)
    if q <= 0:
        return []
    scaled = logits / temp
    u = torch.rand(scaled.shape, generator=generator, device=scaled.device).clamp_min(1e-12)
    perturbed = scaled + (-torch.log(-torch.log(u)))          # Gumbel(0,1) perturbation
    order = perturbed.topk(q).indices                          # descending = PL order
    return [int(i) + 1 for i in order.tolist()]


def _categorical_pick(scores: Tensor, temp: float, candidates: list[int],
                      generator: torch.Generator | None) -> int:
    """Sample one of ``candidates`` from ``softmax(scores / temp)``."""
    logp = torch.log_softmax(scores / temp, dim=0)
    idx = int(torch.multinomial(logp.exp(), 1, generator=generator).item())
    return candidates[idx]


def _related_edge_max(rep: SharedRepr, grow: dict[int, int], D: list[int],
                      cand: list[int]) -> Tensor:
    """Componentwise max over i in D of the dynamic edge state e_ij, per candidate j.

    Pairs without a slot in A(t) contribute nothing; a candidate with no edge to D
    gets a zero row. Returns ``(|cand|, d_e)``.
    """
    edge_get = rep.edge_row_lookup().get
    stride = rep.edge_stride
    d_rows = [grow[i] for i in D]
    rows, seg = [], []
    for ci, j in enumerate(cand):
        gj = grow[j]
        for gi in d_rows:
            r = edge_get(gi * stride + gj)
            if r is None:
                r = edge_get(gj * stride + gi)
            if r is not None:
                rows.append(r)
                seg.append(ci)
    if not rows:
        return rep.edge_state.new_zeros(len(cand), rep.edge_state.size(1))
    device = rep.edge_state.device
    states = rep.edge_state[_long(rows, device)]
    out = scatter(states, _long(seg, device), dim=0, dim_size=len(cand), reduce="max")
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)   # empty segments -> 0


def related_removal_decode(rep: SharedRepr, head: DestroyHead, snap: Snapshot, b: int,
                           logits_b: Tensor, q: int, temp: float, *,
                           generator: torch.Generator | None = None) -> list[int]:
    """The learned related head's removal decode: a seed, then relatedness growth.

    The seed is sampled from the head's per-customer logits; each next customer is
    sampled from ``softmax(rel(D, .) / temp)`` over the customers slot-adjacent to the
    current set D (``snap.allowed_slots``: kNN union former route), with
    ``rel(D, j) = MLP([mean_D (.) h_j ; max_{i in D} e_ij])``. When the candidate set
    empties, the decode reseeds from the logits over the remaining customers.
    Returns the removal order (LOCAL ids).

    The final solver fills the related slot with classical Shaw removal; this decode
    only runs when a learned related head is queried directly.
    """
    n = snap.inst.n_nodes
    device = rep.node_state.device
    target_len = min(q, n)
    if target_len <= 0:
        return []

    row_lut = rep.layout.global_row_list(b)
    grow = {c: row_lut[c] for c in range(1, n + 1)}
    cust_rows = torch.tensor([grow[c] for c in range(1, n + 1)], device=device)
    h_cust = rep.node_state[cust_rows]                          # (n, d); row c-1 is customer c
    allowed = snap.allowed_slots
    removed: list[int] = []
    in_removed: set[int] = set()

    while len(removed) < target_len:
        cand_set: set[int] = set()
        for i in removed:
            cand_set |= allowed[i]
        cand = sorted(j for j in cand_set if j not in in_removed)
        if removed and cand:                                         # relatedness growth
            h_mean = h_cust[[c - 1 for c in removed]].mean(0)
            h_cand = h_cust[[j - 1 for j in cand]]
            edge_max = _related_edge_max(rep, grow, removed, cand)
            scores = head.relatedness(h_mean, h_cand, edge_max)
            picked = _categorical_pick(scores, temp, cand, generator)
        else:                                                        # seed or reseed from logits
            rem = [c for c in range(1, n + 1) if c not in in_removed]
            if not rem:
                break
            picked = _categorical_pick(logits_b[[c - 1 for c in rem]], temp, rem, generator)
        removed.append(picked)
        in_removed.add(picked)
    return removed


# Per-rollout repair work of one iteration (``step(count_work=True)``):
# ``{"repair_insertions": ..., "candidate_evaluations": ...}``, or ``None`` for an
# empty removal set.
RepairWork = dict[str, float] | None


@dataclass
class StepResult:
    """Outcome of one ALNS iteration, one entry per rollout: the drawn flat arm, the
    removal-set size, the proposal cost, whether the proposal was accepted and, under
    ``step(count_work=True)``, the repair work counters (empty otherwise)."""

    arms: list[int] = field(default_factory=list)
    removed: list[int] = field(default_factory=list)
    costs: list[float] = field(default_factory=list)
    accepted: list[bool] = field(default_factory=list)
    repair_work: list[RepairWork] = field(default_factory=list)


# Iterations summarized by the search token's windowed acceptance rate.
_ACCEPT_WINDOW = 20
# First search-token column of the previous-arm one-hots [head | mode | bucket].
_PREV_ARM_COL = 6


@dataclass
class _SearchState:
    """Per-rollout search statistics feeding the search-state token.

    The windowed acceptance record, the stagnation counter (iterations since the last
    best-so-far improvement) and the previous iteration's arm and acceptance outcome.
    """

    accepts: deque[bool] = field(default_factory=lambda: deque(maxlen=_ACCEPT_WINDOW))
    stagnation: int = 0
    prev_arm: int = -1            # flat arm index of the previous iteration (-1 = none yet)
    prev_accepted: bool = False


class ALNSInstance:
    """A batch of ALNS rollouts advanced in lockstep under one shared policy.

    Holds one :class:`~nralns.search.state.Snapshot` (instance + incumbent) per rollout and
    the static encode, cached at construction. The incumbents (``snaps[b].routes``,
    :attr:`costs`) and the best-so-far solutions (:attr:`best_routes`,
    :attr:`best_costs`) are updated by every :meth:`step`.

    The caller sets :attr:`accept` (e.g. :func:`make_sa_accept`) and
    :attr:`total_iters`, the cooling horizon the iteration fraction is measured
    against, and may set :attr:`capacity_slack`.

    ``initial_capacity_slack`` (one slack per rollout, ``0.5 / Q_b``; ``None``: the
    default load check) is the capacity tolerance of the initial construction
    (:meth:`~nralns.search.state.Snapshot.initial`).
    """

    accept: AcceptFn
    # The capacity tolerance of the repair: ``capacity_slack[b]`` (``0.5 / Q_b``, see
    # :func:`~nralns.search.operators.capacity_tolerance_slack`) relaxes rollout ``b``'s
    # load check, in the learned repair decode here and in the classical insertions of
    # :mod:`nralns.search.variants`. ``None`` keeps the default load check.
    capacity_slack: list[float] | None = None

    def __init__(self, inst: list[CVRPInstance], policy: ALNSPolicy, *,
                 initial_capacity_slack: Sequence[float] | None = None):
        self.policy = policy
        self.cfg = policy.cfg
        if initial_capacity_slack is None:
            self.snaps = [Snapshot.initial(self.cfg, i) for i in inst]
        else:
            if len(initial_capacity_slack) != len(inst):
                raise ValueError("initial_capacity_slack must list one slack per instance")
            self.snaps = [Snapshot.initial(self.cfg, i, capacity_slack=slack)
                          for i, slack in zip(inst, initial_capacity_slack)]
        self.device = self.snaps[0].device
        with torch.no_grad():
            self.static_repr: StaticCache = self.policy.backbone.encode_static(
                collate(self.cfg, [s.instance_graph() for s in self.snaps]))
        self.costs = [s.inst.solution_cost(s.routes) for s in self.snaps]
        self.best_costs = list(self.costs)
        self.best_routes = [[list(r) for r in s.routes] for s in self.snaps]
        self.iter = 0
        self.total_iters = 1                       # iteration-fraction denominator
        self.search_state = [_SearchState() for _ in self.snaps]
        # Per-rollout iteration-fraction offset of a rollout resumed from a banked
        # search state (:meth:`seed_from`); zero for fresh constructions.
        self.frac_offset = [0.0 for _ in self.snaps]

    # -- one ALNS iteration ---------------------------------------------------
    @torch.no_grad()
    def step(self, selector: Callable[[SharedRepr], Tensor], *,
             generator: GeneratorSource = None, count_work: bool = False) -> StepResult:
        """Advance every rollout by one destroy-repair-accept iteration.

        ``selector`` maps the shared representation to a ``(B,)`` long tensor of flat
        arms. ``generator`` is either one :class:`torch.Generator` driving every draw
        in order (LapPE sign flips, selector, destroy, repair, acceptance), or a
        :class:`~nralns.rng.StepGenerators` / :class:`~nralns.rng.ComponentRNG` with
        one stream per component; component streams identify one panel instance, so
        that form requires ``B=1``. A random selector must draw from the matching
        ``arm`` stream itself. ``count_work=True`` fills
        :attr:`StepResult.repair_work` (read by the equal-time runs).
        """
        step_generators = resolve_step_generators(generator, self.iter)
        if isinstance(step_generators, StepGenerators):
            if len(self.snaps) != 1:
                raise ValueError(
                    "component-indexed RNG identifies one panel instance; run one "
                    "ALNSInstance rollout per instance")
            if step_generators.absolute_iteration != self.iter:
                raise ValueError(
                    "component RNG absolute iteration "
                    f"{step_generators.absolute_iteration} does not match ALNS iteration "
                    f"{self.iter}")
        graph_generator = component_generator(step_generators, "graph")
        destroy_generator = component_generator(step_generators, "destroy")
        repair_generator = component_generator(step_generators, "repair")
        acceptance_generator = component_generator(step_generators, "acceptance")

        search_x = self._search_tokens()                        # (B, search_feat_dim)
        igraphs = [s.instance_graph(search_x=search_x[b], generator=graph_generator)
                   for b, s in enumerate(self.snaps)]
        rep = self.policy.backbone.encode_dynamic(
            self.static_repr, collate(self.cfg, igraphs))

        selected = selector(rep)
        head, mode, bucket = self.cfg.arm(selected)              # each (B,) long
        partial_arm = self.cfg.partial_arm(head, bucket)         # bar a_t for the repair head

        removed_b = self._destroy(rep, head, bucket, destroy_generator)
        new_routes, new_costs, repair_work = self._repair(
            rep, partial_arm, mode, removed_b,
            generator=repair_generator, count_work=count_work)
        result = self._accept(selected, removed_b, new_routes, new_costs,
                              generator=acceptance_generator)
        if count_work:
            result.repair_work = repair_work
        self.iter += 1
        return result

    def seed_from(self, b: int, routes: list[list[int]], search_state: _SearchState,
                  best_routes: list[list[int]], best_cost: float, frac: float) -> None:
        """Resume rollout ``b`` (same instance) from a banked search state.

        Overwrites its incumbent, best-so-far solution and search statistics; ``frac``
        offsets the iteration fraction so the search token reports the resumed depth.
        """
        self.snaps[b].routes = [list(r) for r in routes]
        self.snaps[b].invalidate_solution_cache()     # allowed_slots tracks the seeded incumbent
        self.costs[b] = self.snaps[b].inst.solution_cost(self.snaps[b].routes)
        self.best_routes[b] = [list(r) for r in best_routes]
        self.best_costs[b] = best_cost
        self.search_state[b] = search_state
        self.frac_offset[b] = frac

    # -- search-state token ---------------------------------------------------
    def _search_tokens(self) -> Tensor:
        """Raw features of the search-state token, one row per rollout (Appendix A.1).

        Built from the search statistics entering iteration ``t``. Layout
        (zero-padded to ``search_feat_dim``):

        ===== =============================================================
        slot  feature
        ===== =============================================================
        0     iteration fraction t/T
        1     windowed acceptance rate (last ``_ACCEPT_WINDOW`` iterations)
        2     gap to best-so-far, (cost - best) / best
        3     stagnation, 1 - exp(-stag / window)
        4     previous-arm acceptance outcome (1 accepted, 0 rejected)
        5     has-previous-arm flag (0 on the first iteration)
        6..   previous arm one-hots: [destroy head | decode mode | bucket]
        ===== =============================================================
        """
        cfg = self.cfg
        n_head, n_mode = cfg.n_destroy_heads, cfg.n_decode_modes
        n_bucket = len(cfg.destruction_buckets)
        base = _PREV_ARM_COL
        assert base + n_head + n_mode + n_bucket <= cfg.search_feat_dim, \
            "search token layout exceeds cfg.search_feat_dim"

        out = torch.zeros(len(self.snaps), cfg.search_feat_dim, device=self.device)
        frac = self.iter / max(1, self.total_iters)
        for b, st in enumerate(self.search_state):
            out[b, 0] = min(1.0, self.frac_offset[b] + frac)
            if st.accepts:
                out[b, 1] = sum(st.accepts) / len(st.accepts)
            best = self.best_costs[b]
            out[b, 2] = (self.costs[b] - best) / best if best > 1e-12 else 0.0
            out[b, 3] = 1.0 - math.exp(-st.stagnation / _ACCEPT_WINDOW)
            if st.prev_arm >= 0:
                out[b, 4] = 1.0 if st.prev_accepted else 0.0
                out[b, 5] = 1.0
                head, mode, bucket = cfg.arm(torch.tensor(st.prev_arm))
                out[b, base + int(head)] = 1.0
                out[b, base + n_head + int(mode)] = 1.0
                out[b, base + n_head + n_mode + int(bucket)] = 1.0
        return out

    # -- destroy --------------------------------------------------------------
    def _destroy(self, rep: SharedRepr, head: Tensor, bucket: Tensor,
                 generator: torch.Generator | None) -> list[list[int]]:
        """One removal order per rollout from its selected learned head."""
        head_logits: dict[int, Tensor] = {}
        removed_b: list[list[int]] = []
        for b, snap in enumerate(self.snaps):
            q = self.cfg.num_to_remove(snap.inst.n_nodes, int(bucket[b]))
            removed_b.append(self._learned_removal(rep, head_logits, b, int(head[b]), q,
                                                   generator))
        return removed_b

    def _learned_removal(self, rep: SharedRepr, head_logits: dict[int, Tensor], b: int,
                         h: int, q: int, generator: torch.Generator | None) -> list[int]:
        """Rollout ``b``'s removal order from learned head ``h`` (Eqs. (9)-(10)).

        ``head_logits`` caches each head's batch-wide logits for this step, so a head
        runs at most once per batch. The intensifier and diversifier sample a
        Plackett-Luce order at their role temperature; a learned related head runs
        :func:`related_removal_decode`.
        """
        module = cast(DestroyHead, self.policy.destroy_heads[h])
        if h not in head_logits:
            head_logits[h] = module(rep)                         # (total_cust,)
        n = self.snaps[b].inst.n_nodes
        base = rep.layout.cust_prefix[b]                          # logit-index base of b's customers
        logits_b = head_logits[h][base:base + n]
        temp = self.cfg.role_temps[h]
        if module.related:
            return related_removal_decode(rep, module, self.snaps[b], b, logits_b, q, temp,
                                          generator=generator)
        return _sample_removal_order(logits_b, q, temp, generator)

    # -- repair ---------------------------------------------------------------
    def _repair(self, rep: SharedRepr, partial_arm: Tensor, mode: Tensor,
                removed_b: list[list[int]], *,
                generator: torch.Generator | None, count_work: bool = False,
                ) -> tuple[list[list[list[int]] | None], list[float | None], list[RepairWork]]:
        """Learned repair: reinsert every removal set with the repair head (Appendix C.1).

        Rollouts with a non-empty removal set are grouped by the arm's decode mode
        (``cfg.decode_modes``: greedy, or sampling at the mode's temperature) and each
        group is decoded in one :class:`BatchedRepairDecoder` call reading the frozen
        ``rep``, every rollout under its :attr:`capacity_slack`. Returns ``(routes,
        costs, work)`` per rollout (``None`` routes/costs where nothing was removed);
        ``work`` holds the repair work counters under ``count_work`` and is all ``None``
        otherwise.
        """
        B = len(self.snaps)
        out_routes: list[list[list[int]] | None] = [None] * B
        out_costs: list[float | None] = [None] * B
        repair_work: list[RepairWork] = [None] * B

        groups: dict[int, list[int]] = {}
        for b in range(B):
            if removed_b[b]:
                groups.setdefault(int(mode[b]), []).append(b)

        for m, bs in groups.items():
            dm = self.cfg.decode_modes[m]
            group: list[_Rollout] = [
                make_rollout(r, b, self.snaps[b], int(partial_arm[b]), removed_b[b],
                             None if self.capacity_slack is None
                             else self.capacity_slack[b])
                for r, b in enumerate(bs)]
            work_out: list[RepairWork] | None = (
                [None for _ in group] if count_work else None)
            costs, *_ = BatchedRepairDecoder(self.policy, rep).rollout_group(
                group, kind="greedy" if dm.kind == "greedy" else "sampling",
                temp=dm.temp if dm.temp is not None else 1.0,
                generator=generator, collect_stats=False, work_out=work_out)
            for r, b in enumerate(bs):
                out_routes[b] = [rt.seq for rt in group[r].partial]
                out_costs[b] = costs[r]
                if work_out is not None:
                    repair_work[b] = work_out[r]
        return out_routes, out_costs, repair_work

    # -- acceptance + incumbent / best update ---------------------------------
    def _accept(self, selected: Tensor, removed_b: list[list[int]],
                new_routes: list[list[list[int]] | None], new_costs: list[float | None],
                *, generator: torch.Generator | None = None) -> StepResult:
        """Apply :attr:`accept` per rollout and advance the search statistics.

        One U(0,1) is drawn per rollout every iteration (also for rollouts with no
        proposal). The iteration fraction is read before ``step`` increments
        :attr:`iter`, so it matches the value the search token carried.
        """
        res = StepResult()
        gen_device = generator.device if generator is not None else self.device
        u = torch.rand(len(self.snaps), generator=generator, device=gen_device).tolist()
        frac = self.iter / max(1, self.total_iters)
        for b, snap in enumerate(self.snaps):
            cost, routes = new_costs[b], new_routes[b]
            old_cost = self.costs[b]
            frac_b = min(1.0, self.frac_offset[b] + frac)
            accepted = improved = False
            if cost is not None and routes is not None and self.accept(old_cost, cost, frac_b, u[b]):
                snap.routes = routes
                snap.invalidate_solution_cache()      # allowed_slots tracks the new incumbent
                self.costs[b] = cost
                accepted = True
                if cost < self.best_costs[b]:
                    self.best_costs[b] = cost
                    self.best_routes[b] = [list(r) for r in routes]
                    improved = True
            st = self.search_state[b]
            st.accepts.append(accepted)
            st.stagnation = 0 if improved else st.stagnation + 1
            st.prev_arm, st.prev_accepted = int(selected[b]), accepted
            res.arms.append(int(selected[b]))
            res.removed.append(len(removed_b[b]))
            res.costs.append(cost if cost is not None else self.costs[b])
            res.accepted.append(accepted)
        return res
