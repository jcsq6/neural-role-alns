"""Operator selection for ALNS rollouts (Section 3.5) and the per-rollout selection log.

A selector maps the shared representation to one flat arm per rollout
(destroy head x decode mode x destruction bucket) for :meth:`ALNSInstance.step`.
Arms are packed through ``ArchConfig.pack_arm`` so the layout lives in one place.

* :func:`uniform_selector` and :func:`head_subset_selector` draw arms uniformly (over
  every head, or over a subset of the destroy heads).
* :class:`LoggedSelector` delegates verbatim to an existing selector (same arms,
  same generator draws), so uniform selection gets the same log as the adaptive rules.
* :class:`RouletteSelector` is the adaptive weight scheme of Ropke & Pisinger (2006)
  over destroy head x destruction bucket, optionally with a probability floor
  ``p_k = (1 - eps) w_k / sum_j w_j + eps / K`` (the roulette and floored selectors
  of Section 5.7, "Selector Robustness").

The logged and roulette selectors also take an ``observe`` hook the rollout loop calls
after each step with the outcome. :class:`SelectionLog` counts per instance what each
rollout drew and what happened, and records the best-so-far cost at fixed iteration
marks (the convergence traces).

Reference: S. Ropke, D. Pisinger, "An Adaptive Large Neighborhood Search Heuristic
for the Pickup and Delivery Problem with Time Windows", Transportation Science 40(4),
2006.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor

from ..model import ArchConfig, SharedRepr

if TYPE_CHECKING:
    from .alns import ALNSInstance, StepResult

__all__ = [
    "uniform_selector", "head_subset_selector",
    "RP_RHO", "RP_SEGMENT", "RP_SIGMA", "RP_INIT_WEIGHT", "RP_FLOOR",
    "SELECTION_RULES", "SelectionLog", "LoggedSelector", "RouletteSelector",
]

Selector = Callable[[SharedRepr], Tensor]


def uniform_selector(cfg: ArchConfig, device: torch.device, B: int,
                     generator: torch.Generator) -> Selector:
    """Draw a uniformly random flat arm per rollout (one ``randint(n_arms)`` draw)."""
    n_arms = cfg.n_arms

    def selector(_rep: SharedRepr) -> Tensor:
        return torch.randint(n_arms, (B,), generator=generator, device=device)

    return selector


def head_subset_selector(cfg: ArchConfig, device: torch.device, B: int,
                         head_ids: Sequence[int], generator: torch.Generator) -> Selector:
    """Uniform arm draw restricted to a subset of destroy heads.

    The destroy head is drawn uniformly from ``head_ids``, then the decode mode and
    the destruction bucket uniformly (three draws per call).
    """
    if len(head_ids) == 0:
        raise ValueError("head_subset_selector needs at least one destroy head id")
    n_bucket = len(cfg.destruction_buckets)
    heads = torch.tensor(list(head_ids), dtype=torch.long, device=device)

    def selector(_rep: SharedRepr) -> Tensor:
        head = heads[torch.randint(len(heads), (B,), generator=generator, device=device)]
        mode = torch.randint(cfg.n_decode_modes, (B,), generator=generator, device=device)
        bucket = torch.randint(n_bucket, (B,), generator=generator, device=device)
        return cast(Tensor, cfg.pack_arm(head, mode, bucket))

    return selector


# Ropke & Pisinger (2006) parameters.
RP_RHO = 0.1                      # reaction factor
RP_SEGMENT = 100                  # iterations per weight-update segment
RP_SIGMA: tuple[float, float, float] = (33.0, 9.0, 13.0)
#   sigma1 = new global best, sigma2 = better than the current solution,
#   sigma3 = accepted by the acceptance rule though worse.
RP_INIT_WEIGHT = 1.0
RP_FLOOR = 0.1                    # probability floor eps of the "floored" rule

SELECTION_RULES = ("uniform", "roulette", "floored")


class SelectionLog:
    """Per-instance draw and outcome counters of one rollout.

    Counts are kept per destroy head, per destruction bucket, per flat arm and per
    selection unit (head x bucket, ``ArchConfig.partial_arm``), plus per-unit
    accepted / improving / new-best counts and per-instance totals. The draws per
    unit are also banked over consecutive ``window``-iteration windows, and the
    best-so-far cost of every instance is recorded at each ``trace_marks`` iteration.

    ``unit_stats=True`` additionally banks, over the same windows, the per-unit
    accepted / improving / new-best counts and the summed cost gains of the
    new-best and improving steps, plus the whole-run new-best gain per unit (the
    gains over all units sum to the initial minus the final best cost, which gives
    the iteration-0 point of the traces). Logging draws no randomness.
    """

    # Windowed per-unit outcome keys banked under ``unit_stats`` (payload order).
    _WINDOW_STAT_KEYS = (
        "window_accepted_by_unit", "window_improved_current_by_unit",
        "window_new_best_by_unit", "window_new_best_gain_by_unit",
        "window_improved_current_gain_by_unit",
    )

    def __init__(self, cfg: ArchConfig, B: int, trace_marks: Sequence[int],
                 window: int, unit_stats: bool = False) -> None:
        self.cfg = cfg
        self.B = B
        self.n_heads = cfg.n_destroy_heads
        self.n_bucket = len(cfg.destruction_buckets)
        self.n_arms = cfg.n_arms
        self.n_units = self.n_heads * self.n_bucket
        self.trace_marks = [int(m) for m in trace_marks]
        self._marks = set(self.trace_marks)
        self.head_counts = torch.zeros(B, self.n_heads, dtype=torch.int64)
        self.bucket_counts = torch.zeros(B, self.n_bucket, dtype=torch.int64)
        self.arm_counts = torch.zeros(B, self.n_arms, dtype=torch.int64)
        self.unit_counts = torch.zeros(B, self.n_units, dtype=torch.int64)
        self.accepted_by_unit = torch.zeros(B, self.n_units, dtype=torch.int64)
        self.new_best_by_unit = torch.zeros(B, self.n_units, dtype=torch.int64)
        self.improved_by_unit = torch.zeros(B, self.n_units, dtype=torch.int64)
        self.accepted = torch.zeros(B, dtype=torch.int64)
        self.new_best = torch.zeros(B, dtype=torch.int64)
        self.improved = torch.zeros(B, dtype=torch.int64)
        self.best_trace: list[list[float]] = [[] for _ in range(B)]
        self.window = int(window)
        self.window_marks: list[int] = []
        self.window_unit_counts: list[list[list[int]]] = []
        self._window_acc = torch.zeros(B, self.n_units, dtype=torch.int64)
        self.iters = 0
        self.unit_stats = bool(unit_stats)
        self.new_best_gain_by_unit: Tensor | None = None
        self._wstat_acc: dict[str, Tensor] | None = None
        self._wstat_banked: dict[str, list[Any]] = {}
        if self.unit_stats:
            self.new_best_gain_by_unit = torch.zeros(B, self.n_units, dtype=torch.float64)
            self._wstat_acc = self._fresh_window_stats()
            self._wstat_banked = {k: [] for k in self._WINDOW_STAT_KEYS}

    def _fresh_window_stats(self) -> dict[str, Tensor]:
        def zeros(dtype: torch.dtype) -> Tensor:
            return torch.zeros(self.B, self.n_units, dtype=dtype)
        return {k: zeros(torch.float64 if k.endswith("_gain_by_unit") else torch.int64)
                for k in self._WINDOW_STAT_KEYS}

    def record(self, res: StepResult, alns: ALNSInstance,
               old_cost: Sequence[float], old_best: Sequence[float], it: int) -> None:
        """Count one completed ``ALNSInstance.step`` (zero-based iteration ``it``).

        ``old_cost`` / ``old_best`` are ``alns.costs`` / ``alns.best_costs`` before
        the step: ``res.costs[b]`` is the proposal cost, ``res.accepted[b]`` the
        acceptance flag, and a strict decrease of ``alns.best_costs[b]`` a new best.
        """
        self.iters += 1
        for b in range(self.B):
            arm = int(res.arms[b])
            head, _mode, bucket = self.cfg.arm(arm)
            unit = self.cfg.partial_arm(head, bucket)
            self.head_counts[b, head] += 1
            self.bucket_counts[b, bucket] += 1
            self.arm_counts[b, arm] += 1
            self.unit_counts[b, unit] += 1
            self._window_acc[b, unit] += 1
            if res.accepted[b]:
                self.accepted[b] += 1
                self.accepted_by_unit[b, unit] += 1
            if alns.best_costs[b] < old_best[b]:
                self.new_best[b] += 1
                self.new_best_by_unit[b, unit] += 1
            if res.costs[b] < old_cost[b]:
                self.improved[b] += 1
                self.improved_by_unit[b, unit] += 1
            if self.unit_stats:
                self._record_unit_stats(res, alns, old_cost, old_best, b, unit)
        if (it + 1) % self.window == 0:
            self.window_unit_counts.append(self._window_acc.tolist())
            self.window_marks.append(it + 1)
            self._window_acc = torch.zeros_like(self._window_acc)
            if self._wstat_acc is not None:
                for k, acc in self._wstat_acc.items():
                    self._wstat_banked[k].append(acc.tolist())
                self._wstat_acc = self._fresh_window_stats()
        if (it + 1) in self._marks:
            for b in range(self.B):
                self.best_trace[b].append(float(alns.best_costs[b]))

    def _record_unit_stats(self, res: StepResult, alns: ALNSInstance,
                           old_cost: Sequence[float], old_best: Sequence[float],
                           b: int, unit: int) -> None:
        """The ``unit_stats`` counters for instance ``b``'s step on ``unit``.

        Same three predicates as :meth:`record`'s whole-run counters, so the
        windowed counts reconcile with them exactly.
        """
        assert self.new_best_gain_by_unit is not None and self._wstat_acc is not None
        new_best = float(alns.best_costs[b])
        best_gain = float(old_best[b]) - new_best if new_best < old_best[b] else 0.0
        improved = res.costs[b] < old_cost[b]
        if best_gain:
            self.new_best_gain_by_unit[b, unit] += best_gain
        acc = self._wstat_acc
        if res.accepted[b]:
            acc["window_accepted_by_unit"][b, unit] += 1
        if new_best < old_best[b]:
            acc["window_new_best_by_unit"][b, unit] += 1
            acc["window_new_best_gain_by_unit"][b, unit] += best_gain
        if improved:
            acc["window_improved_current_by_unit"][b, unit] += 1
            acc["window_improved_current_gain_by_unit"][b, unit] += (
                float(old_cost[b]) - float(res.costs[b]))

    def to_payload(self) -> dict[str, Any]:
        """JSON-able record (per-instance rows).

        ``*_by_unit`` rows are indexed by the head x bucket unit (``units_layout``
        gives each index's pair). ``improved_current`` counts steps whose proposal was
        cheaper than the current solution before the step; ``new_best`` counts steps
        that improved the best solution. A trailing partial window is banked too.
        """
        payload: dict[str, Any] = {
            "iterations": self.iters,
            "head_counts": self.head_counts.tolist(),
            "bucket_counts": self.bucket_counts.tolist(),
            "arm_counts": self.arm_counts.tolist(),
            "unit_counts": self.unit_counts.tolist(),
            "units_layout": [[h, q] for h in range(self.n_heads)
                             for q in range(self.n_bucket)],
            "accepted_by_unit": self.accepted_by_unit.tolist(),
            "new_best_by_unit": self.new_best_by_unit.tolist(),
            "improved_current_by_unit": self.improved_by_unit.tolist(),
            "accepted": self.accepted.tolist(),
            "new_best": self.new_best.tolist(),
            "improved_current": self.improved.tolist(),
            "trace_marks": list(self.trace_marks),
            "best_trace": [list(row) for row in self.best_trace],
        }
        partial = int(self._window_acc.sum()) > 0
        windows = list(self.window_unit_counts)
        marks = list(self.window_marks)
        if partial:
            windows.append(self._window_acc.tolist())
            marks.append(self.iters)
        payload["window_iterations"] = self.window
        payload["window_marks"] = marks
        payload["window_unit_counts"] = windows
        if self._wstat_acc is not None:
            for k, acc in self._wstat_acc.items():
                banked = list(self._wstat_banked[k])
                if partial:
                    banked.append(acc.tolist())
                payload[k] = banked
        if self.new_best_gain_by_unit is not None:
            payload["new_best_gain_by_unit"] = self.new_best_gain_by_unit.tolist()
        return payload


class LoggedSelector:
    """Pass-through wrapper: draws exactly what the wrapped selector draws."""

    rule = "uniform"

    def __init__(self, selector: Selector) -> None:
        self.selector = selector

    def __call__(self, rep: SharedRepr) -> Tensor:
        return self.selector(rep)

    def observe(self, res: StepResult, alns: ALNSInstance,
                old_cost: Sequence[float], old_best: Sequence[float]) -> None:
        return None

    def state_payload(self) -> dict[str, Any]:
        """Same keys as :meth:`RouletteSelector.state_payload` where they apply (no wheel)."""
        return {"units": None, "final_weights": None, "segments_closed": 0,
                "segments": [], "rule": self.rule, "granularity": None,
                "floor_eps": None}


class RouletteSelector:
    """Ropke-Pisinger adaptive selection over destroy head x destruction bucket.

    One wheel per panel instance. Selection is ``p_k = (1 - eps) w_k / sum_j w_j +
    eps / K`` (``eps = 0`` for ``"roulette"``, ``RP_FLOOR`` for ``"floored"``).
    :meth:`observe` awards the highest
    applicable score to the unit used (``sigma1`` new global best, else ``sigma2``
    better than the current solution, else ``sigma3`` accepted though worse) and
    counts its use; every ``segment`` iterations each used unit's weight becomes
    ``(1 - rho) w_k + rho * pi_k / theta_k`` (score sum over use count), unused
    units keep theirs, and scores and uses reset. Weights are float64 on CPU.

    Each call draws, from the rollout generator, one uniform for the wheel and one
    decode mode per instance (the mode is unused by classical repair).
    """

    granularity = "head_bucket"

    def __init__(self, cfg: ArchConfig, device: torch.device, B: int,
                 generator: torch.Generator, *, rule: str) -> None:
        if rule not in ("roulette", "floored"):
            raise ValueError(f"RouletteSelector rule must be roulette|floored (got {rule!r})")
        self.cfg = cfg
        self.device = device
        self.B = B
        self.rule = rule
        self.eps = RP_FLOOR if rule == "floored" else 0.0
        self.rho = RP_RHO
        self.segment = RP_SEGMENT
        self.sigmas = RP_SIGMA
        self._gen = generator
        self.K = cfg.n_destroy_heads * len(cfg.destruction_buckets)
        self.weights = torch.full((B, self.K), RP_INIT_WEIGHT, dtype=torch.float64)
        self.scores = torch.zeros(B, self.K, dtype=torch.float64)
        self.uses = torch.zeros(B, self.K, dtype=torch.int64)
        self.pending_unit = torch.zeros(B, dtype=torch.int64)
        self.entering = self.weights.clone()       # weights at the start of the segment
        self.segments: list[dict[str, Any]] = []
        self.iters = 0
        self.segments_closed = 0

    def probabilities(self) -> Tensor:
        """``(B, K)`` selection probabilities ``(1 - eps) w / sum(w) + eps / K``."""
        total = self.weights.sum(1, keepdim=True)
        return (1.0 - self.eps) * (self.weights / total) + self.eps / self.K

    def __call__(self, _rep: SharedRepr) -> Tensor:
        gen_device = self._gen.device
        u = torch.rand((self.B,), generator=self._gen, device=gen_device).double().cpu()
        # The drawn unit is the number of cumulative probabilities ``u`` has passed.
        probs = self.probabilities()
        unit = (u[:, None] >= probs.cumsum(1)).sum(1).clamp(max=self.K - 1)
        self.pending_unit = unit
        head, bucket = self.cfg.unpack_partial_arm(unit.to(self.device))
        mode = torch.randint(self.cfg.n_decode_modes, (self.B,),
                             generator=self._gen, device=gen_device).to(self.device)
        return cast(Tensor, self.cfg.pack_arm(head, mode, bucket))

    def observe(self, res: StepResult, alns: ALNSInstance,
                old_cost: Sequence[float], old_best: Sequence[float]) -> None:
        """Score this iteration's unit and close a segment when one is complete."""
        sigma1, sigma2, sigma3 = self.sigmas
        for b in range(self.B):
            unit = int(self.pending_unit[b])
            if alns.best_costs[b] < old_best[b]:
                score = sigma1
            elif res.costs[b] < old_cost[b]:
                score = sigma2
            elif res.accepted[b]:
                score = sigma3
            else:
                score = 0.0
            if score:
                self.scores[b, unit] += score
            self.uses[b, unit] += 1
        self.iters += 1
        if self.iters % self.segment == 0:
            self.close_segment()

    def close_segment(self) -> None:
        """Apply the segment weight update, record the segment, reset scores and uses."""
        used = self.uses >= 1
        theta = self.uses.clamp(min=1).double()        # safe divisor; masked below
        updated = (1.0 - self.rho) * self.weights + self.rho * (self.scores / theta)
        entering = self.entering
        uses = self.uses
        scores = self.scores
        self.weights = torch.where(used, updated, self.weights)
        self.segments_closed += 1
        self.segments.append(self._segment_record(
            self.segments_closed, entering, uses, scores, self.weights, closed=True))
        self.entering = self.weights.clone()
        self.scores = torch.zeros_like(self.scores)
        self.uses = torch.zeros_like(self.uses)

    def _segment_record(self, index: int, entering: Tensor, uses: Tensor,
                        scores: Tensor, exiting: Tensor, *, closed: bool,
                        ) -> dict[str, Any]:
        """One JSON-able segment record (per-instance rows)."""
        return {
            "segment": index,
            "start_iteration": (index - 1) * self.segment,
            "end_iteration": (index - 1) * self.segment + (
                self.segment if closed else self.iters - (index - 1) * self.segment),
            "closed": closed,
            "entering_weights": entering.tolist(),
            "uses": uses.tolist(),
            "scores": scores.tolist(),
            "exiting_weights": exiting.tolist(),
        }

    def segment_records(self) -> list[dict[str, Any]]:
        """Closed segments plus the trailing open one, if it has any draws."""
        records = list(self.segments)
        if int(self.uses.sum()) > 0:
            records.append(self._segment_record(
                self.segments_closed + 1, self.entering, self.uses, self.scores,
                self.weights, closed=False))
        return records

    def units(self) -> list[list[int]]:
        """``[head, bucket]`` of every wheel index."""
        head, bucket = self.cfg.unpack_partial_arm(torch.arange(self.K, dtype=torch.int64))
        return [[h, b] for h, b in zip(head.tolist(), bucket.tolist())]

    def state_payload(self) -> dict[str, Any]:
        return {
            "units": self.units(),
            "final_weights": self.weights.tolist(),
            "segments_closed": self.segments_closed,
            "segment_length": self.segment,
            "rule": self.rule,
            "granularity": self.granularity,
            "floor_eps": self.eps,
            "rho": self.rho,
            "sigmas": list(self.sigmas),
            "segments": self.segment_records(),
        }
