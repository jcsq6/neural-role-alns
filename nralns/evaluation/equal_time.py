"""Equal-time evaluation: timed learned rollouts and the time-capped classical comparator.

One invocation runs one arm over a panel (instances x reading seeds), fanned out over
``--rollout-devices`` worker processes, and writes one result document.

* ``--arm learned`` times a learned cell: the solver (``--cell LDxCR``: learned
  intensifier / diversifier, classical Shaw in the related slot, classical repair
  portfolio), its learned-repair variant (``--cell LDxLR``), or classical destroy x
  learned repair (``--cell CDxLR``).  Each rollout's *solve
  clock* starts at solver invocation on the instance and stops at the end of the last
  iteration; it includes the initial construction, the static and dynamic encodes and
  every destroy-repair-accept iteration, and excludes per-process one-time costs
  (model load, CUDA context, lazy initialisation), which an untimed burn-in rollout per
  worker absorbs.  The pass also writes a *grant table*: per instance, the mean solve
  clock over the reading seeds.
* ``--arm classical`` runs the classical portfolio (role-matched classical destroy
  operators x the ``--classical-repair-pool``, uniform selection, SA acceptance) under
  an elapsed-time limit per instance: the same constant T for every instance from a
  limit record (``--limit-record/--limit-key``), or each instance's grant from a grant
  table (``--grant-table``).  The reported cost is the best solution at the last
  iteration boundary whose cumulative solve clock is within the limit (an iteration
  that would end past it is discarded).  The SA temperature follows either the elapsed
  fraction of the limit (``elapsed-fraction``) or the iteration count over
  ``--budget`` (``iteration-budget``).

Every random draw comes from :class:`~nralns.rng.ComponentRNG` streams keyed by (panel
digest, instance, reading seed, absolute iteration, component), so a row's science
does not depend on which worker ran it or in which order.

Timing is a property of the machine.  Every document records its execution pin
(machine class: CPU model, GPU count and names; fan-out width; torch thread pins), and
a classical pass refuses to run unless its machine class, fan-out width and threads per
process equal the ones recorded in the limit record or grant table it consumes: a time
limit measured on one machine class is only meaningful on that class
(:mod:`nralns.evaluation.execution`).  ``--allow-pin-mismatch`` runs anyway, printing the
mismatches and recording every compared field in ``invocation.pin_comparison``; a
limit record for the machine at hand comes from timing the learned arm on the
calibration panels and ``nralns report time-limits``.

``--capacity-tolerance-q`` is ``nralns evaluate``'s capacity tolerance (the same rule,
``Q_j`` derivation and record): it relaxes the load check of every repair the pass runs
by ``0.5 / Q_j`` (the classical arm, the classical repair of the learned arm's ``LDxCR``
cell, and the learned repair decode of its ``LDxLR`` / ``CDxLR`` cells, whose record then
carries ``learned_repair_rule``). The record enters the digested invocation, the row
identity, every row and the grant table, and a classical pass must run with the flag
exactly when the grant table it consumes was measured with it.
"""

from __future__ import annotations

import argparse
import json
import os
import queue as _queue_mod
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import torch

from ..cli import Refusal
from ..graph import ArchConfig
from ..instance import CVRPInstance
from ..panels.format import Panel, load_panel, require_single_n
from ..rng import COMPONENT_RNG_SCHEME, ComponentRNG, rand, randint
from ..search.alns import ALNSInstance, make_sa_accept
from ..search.operators import (
    CLASSICAL_DESTROY_OPS,
    CLASSICAL_REPAIR_OPS,
    capacity_tolerance_slack,
)
from ..search.state import Snapshot
from ..search.variants import (
    ClassicalDestroyALNS,
    ClassicalSlotRelatedALNS,
    ClassicalSlotRelatedLearnedRepairALNS,
    _cpu_copy,
)
from ..training.config import default_device
from .checkpoint import load_run_config, resolve_run_dir
from .execution import (
    ALLOW_PIN_MISMATCH_FLAG,
    LIMIT_RECORD_HINT,
    LIMIT_RECORD_KIND,
    append_execution_history,
    atomic_write_json,
    determinism_state,
    dispatch_order,
    host_calibration_probe,
    json_digest,
    load_limit_record,
    measure_execution_pin,
    node_id,
    open_output,
    pin_comparison,
    pin_mismatches,
    pin_process_threads,
    source_fingerprint,
    utc_now,
    warn_pin_mismatch,
)
from .paired import (
    CAPACITY_TOLERANCE_CLASSICAL_RULE,
    CAPACITY_TOLERANCE_RULE,
    _apply_role_temps,
    _validate_role_temps,
    capacity_tolerance_record,
)
from .timed_search import (
    CELLS,
    Cell,
    PreparedJob,
    add_work,
    cell_parts,
    effective_semantics,
    full_draw_selector,
    load_job_policy,
    new_work,
    prepare_job,
    read_state,
    step_work,
    sync,
    terminal_state,
)

Arm = Literal["learned", "classical"]
AnnealRule = Literal["iteration-budget", "elapsed-fraction"]
ClassicalRepairPool = Literal["mix", "regret2"]

_ARMS: tuple[Arm, ...] = ("learned", "classical")
_ANNEAL_RULES: tuple[AnnealRule, ...] = ("iteration-budget", "elapsed-fraction")

# The classical comparator's repair pool: ``mix`` draws cheapest / regret-2 insertion
# uniformly (the paired evaluation's ``classical_both`` cell), ``regret2`` uses regret-2 alone
# (``classical_regret2``).  The destroy side is the role-matched classical portfolio
# {worst, random, shaw} with the destruction bucket drawn uniformly.
_CLASSICAL_REPAIR_POOLS: tuple[ClassicalRepairPool, ...] = ("mix", "regret2")
_CLASSICAL_REPAIR_POOL_OPS: dict[ClassicalRepairPool, tuple[str, ...]] = {
    "mix": ("cheapest", "regret2"),
    "regret2": ("regret2",),
}
_CLASSICAL_REPAIR_POOL_LABELS: dict[ClassicalRepairPool, str] = {
    "mix": "MIX", "regret2": "R2"}
_CLASSICAL_REPAIR_POOL_EVAL_CELL: dict[ClassicalRepairPool, str] = {
    "mix": "classical_both", "regret2": "classical_regret2"}


def _classical_repair_pool_payload(pool: ClassicalRepairPool) -> dict[str, Any]:
    """The recorded description of a classical repair pool."""
    return {
        "pool": pool,
        "label": _CLASSICAL_REPAIR_POOL_LABELS[pool],
        "repair_ops": list(_CLASSICAL_REPAIR_POOL_OPS[pool]),
        "repair_selection": "uniform per iteration over repair_ops (repair stream)",
        "destroy_ops": list(CLASSICAL_DESTROY_OPS),
        "destroy_selection": (
            "uniform over destroy_ops x uniform over the trained destruction "
            "buckets (arm stream), i.e. mu_C = U over head x size"),
        "eval_panel_cell": _CLASSICAL_REPAIR_POOL_EVAL_CELL[pool],
        "semantics": (
            "policy-free classical destroy portfolio x the named repair pool "
            "under uniform selection and SA acceptance: the algorithm of the "
            "named paired-evaluation cell (nralns.search.variants), run without an "
            "encode, on this tool's component-keyed RNG streams (same algorithm, "
            "not bitwise the paired-evaluation rollout)"),
    }


_ARTIFACT_KIND = "equal_time_eval_v1"
_GRANT_KIND = "equal_time_grant_table_v1"

# Quoted into every document, so a reader never has to reconstruct them from the code.
_CLOCK_SEMANTICS = (
    "per-instance solve clock: starts at solver invocation on the instance, "
    "stops at the end of the last counted iteration; INCLUDES static encode, "
    "dynamic encode, initial-solution construction and all destroy-repair-accept "
    "iterations; EXCLUDES per-process one-time costs (model load, CUDA context, "
    "compile/JIT warmup), which the >=1 untimed burn-in rollout per worker "
    "absorbs"
)
_ENFORCEMENT_SEMANTICS = (
    "best solution at the LAST iteration boundary whose cumulative elapsed solve "
    "clock <= grant; enforced at iteration granularity, UNDER-RUN NEVER OVER-RUN "
    "(the <=-one-iteration conservative bias against classical is recorded, not "
    "corrected). The sole boundary with no earlier boundary to fall back to is "
    "the initial-solution construction: a grant below the setup clock reports "
    "sigma_0 at 0 counted iterations and is FLAGGED per row (solve.over_run is "
    "measured, not asserted; solve.under_run_seconds goes negative) and counted "
    "in diagnostics.over_run_rows"
)
_ANNEAL_SEMANTICS: dict[str, str] = {
    "iteration-budget": (
        "frac = min(1, it / budget) with budget the granting pass's iteration "
        "budget: the learned arm's per-iteration SA schedule with a tau_end tail "
        "once the classical arm outruns it. Trajectory is a deterministic prefix; "
        "the cap only decides where it is truncated"),
    "elapsed-fraction": (
        "frac = min(1, elapsed / grant): a complete anneal over the granted "
        "elapsed time, i.e. the same anneal shape in time as the learned arm's "
        "anneal over its own clock. The trajectory depends on the realized clock "
        "and is NOT reproducible across repetitions of the same (instance, seed)"),
}

_EPS = 1e-9


# ---------------------------------------------------------------------------
# The timed rollouts.  Both arms share the clock: device sync -> perf_counter at
# solver invocation, the solver's own construction, the iteration loop, then
# device sync -> perf_counter at the last counted iteration boundary.
# ---------------------------------------------------------------------------
@dataclass
class TimedRun:
    """One timed rollout: its science, its clock, and its best-so-far trace."""

    scientific: dict[str, Any]
    solve: dict[str, Any]
    improvements: list[list[float]] = field(default_factory=list)


def _fresh_instance(inst: CVRPInstance) -> CVRPInstance:
    """A new instance from ``inst``'s raw depot/coords/demand, with an empty ``_cache``.

    The distance matrix is recomputed as ``load_panel`` computes it, so the instance
    is bitwise the panel's; called inside the clock, it makes every rollout pay for
    the instance-static caches (kNN graph, Laplacian PE, host mirrors) itself.
    """
    all_coords = torch.cat([inst.depot[None, :], inst.coords], dim=0)
    distance = torch.cdist(
        all_coords, all_coords, compute_mode="donot_use_mm_for_euclid_dist")
    return CVRPInstance(
        depot=inst.depot, coords=inst.coords, demand=inst.demand, distance=distance)


# --time-trace (learned arm): the best-so-far trace gains the cumulative solve clock
# and the solve block gains ``mark_elapsed`` every _TIME_TRACE_MARK_EVERY iterations.
_TIME_TRACE_MARK_EVERY = 100
_MARK_ELAPSED_SEMANTICS = (
    "--time-trace: cumulative solve clock (seconds since the solve-start mark, "
    "read after a device _sync) at every completed absolute iteration that is a "
    "multiple of 100, keyed by that iteration; the boundary k_T = the last key "
    "whose value <= T. Observation only: no draw, search state or stopping rule "
    "depends on it")
_FRESH_INSTANCE_SEMANTICS = (
    "--fresh-instance: every timed rollout and every burn-in rebuilt its "
    "CVRPInstance from the panel's raw depot/coords/demand right after the "
    "solve-start mark (distance matrix recomputed as load_panel does, empty "
    "_cache), so the kNN static graph, the Laplacian PE and every other "
    "instance-static cache were built INSIDE that rollout's clock and never "
    "shared across rollouts")


# ---------------------------------------------------------------------------
# The learned cells with the Shaw slot.  The loop classes are search.variants'
# ClassicalSlotRelatedALNS (classical repair) and ClassicalSlotRelatedLearnedRepairALNS
# (learned repair): the loops the paired evaluation's ``classical_slot_related`` /
# ``classical_slot_related_lr`` cells run.  The mixin below observes only and changes
# no draw: it wraps the classical repair ops to fill the per-step work counters.
# ---------------------------------------------------------------------------
class _TimedClassicalSlotObservation:
    """Observation-only mixin over a :class:`ClassicalSlotALNS` loop (B=1)."""

    def __init__(self, inst: list[CVRPInstance], policy: Any) -> None:
        super().__init__(inst, policy)  # ty: ignore[too-many-positional-arguments]
        if len(inst) != 1:
            raise ValueError("the timed classical-slot loop is a B=1 runner")
        self._work_counter: dict[str, int] = {}
        counter_of = self

        def counted(op: Any) -> Any:
            def run(inst_cpu: CVRPInstance, partial: list[list[int]],
                    order: list[int], **kwargs: Any) -> Any:
                return op(inst_cpu, partial, order,
                          work_counter=counter_of._work_counter, **kwargs)
            return run

        # Instance attribute: the variants' ``_repair`` indexes ``self._REPAIR_OPS``.
        self._REPAIR_OPS = tuple(
            counted(op) for op in getattr(type(self), "_REPAIR_OPS"))  # noqa: B009 (mixin)

    def _repair(self, rep: Any, partial_arm: torch.Tensor, mode: torch.Tensor,
                removed_b: list[list[int]], *, generator: torch.Generator | None,
                count_work: bool = False) -> Any:
        self._work_counter = {}
        routes, costs, work = super()._repair(  # ty: ignore[unresolved-attribute]
            rep, partial_arm, mode, removed_b, generator=generator,
            count_work=count_work)
        if count_work:
            work = [{
                "repair_insertions": float(self._work_counter.get("repair_insertions", 0)),
                "candidate_evaluations": float(
                    self._work_counter.get("candidate_evaluations", 0)),
            }]
        return routes, costs, work


class _TimedClassicalSlotRelatedALNS(_TimedClassicalSlotObservation,
                                     ClassicalSlotRelatedALNS):
    """The paired evaluation's ``classical_slot_related`` loop + the observation mixin."""


def _learned_runner(
    cell: Cell,
    policy: Any,
    inst: CVRPInstance,
    tau0: float,
    tau_end: float,
) -> ALNSInstance:
    """The B=1 rollout loop of a learned cell, with SA acceptance."""
    destroy, repair = cell_parts(cell)
    if destroy == "CD":
        out: ALNSInstance = ClassicalDestroyALNS([inst], policy)
    elif repair == "LR":
        out = ClassicalSlotRelatedLearnedRepairALNS([inst], policy)
    else:
        out = _TimedClassicalSlotRelatedALNS([inst], policy)
    out.accept = make_sa_accept(tau0, tau_end)
    return out


@torch.no_grad()
def _run_learned_timed(
    policy: Any,
    inst: CVRPInstance,
    *,
    cell: Cell,
    panel_key: str,
    instance_id: int | str,
    reading: int | str,
    budget: int,
    marks: tuple[int, ...],
    tau0: float,
    tau_end: float,
    fresh_instance: bool = False,
    time_trace: bool = False,
    capacity_slack: float | None = None,
) -> TimedRun:
    """One timed B=1 learned-cell rollout to ``budget``.

    ``fresh_instance`` rebuilds ``inst`` right after the solve-start mark
    (:func:`_fresh_instance`).  ``time_trace`` is observation only: improvement
    points become ``[iteration, cumulative_elapsed_seconds, best_cost]`` and
    ``solve.mark_elapsed`` records the synced cumulative clock every 100 iterations.
    ``capacity_slack`` (``0.5 / Q_j``) is the capacity tolerance of the cell's repair,
    classical or learned; ``None`` keeps the default load check.
    """
    sync(inst.device)
    solve_started = time.perf_counter()
    if fresh_instance:
        inst = _fresh_instance(inst)
    alns: Any = _learned_runner(cell, policy, inst, tau0, tau_end)
    if capacity_slack is not None:
        alns.capacity_slack = [float(capacity_slack)]
    alns.total_iters = budget
    sync(alns.device)
    setup_seconds = time.perf_counter() - solve_started

    factory = ComponentRNG(
        panel_key, instance_id, reading, device=alns.device)
    work = new_work()
    reads: dict[str, Any] = {}
    improvements: list[list[float]] = (
        [[0.0, setup_seconds, float(alns.best_costs[0])]] if time_trace
        else [[0.0, float(alns.best_costs[0])]])
    mark_elapsed: dict[str, float] = {}
    accepted_count = 0

    while alns.iter < budget:
        streams = factory.for_iteration(alns.iter)
        selector = full_draw_selector(alns, streams.arm)
        result = alns.step(selector, generator=streams, count_work=True)
        add_work(work, step_work(result))
        accepted_count += int(bool(result.accepted[0]))
        best = float(alns.best_costs[0])
        if best < improvements[-1][-1] - _EPS:
            if time_trace:
                improvements.append(
                    [float(alns.iter), time.perf_counter() - solve_started, best])
            else:
                improvements.append([float(alns.iter), best])
        if alns.iter in marks:
            reads[str(alns.iter)] = read_state(alns, work)
        if time_trace and alns.iter % _TIME_TRACE_MARK_EVERY == 0:
            sync(alns.device)
            mark_elapsed[str(alns.iter)] = time.perf_counter() - solve_started
    sync(alns.device)
    elapsed_seconds = time.perf_counter() - solve_started

    scientific = {
        "rng": factory.identity(),
        "start_iteration": 0,
        "budget": budget,
        "reads": reads,
        "terminal": terminal_state(alns),
        "work": work,
        "acceptance_count": accepted_count,
        "trajectory_length": alns.iter,
    }
    solve: dict[str, Any] = {
        "elapsed_seconds": elapsed_seconds,
        "setup_seconds": setup_seconds,
        "iteration_seconds": elapsed_seconds - setup_seconds,
        "iterations_counted": alns.iter,
        "clock": _CLOCK_SEMANTICS,
        "clock_marks": {
            "solve_started": solve_started,
            "last_counted_boundary": solve_started + elapsed_seconds,
            "note": (
                "raw process-relative time.perf_counter() values, meaningful "
                "only for interval arithmetic within this row; they exist so "
                "the host-calibration probe's exclusion from the clock is "
                "machine-checkable rather than asserted"),
        },
    }
    if fresh_instance:
        solve["fresh_instance"] = True
    if time_trace:
        solve["mark_elapsed"] = mark_elapsed
        solve["mark_elapsed_semantics"] = _MARK_ELAPSED_SEMANTICS
    return TimedRun(
        scientific=scientific,
        solve=solve,
        improvements=improvements,
    )


def _classical_frac(
    rule: AnnealRule,
    *,
    iteration: int,
    elapsed: float,
    budget: int,
    grant_seconds: float,
) -> float:
    """The SA fraction of the classical arm under ``rule``."""
    if rule == "iteration-budget":
        return min(1.0, iteration / max(1, budget))
    if rule == "elapsed-fraction":
        return min(1.0, elapsed / max(grant_seconds, 1e-12))
    raise ValueError(f"unknown classical anneal rule {rule!r}")


def _run_classical_capped(
    inst: CVRPInstance,
    cfg: ArchConfig,
    *,
    panel_key: str,
    instance_id: int | str,
    reading: int | str,
    grant_seconds: float,
    budget: int,
    anneal: AnnealRule,
    tau0: float,
    tau_end: float,
    classical_repair_pool: ClassicalRepairPool,
    max_iterations: int = 0,
    marks: tuple[int, ...] = (),
    fresh_instance: bool = False,
    capacity_slack: float | None = None,
) -> TimedRun:
    """One classical-portfolio rollout capped by an elapsed-time grant.

    The clock starts at the arm's own solver invocation (the same
    :meth:`~nralns.search.state.Snapshot.initial` construction the learned runners
    perform) and stops at the last counted iteration boundary.  An iteration whose
    end would push the clock past ``grant_seconds`` is discarded, so the reported
    solution is an under-run of the grant -- except when the grant is shorter than
    the construction itself: then the row reports the initial solution at 0 counted
    iterations and ``solve.over_run`` is True.  ``max_iterations`` (0 = none) is an
    additional iteration ceiling.

    Per iteration: the arm stream draws the destroy operator and the destruction
    bucket, the destroy stream drives the removal operator, the repair stream draws
    the insertion operator from ``classical_repair_pool``, and the acceptance
    stream draws ``u``.  Under the ``iteration-budget`` anneal the trajectory is a
    deterministic prefix that the grant only truncates.  ``capacity_slack``
    (``0.5 / Q_j``) is passed to every repair call as its capacity tolerance; ``None``
    keeps the default load check.  It draws nothing.
    """
    ops = list(CLASSICAL_DESTROY_OPS.values())
    repairs = [CLASSICAL_REPAIR_OPS[name]
               for name in _CLASSICAL_REPAIR_POOL_OPS[classical_repair_pool]]
    accept = make_sa_accept(tau0, tau_end)
    n = inst.n_nodes

    sync(inst.device)
    solve_started = time.perf_counter()
    if fresh_instance:
        inst = _fresh_instance(inst)
    routes = [list(route) for route in Snapshot.initial(cfg, inst).routes]
    cost = float(inst.solution_cost(routes))
    sync(inst.device)
    setup_seconds = time.perf_counter() - solve_started

    factory = ComponentRNG(panel_key, instance_id, reading, device=inst.device)
    work = new_work()
    best_cost = cost
    best_routes = [list(route) for route in routes]
    counted_iterations = 0
    counted_elapsed = setup_seconds
    accepted_count = 0
    reads: dict[str, Any] = {}
    improvements: list[list[float]] = [[0.0, setup_seconds, best_cost]]
    over_run_elapsed: float | None = None
    ceiling_hit = False

    while True:
        if max_iterations and counted_iterations >= max_iterations:
            ceiling_hit = True
            break
        if counted_elapsed >= grant_seconds:
            break
        streams = factory.for_iteration(counted_iterations)
        frac = _classical_frac(
            anneal,
            iteration=counted_iterations,
            elapsed=counted_elapsed,
            budget=budget,
            grant_seconds=grant_seconds,
        )
        destroy = ops[randint(len(ops), streams.arm)]
        bucket = randint(len(cfg.destruction_buckets), streams.arm)
        q = cfg.num_to_remove(n, bucket)
        order = destroy(inst, routes, q, generator=streams.destroy)
        removed = set(order)
        partial = [
            kept for route in routes
            if (kept := [c for c in route if c not in removed])
        ]
        counter: dict[str, int] = {}
        repair = repairs[randint(len(repairs), streams.repair)]
        proposal = (
            repair(inst, partial, order, work_counter=counter)
            if capacity_slack is None
            else repair(inst, partial, order, work_counter=counter,
                        capacity_slack=capacity_slack))
        new_cost = float(inst.solution_cost(proposal))
        u = rand(streams.acceptance)
        accepted = bool(accept(cost, new_cost, frac, u))

        elapsed = time.perf_counter() - solve_started
        if elapsed > grant_seconds:
            # Over-run: this iteration is not counted and its state is discarded.
            over_run_elapsed = elapsed
            break

        if accepted:
            routes, cost = proposal, new_cost
            if new_cost < best_cost - _EPS:
                best_cost = new_cost
                best_routes = [list(route) for route in proposal]
        counted_iterations += 1
        counted_elapsed = elapsed
        accepted_count += int(accepted)
        add_work(work, {
            "removed_customers": len(order),
            "repaired_customers": int(counter.get("repair_insertions", 0)),
            "candidate_evaluations": int(counter.get("candidate_evaluations", 0)),
        })
        if best_cost < improvements[-1][2] - _EPS:
            improvements.append(
                [float(counted_iterations), counted_elapsed, best_cost])
        if counted_iterations in marks:
            # Observation at a completed boundary: no draw, no state change.
            reads[str(counted_iterations)] = {
                "incumbent_cost": cost,
                "best_cost": best_cost,
                "routes_sha256": json_digest(routes),
                "best_routes_sha256": json_digest(best_routes),
                "work": dict(work),
                "acceptance_count": accepted_count,
            }

    scientific = {
        "arm": "classical",
        "anneal": anneal,
        "rng": factory.identity(),
        "start_iteration": 0,
        "reads": reads,
        "terminal": {
            "incumbent_cost": cost,
            "best_cost": best_cost,
            "routes_sha256": json_digest(routes),
            "best_routes_sha256": json_digest(best_routes),
        },
        "work": work,
        "acceptance_count": accepted_count,
        "trajectory_length": counted_iterations,
        "classical_repair_pool": _classical_repair_pool_payload(classical_repair_pool),
    }
    solve: dict[str, Any] = {
        "elapsed_seconds": counted_elapsed,
        "setup_seconds": setup_seconds,
        "iteration_seconds": counted_elapsed - setup_seconds,
        "iterations_counted": counted_iterations,
        "grant_seconds": float(grant_seconds),
        "under_run_seconds": float(grant_seconds) - counted_elapsed,
        # Measured, not asserted: True only when the grant did not cover the
        # initial construction (no earlier boundary to fall back to).
        "over_run": counted_elapsed > float(grant_seconds),
        "first_over_run_elapsed_seconds": over_run_elapsed,
        "iteration_ceiling_hit": ceiling_hit,
        "clock": _CLOCK_SEMANTICS,
        "clock_marks": {
            "solve_started": solve_started,
            "last_counted_boundary": solve_started + counted_elapsed,
            "note": (
                "raw process-relative time.perf_counter() values, meaningful "
                "only for interval arithmetic within this row; they exist so "
                "the host-calibration probe's exclusion from the clock is "
                "machine-checkable rather than asserted"),
        },
        "enforcement": _ENFORCEMENT_SEMANTICS,
    }
    if fresh_instance:
        solve["fresh_instance"] = True
    return TimedRun(
        scientific=scientific,
        solve=solve,
        improvements=improvements,
    )


# ---------------------------------------------------------------------------
# Grant table (written by the learned pass, consumed by a classical pass).
# ---------------------------------------------------------------------------
def _grant_rows(
    rows: list[dict[str, Any]],
    *,
    readings: tuple[int, ...],
    cell: Cell,
    execution_pin: dict[str, Any],
) -> list[dict[str, Any]]:
    """Per-instance grants: the mean solve clock over the reading seeds."""
    by_instance: dict[int, dict[int, dict[str, Any]]] = {}
    for row in rows:
        by_instance.setdefault(
            int(row["instance_id"]), {})[int(row["reading_seed"])] = row
    out: list[dict[str, Any]] = []
    for instance_id in sorted(by_instance):
        per_reading = by_instance[instance_id]
        missing = [r for r in readings if r not in per_reading]
        if missing:
            raise ValueError(
                f"instance {instance_id} is missing reading seeds {missing}; "
                "a grant table may only be built from a complete learned pass")
        elapsed = [
            float(per_reading[r]["solve"]["elapsed_seconds"]) for r in readings]
        setup = [
            float(per_reading[r]["solve"]["setup_seconds"]) for r in readings]
        variance = statistics.variance(elapsed) if len(elapsed) > 1 else 0.0
        out.append({
            "instance_id": instance_id,
            "cell": cell,
            "reading_seeds": list(readings),
            "elapsed_seconds_by_reading": {
                str(r): float(per_reading[r]["solve"]["elapsed_seconds"])
                for r in readings
            },
            "setup_seconds_by_reading": {
                str(r): float(per_reading[r]["solve"]["setup_seconds"])
                for r in readings
            },
            # Carried for the host-contention comparison; not part of the grant.
            "host_calibration_seconds_by_reading": {
                str(r): float(per_reading[r]["host_calibration"]["seconds"])
                for r in readings
            },
            "host_calibration_seconds_median": statistics.median([
                float(per_reading[r]["host_calibration"]["seconds"])
                for r in readings
            ]),
            "grant_seconds": sum(elapsed) / len(elapsed),
            "elapsed_seconds_variance": variance,
            "elapsed_seconds_var_of_mean": variance / len(elapsed),
            "setup_seconds_mean": sum(setup) / len(setup),
            "execution_pin": execution_pin,
            "dispatch": {
                str(r): per_reading[r]["execution"]["dispatch"] for r in readings
            },
            "node_id_by_reading": {
                str(r): per_reading[r]["execution"]["node_id"] for r in readings
            },
        })
    return out


def _grant_table_document(
    output: dict[str, Any],
    *,
    readings: tuple[int, ...],
    cell: Cell,
    execution_pin: dict[str, Any],
) -> dict[str, Any]:
    rows = _grant_rows(
        output["rows"], readings=readings, cell=cell, execution_pin=execution_pin)
    role_temps = output["invocation"].get("role_temps")
    if role_temps is not None:
        for row in rows:
            row["role_temps"] = list(role_temps)
    classical_slots = output["invocation"].get("classical_slots")
    if classical_slots is not None:
        for row in rows:
            row["classical_slots"] = list(classical_slots)
    capacity_tolerance_q = output["invocation"].get("capacity_tolerance_q")
    if capacity_tolerance_q is not None:
        for row in rows:
            row["capacity_tolerance_q"] = True
    grants = [float(row["grant_seconds"]) for row in rows]
    var_of_mean = [float(row["elapsed_seconds_var_of_mean"]) for row in rows]
    return {
        "kind": _GRANT_KIND,
        "version": 1,
        "cell": cell,
        "label": output["invocation"]["label"],
        "source_artifact_invocation_sha256": output["invocation_sha256"],
        "invocation": output["invocation"],
        "clock": _CLOCK_SEMANTICS,
        "enforcement": _ENFORCEMENT_SEMANTICS,
        "execution_pin": execution_pin,
        "determinism": output["invocation"]["determinism"],
        **({"role_temps": list(role_temps)} if role_temps is not None else {}),
        **({"classical_slots": list(classical_slots)}
           if classical_slots is not None else {}),
        **({"fresh_instance": True}
           if output["invocation"].get("fresh_instance") else {}),
        **({"time_trace": True}
           if output["invocation"].get("time_trace") else {}),
        **({"capacity_tolerance_q": capacity_tolerance_q}
           if capacity_tolerance_q is not None else {}),
        "rows": rows,
        "summary": {
            "instances": len(rows),
            "grant_seconds_mean": (
                sum(grants) / len(grants) if grants else 0.0),
            "grant_seconds_total": sum(grants),
            "host_calibration_seconds_median": (
                statistics.median([
                    float(row["host_calibration_seconds_median"])
                    for row in rows
                ]) if rows else 0.0),
            "var_of_mean_mean": (
                sum(var_of_mean) / len(var_of_mean) if var_of_mean else 0.0),
        },
    }


def _load_grant_table(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read + structurally validate a grant table; returns (document, fingerprint)."""
    source = Path(path).expanduser()
    try:
        document = json.loads(source.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read grant table {source}: {exc}") from exc
    if not isinstance(document, dict) or document.get("kind") != _GRANT_KIND:
        raise ValueError(
            f"{source} is not a {_GRANT_KIND} document "
            f"(kind={document.get('kind') if isinstance(document, dict) else None!r})")
    rows = document.get("rows")
    invocation = document.get("invocation")
    if (not isinstance(invocation, dict)
            or document.get("source_artifact_invocation_sha256")
            != json_digest(invocation)):
        raise ValueError(
            f"grant table {source} source invocation digest is absent or invalid")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"grant table {source} carries no rows")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"grant table {source} has a non-object row")
        for key in ("instance_id", "cell", "grant_seconds", "execution_pin"):
            if key not in row:
                raise ValueError(
                    f"grant table {source} row is missing {key!r}")
        if not float(row["grant_seconds"]) > 0.0:
            raise ValueError(
                f"grant table {source} instance {row['instance_id']} has a "
                f"non-positive grant {row['grant_seconds']!r}")
    return document, source_fingerprint(source)


def _grant_field(document: dict[str, Any], key: str) -> Any:
    """A learned-pass setting a grant table records at the top level, in its source
    invocation and in every row; refuse a table where they disagree."""
    recorded = [document.get(key),
                cast(dict[str, Any], document["invocation"]).get(key),
                *(row.get(key) for row in document["rows"])]
    first = recorded[0]
    if any(value != first for value in recorded):
        raise ValueError(
            f"grant table {key} are internally inconsistent (top level, source "
            "invocation and grant rows disagree); it is not a single learned "
            "pass's table")
    return first


def _grant_role_temps(document: dict[str, Any]) -> list[float] | None:
    first = _grant_field(document, "role_temps")
    return None if first is None else [float(t) for t in first]


def _grant_classical_slots(document: dict[str, Any]) -> list[int] | None:
    first = _grant_field(document, "classical_slots")
    return None if first is None else [int(s) for s in first]


def _grant_capacity_tolerance_q(document: dict[str, Any]) -> dict[str, Any] | None:
    """The capacity-tolerance record a grant table was measured under (``None``: without).

    The top-level record must equal the source invocation's, and every grant row must
    carry ``capacity_tolerance_q: true`` exactly when the record exists; anything else is
    not a single learned pass's table.
    """
    top = document.get("capacity_tolerance_q")
    source = cast(dict[str, Any], document["invocation"]).get("capacity_tolerance_q")
    rows = [row.get("capacity_tolerance_q") for row in document["rows"]]
    want_row = None if top is None else True
    if top != source or any(value != want_row for value in rows) or (
            top is not None and not isinstance(top, dict)):
        raise ValueError(
            "grant table capacity_tolerance_q is internally inconsistent (top level, "
            "source invocation and grant rows disagree); it is not a single learned "
            "pass's table")
    return None if top is None else dict(top)


def _assert_grant_capacity_tolerance(
    table: dict[str, Any] | None,
    mine: dict[str, Any] | None,
    *,
    selected_size: int,
    source: str,
) -> None:
    """A grant table and the classical pass consuming it run the same load check.

    Both directions are refused (table with the tolerance and pass without, or the
    reverse); with both on, the table's classical rule and slack must equal the pass's
    (a table measured by a learned-repair cell records the classical rule without its
    "learned repair unchanged" clause) and its ``Q_j`` must equal the pass's on the
    consumed panel prefix.
    """
    if table is None and mine is None:
        return
    if table is None or mine is None:
        raise ValueError(
            f"grant table {source} was measured "
            f"{'without' if table is None else 'with'} --capacity-tolerance-q but this "
            f"classical pass runs {'with' if mine is not None else 'without'} it; a grant "
            "table and its consumer must run the same classical load check")
    table_caps = table.get("capacities")
    rule = table.get("rule")
    if rule == CAPACITY_TOLERANCE_CLASSICAL_RULE and "learned_repair_rule" in table:
        rule = CAPACITY_TOLERANCE_RULE
    if (rule != mine["rule"] or table.get("slack") != mine["slack"]
            or not isinstance(table_caps, list)
            or list(table_caps[:selected_size]) != list(mine["capacities"])):
        raise ValueError(
            f"grant table {source} records a capacity-tolerance rule, slack or "
            "per-instance Q_j that differs from this pass's on the consumed panel prefix")


def _grant_pin_problems(
    document: dict[str, Any],
    *,
    execution_pin: dict[str, Any],
) -> list[str]:
    """Where this pass's execution pin differs from the grant table's (header + rows)."""
    problems: list[str] = []
    header = document.get("execution_pin")
    if isinstance(header, dict):
        for line in pin_mismatches(header, execution_pin, label="grant table"):
            problems.append(f"table header {line}")
    else:
        problems.append("grant table has no execution_pin header")
    for row in document["rows"]:
        row_pin = row.get("execution_pin")
        if not isinstance(row_pin, dict):
            problems.append(
                f"row instance {row.get('instance_id')} has no execution_pin")
            continue
        for line in pin_mismatches(row_pin, execution_pin, label="grant table"):
            problems.append(f"row instance {row.get('instance_id')} {line}")
    return problems


def _pin_refusal(problems: list[str], *, what: str, measured: str, hint: str) -> str:
    head = problems[:12]
    more = "" if len(problems) <= 12 else f"\n- ... {len(problems) - 12} more"
    return (f"equal-time execution pin REFUSAL: this pass does not match the {what} "
            f"(machine class / fan-out width / threads per process); {measured} "
            f"measured on that configuration. {hint}.\n- " + "\n- ".join(head) + more)


# ---------------------------------------------------------------------------
# Limit record (classical arm; exclusive with --grant-table): the constant time
# limit T of a key, read by :func:`nralns.evaluation.execution.load_limit_record`.
# ---------------------------------------------------------------------------
# The SA schedule (sa_tau0, sa_tau_end) the classical comparator runs at: the
# trained solver's, asserted against the --run-dir config.
_LIMIT_RECORD_SA: tuple[float, float] = (0.02, 0.001)
_LIMIT_RECORD_SEMANTICS = (
    "constant per-key elapsed-time limit: grant_seconds = T = "
    "keys[KEY].T_seconds of the limit record for EVERY instance of the served "
    "panel and every reading seed (no per-instance grant table)")


# ---------------------------------------------------------------------------
# Worker state.
# ---------------------------------------------------------------------------
@dataclass
class _WorkerState:
    """Everything one worker process needs to produce timed rows, plus its burn-in."""

    arm: Arm
    panel: Panel
    insts: list[CVRPInstance]
    cfg: ArchConfig
    tau0: float
    tau_end: float
    budget: int
    marks: tuple[int, ...]
    label: str
    cell: Cell
    execution_pin: dict[str, Any]
    node_id: dict[str, Any]
    identity: dict[str, Any]
    device: torch.device
    policy: Any = None
    # CPU-resident copies of ``insts`` for the host-calibration probe, made once
    # here so no probe ever times a device->host copy.
    probe_insts: list[CVRPInstance] = field(default_factory=list)
    stored_epoch: int | None = None
    effective: dict[str, Any] = field(default_factory=dict)
    grants: dict[int, float] = field(default_factory=dict)
    anneal: AnnealRule = "iteration-budget"
    max_iterations: int = 0
    warmup: dict[str, Any] = field(default_factory=dict)
    classical_marks: tuple[int, ...] = ()
    classical_repair_pool: ClassicalRepairPool | None = None
    role_temps: tuple[float, ...] | None = None
    classical_slots: tuple[int, ...] | None = None
    fresh_instance: bool = False
    time_trace: bool = False
    limit_source: dict[str, Any] | None = None
    # The capacity tolerance (both arms): Q_j of the selected prefix, None = off.
    capacity_tolerance_q: tuple[int, ...] | None = None

    def capacity_slack(self, instance_id: int) -> float | None:
        """``0.5 / Q_j`` of ``instance_id`` under the capacity tolerance, else ``None``."""
        if self.capacity_tolerance_q is None:
            return None
        return capacity_tolerance_slack(self.capacity_tolerance_q[instance_id])


def _row_id(identity: dict[str, Any], instance_id: int, reading: int) -> str:
    return json_digest({
        **identity, "instance_id": instance_id, "reading_seed": reading})


def _build_worker_state(
    *,
    arm: Arm,
    panel: Panel,
    selected_size: int,
    job: PreparedJob | None,
    run_config: Any,
    label: str,
    cell: Cell,
    budget: int,
    marks: tuple[int, ...],
    identity: dict[str, Any],
    device: torch.device,
    execution_pin: dict[str, Any],
    grants: dict[int, float],
    anneal: AnnealRule,
    max_iterations: int,
    classical_marks: tuple[int, ...] = (),
    classical_repair_pool: ClassicalRepairPool | None = None,
    role_temps: tuple[float, ...] | None = None,
    classical_slots: tuple[int, ...] | None = None,
    fresh_instance: bool = False,
    time_trace: bool = False,
    limit_source: dict[str, Any] | None = None,
    capacity_tolerance_q: tuple[int, ...] | None = None,
) -> _WorkerState:
    optimization = run_config.optimization
    cfg = run_config.arch_config.to_arch_config()
    insts = panel.instances[:selected_size]
    state = _WorkerState(
        arm=arm,
        panel=panel,
        insts=insts,
        cfg=cfg,
        tau0=float(optimization.sa_tau0),
        tau_end=float(optimization.sa_tau_end),
        budget=budget,
        marks=marks,
        label=label,
        cell=cell,
        execution_pin=execution_pin,
        node_id=node_id(),
        identity=identity,
        device=device,
        grants=grants,
        anneal=anneal,
        max_iterations=max_iterations,
        classical_marks=classical_marks,
        classical_repair_pool=classical_repair_pool,
        role_temps=role_temps,
        classical_slots=classical_slots,
        fresh_instance=fresh_instance,
        time_trace=time_trace,
        limit_source=limit_source,
        capacity_tolerance_q=capacity_tolerance_q,
    )
    if arm == "learned":
        assert job is not None
        holder, stored_epoch = load_job_policy(job, device)
        _apply_role_temps(holder, role_temps)
        state.policy = holder.policy
        state.cfg = holder.cfg
        state.stored_epoch = stored_epoch
        state.effective = effective_semantics(
            holder.cfg,
            n_customers=insts[0].n_nodes,
            budget=budget,
            tau0=state.tau0,
            tau_end=state.tau_end,
            device=device,
        )
    else:
        assert classical_repair_pool is not None
        state.insts = [_cpu_copy(inst) for inst in insts]
        state.effective = {
            "sa": {
                "kind": "relative-worsening simulated annealing",
                "tau0": state.tau0,
                "tau_end": state.tau_end,
                "fraction_denominator": budget,
                "clock": "absolute iteration",
                "anneal_rule": anneal,
                "anneal_semantics": _ANNEAL_SEMANTICS[anneal],
            },
            "bucket": {
                "fractions": [float(v) for v in cfg.destruction_buckets],
                "q_for_panel_n": [
                    cfg.num_to_remove(insts[0].n_nodes, index)
                    for index in range(len(cfg.destruction_buckets))
                ],
                "panel_n_customers": insts[0].n_nodes,
                "full_draw": "uniform over trained bucket indices",
            },
            "device": {
                "name": "cpu",
                "type": "cpu",
                "note": (
                    "the policy-free classical arm runs on CPU copies of the "
                    "panel instances, as every classical operator in the package "
                    "does; it builds no policy and performs no encode"),
            },
            "component_rng_scheme": COMPONENT_RNG_SCHEME,
            "repair_pool": _classical_repair_pool_payload(classical_repair_pool),
        }
    # ``_cpu_copy`` is the identity on the (already CPU-resident) classical
    # instances, so both arms probe identically-resident data.
    state.probe_insts = [_cpu_copy(inst) for inst in state.insts]
    return state


def _run_timed_unit(
    state: _WorkerState,
    instance_id: int,
    reading: int,
) -> tuple[dict[str, Any], TimedRun]:
    """One timed rollout: the host-calibration probe, then the rollout.

    The probe completes before the rollout's sync and solve-start mark, so the two
    windows are disjoint (the recorded marks show it).
    """
    host_calibration = host_calibration_probe(
        state.probe_insts[instance_id], state.cfg)
    if state.arm == "learned":
        return host_calibration, _run_learned_timed(
            state.policy,
            state.insts[instance_id],
            cell=state.cell,
            panel_key=state.panel.content_sha256,
            instance_id=instance_id,
            reading=reading,
            budget=state.budget,
            marks=state.marks,
            tau0=state.tau0,
            tau_end=state.tau_end,
            fresh_instance=state.fresh_instance,
            time_trace=state.time_trace,
            capacity_slack=state.capacity_slack(instance_id),
        )
    assert state.classical_repair_pool is not None
    return host_calibration, _run_classical_capped(
        state.insts[instance_id],
        state.cfg,
        panel_key=state.panel.content_sha256,
        instance_id=instance_id,
        reading=reading,
        grant_seconds=state.grants[instance_id],
        budget=state.budget,
        anneal=state.anneal,
        tau0=state.tau0,
        tau_end=state.tau_end,
        classical_repair_pool=state.classical_repair_pool,
        max_iterations=state.max_iterations,
        marks=state.classical_marks,
        fresh_instance=state.fresh_instance,
        capacity_slack=state.capacity_slack(instance_id),
    )


def _run_warmup(state: _WorkerState, rollouts: int) -> None:
    """Untimed burn-in rollouts of this arm on instance 0, before any timed rollout.

    They absorb the per-process one-time costs the clock excludes (CUDA context,
    lazy initialisation, allocator growth) and run on their own ``"warmup-<i>"``
    reading streams, so they never touch a scientific stream.
    """
    started = time.perf_counter()
    for index in range(rollouts):
        if state.arm == "learned":
            _run_learned_timed(
                state.policy,
                state.insts[0],
                cell=state.cell,
                panel_key=state.panel.content_sha256,
                instance_id=0,
                reading=f"warmup-{index}",
                budget=state.budget,
                marks=(),
                tau0=state.tau0,
                tau_end=state.tau_end,
                fresh_instance=state.fresh_instance,
                time_trace=state.time_trace,
                capacity_slack=state.capacity_slack(0),
            )
        else:
            assert state.classical_repair_pool is not None
            _run_classical_capped(
                state.insts[0],
                state.cfg,
                panel_key=state.panel.content_sha256,
                instance_id=0,
                reading=f"warmup-{index}",
                grant_seconds=state.grants[min(state.grants)],
                budget=state.budget,
                anneal=state.anneal,
                tau0=state.tau0,
                tau_end=state.tau_end,
                classical_repair_pool=state.classical_repair_pool,
                max_iterations=state.max_iterations,
                fresh_instance=state.fresh_instance,
                capacity_slack=state.capacity_slack(0),
            )
    state.warmup = {
        "rollouts": int(rollouts),
        "seconds": time.perf_counter() - started,
        "scope": "untimed burn-in; excluded from grants and reads",
        "pid": os.getpid(),
    }


def _build_row(
    state: _WorkerState,
    *,
    instance_id: int,
    reading: int,
    dispatch_index: int,
    started_utc: str,
    finished_utc: str,
    run: TimedRun,
    host_calibration: dict[str, Any],
) -> dict[str, Any]:
    """One result row.

    ``improvement_trace`` is the best-so-far step function given by its improvement
    points (``improvement_trace_columns`` names their fields).
    """
    row: dict[str, Any] = {
        "row_id": _row_id(state.identity, instance_id, reading),
        "kind": f"equal_time_{state.arm}",
        "arm": state.arm,
        "label": state.label,
        "cell": state.cell,
        "destroy": cell_parts(state.cell)[0],
        "repair": cell_parts(state.cell)[1],
        "instance_id": instance_id,
        "reading_seed": reading,
        "effective_semantics": state.effective,
        "rollout": run.scientific,
        "solve": run.solve,
        "host_calibration": host_calibration,
        "work": run.scientific["work"],
        "improvement_trace": run.improvements,
        "improvement_trace_columns": (
            ["iteration", "best_cost"]
            if state.arm == "learned" and not state.time_trace
            else ["iteration", "cumulative_elapsed_seconds", "best_cost"]),
        "execution": {
            "node_id": state.node_id,
            "node_class": state.execution_pin["node_class"],
            "fanout_width": state.execution_pin["fanout_width"],
            "thread_pins": state.execution_pin["thread_pins"],
            "warmup": state.warmup,
            "dispatch": {
                "index": dispatch_index,
                "started_utc": started_utc,
                "finished_utc": finished_utc,
                "pid": os.getpid(),
            },
        },
    }
    if state.arm == "learned":
        row["stored_checkpoint_epoch"] = state.stored_epoch
        if state.role_temps is not None:
            row["role_temps"] = list(state.role_temps)
        if state.classical_slots is not None:
            row["classical_slots"] = list(state.classical_slots)
        if state.time_trace:
            row["time_trace"] = True
    else:
        assert state.classical_repair_pool is not None
        row["grant_seconds"] = state.grants[instance_id]
        if state.limit_source is not None:
            row["limit_source"] = dict(state.limit_source)
        # ``cell`` stays the granting cell (whose time was consumed); this names
        # the comparator.
        row["classical_repair_pool"] = state.classical_repair_pool
        row["classical_cell"] = (
            f"CDx{_CLASSICAL_REPAIR_POOL_LABELS[state.classical_repair_pool]}")
    if state.fresh_instance:
        row["fresh_instance"] = True
    if state.capacity_tolerance_q is not None:
        row["capacity_tolerance_q"] = {
            "capacity": int(state.capacity_tolerance_q[instance_id]),
            "slack": state.capacity_slack(instance_id),
        }
    return row


# ---------------------------------------------------------------------------
# Worker pool (--rollout-devices).  The fan-out width sets the contention being
# timed, so it is part of the execution pin; row content does not depend on it.
# ---------------------------------------------------------------------------
_EQ_WORKER: dict[str, Any] = {}


def _eq_worker_init(device_q, payload: dict[str, Any]) -> None:
    """Claim a device token, rebuild this worker's state, run its burn-in."""
    # First thing in the fresh interpreter: the only point at which
    # torch.set_num_interop_threads is guaranteed to take effect.
    pin_process_threads()
    try:
        device = device_q.get(timeout=120)
    except _queue_mod.Empty:
        raise RuntimeError(
            "equal-time rollout worker found no free device token after 120s -- "
            "a previous worker for this slot crashed hard during init") from None
    try:
        state = _worker_state_from_payload(payload, device=device)
        _run_warmup(state, int(payload["warmup_rollouts"]))
        _EQ_WORKER.clear()
        _EQ_WORKER["state"] = state
        _EQ_WORKER["device"] = str(device)
    except BaseException:
        device_q.put(device)
        raise
    print(
        f"[eq worker {os.getpid()}] ready on {device} "
        f"(burn-in {state.warmup['rollouts']} rollout(s), "
        f"{state.warmup['seconds']:.2f}s)",
        flush=True)


def _worker_state_from_payload(
    payload: dict[str, Any],
    *,
    device: str,
) -> _WorkerState:
    """Rebuild a worker state from picklable primitives."""
    arm = cast(Arm, payload["arm"])
    dev = torch.device(device)
    panel = load_panel(
        payload["panel_path"], device="cpu" if arm == "classical" else dev)
    job: PreparedJob | None = None
    if arm == "learned":
        job = prepare_job(
            label=payload["label"],
            group="equal-time",
            run_dir=payload["run_dir"],
            epoch=int(payload["epoch"]),
            cell=cast(Cell, payload["cell"]),
        )
        run_config = job.run_config
    else:
        run_config = load_run_config(resolve_run_dir(payload["run_dir"]))
    return _build_worker_state(
        arm=arm,
        panel=panel,
        selected_size=int(payload["selected_size"]),
        job=job,
        run_config=run_config,
        label=str(payload["label"]),
        cell=cast(Cell, payload["cell"]),
        budget=int(payload["budget"]),
        marks=tuple(payload["marks"]),
        identity=payload["identity"],
        device=dev if arm == "learned" else torch.device("cpu"),
        execution_pin=payload["execution_pin"],
        grants={int(k): float(v) for k, v in payload["grants"].items()},
        anneal=cast(AnnealRule, payload["anneal"]),
        max_iterations=int(payload["max_iterations"]),
        classical_marks=tuple(payload["classical_marks"]),
        classical_repair_pool=cast(
            ClassicalRepairPool | None, payload["classical_repair_pool"]),
        role_temps=(None if payload["role_temps"] is None
                    else tuple(float(t) for t in payload["role_temps"])),
        classical_slots=(None if payload["classical_slots"] is None
                         else tuple(int(s) for s in payload["classical_slots"])),
        fresh_instance=bool(payload["fresh_instance"]),
        time_trace=bool(payload["time_trace"]),
        limit_source=payload["limit_source"],
        capacity_tolerance_q=(
            None if payload.get("capacity_tolerance_q") is None
            else tuple(int(q) for q in payload["capacity_tolerance_q"])),
    )


def _eq_run_unit(unit: tuple[int, int, int]) -> dict[str, Any]:
    """Run one (dispatch_index, instance, reading) unit; return its row."""
    dispatch_index, instance_id, reading = unit
    state: _WorkerState = _EQ_WORKER["state"]
    started = utc_now()
    host_calibration, run = _run_timed_unit(state, instance_id, reading)
    row = _build_row(
        state,
        instance_id=instance_id,
        reading=reading,
        dispatch_index=dispatch_index,
        started_utc=started,
        finished_utc=utc_now(),
        run=run,
        host_calibration=host_calibration,
    )
    return {"row": row, "device": _EQ_WORKER["device"]}


def _canonicalize_rows(
    output: dict[str, Any],
    *,
    readings: tuple[int, ...],
) -> None:
    """Fixed (instance, reading) row order, independent of dispatch/completion."""
    order = {reading: index for index, reading in enumerate(readings)}
    output["rows"].sort(
        key=lambda row: (int(row["instance_id"]), order[row["reading_seed"]]))


# ---------------------------------------------------------------------------
# Result document.
# ---------------------------------------------------------------------------
def _output_document(
    *,
    arm: Arm,
    label: str,
    cell: Cell,
    panel: Panel,
    selected_size: int,
    budget: int,
    marks: tuple[int, ...],
    readings: tuple[int, ...],
    job: PreparedJob | None,
    grant_source: dict[str, Any] | None,
    anneal: AnnealRule | None,
    max_iterations: int,
    warmup_rollouts: int,
    dispatch_seed: int,
    fanout_width: int,
    execution_pin: dict[str, Any],
    device: torch.device,
    classical_marks: tuple[int, ...] = (),
    classical_repair_pool: ClassicalRepairPool | None = None,
    role_temps: list[float] | None = None,
    classical_slots: list[int] | None = None,
    fresh_instance: bool = False,
    time_trace: bool = False,
    limit_source: dict[str, Any] | None = None,
    capacity_tolerance_q: dict[str, Any] | None = None,
    compared_pin: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The (empty) result document; its digested ``invocation`` keys resume."""
    invocation: dict[str, Any] = {
        "version": 1,
        "arm": arm,
        "label": label,
        "cell": cell,
        "panel": panel.reference(selected_size=selected_size),
        "budget": budget,
        "marks": list(marks),
        "reading_seeds": list(readings),
        "job": job.reference() if job is not None else None,
        "grant_source": grant_source,
        "classical_anneal": anneal,
        "classical_anneal_semantics": (
            None if anneal is None else _ANNEAL_SEMANTICS[anneal]),
        "classical_max_iterations": max_iterations,
        "warmup_rollouts": warmup_rollouts,
        "dispatch_seed": dispatch_seed,
        "fanout_width": fanout_width,
        "execution_pin": execution_pin,
        "determinism": determinism_state(),
        "device": str(device),
        "rng_scheme": COMPONENT_RNG_SCHEME,
        "clock": _CLOCK_SEMANTICS,
        "enforcement": _ENFORCEMENT_SEMANTICS if arm == "classical" else None,
    }
    if classical_repair_pool is not None:
        invocation["classical_repair_pool"] = _classical_repair_pool_payload(
            classical_repair_pool)
        if classical_marks:
            invocation["classical_absolute_marks"] = list(classical_marks)
    if role_temps is not None:
        # Learned arm: the override; classical arm: the paired learned pass's.
        invocation["role_temps"] = list(role_temps)
    if classical_slots is not None:
        invocation["classical_slots"] = list(classical_slots)
    if fresh_instance:
        invocation["fresh_instance"] = True
        invocation["fresh_instance_semantics"] = _FRESH_INSTANCE_SEMANTICS
    if time_trace:
        invocation["time_trace"] = True
        invocation["time_trace_semantics"] = _MARK_ELAPSED_SEMANTICS
    if limit_source is not None:
        invocation["limit_source"] = dict(limit_source)
        invocation["limit_semantics"] = _LIMIT_RECORD_SEMANTICS
    if capacity_tolerance_q is not None:
        invocation["capacity_tolerance_q"] = json.loads(json.dumps(capacity_tolerance_q))
    if compared_pin is not None:
        # Only under --allow-pin-mismatch: compared pin field -> {record, here, match}.
        invocation["pin_comparison"] = compared_pin
    return {
        "kind": _ARTIFACT_KIND,
        "arm": arm,
        "complete": False,
        "execution_complete": False,
        "invocation_sha256": json_digest(invocation),
        "invocation": invocation,
        "rows": [],
        "execution_history": [],
        "grant_table": None,
        "diagnostics": None,
    }


def _diagnostics(output: dict[str, Any]) -> dict[str, Any]:
    """Descriptive summary of a completed pass."""
    rows = output["rows"]
    iterations = [int(row["solve"]["iterations_counted"]) for row in rows]
    elapsed = [float(row["solve"]["elapsed_seconds"]) for row in rows]
    setup = [float(row["solve"]["setup_seconds"]) for row in rows]
    probe = [float(row["host_calibration"]["seconds"]) for row in rows]
    # The probe window must end at or before the solve-start mark of its rollout.
    overlaps = sum(
        1 for row in rows
        if float(row["host_calibration"]["finished_mark"])
        > float(row["solve"]["clock_marks"]["solve_started"])
    )
    out: dict[str, Any] = {
        "scope": "descriptive only",
        "rows": len(rows),
        "iterations_counted": {
            "median": statistics.median(iterations) if iterations else 0,
            "mean": (sum(iterations) / len(iterations)) if iterations else 0.0,
            "min": min(iterations) if iterations else 0,
            "max": max(iterations) if iterations else 0,
        },
        "elapsed_seconds": {
            "mean": (sum(elapsed) / len(elapsed)) if elapsed else 0.0,
            "total": sum(elapsed),
        },
        "setup_seconds": {
            "mean": (sum(setup) / len(setup)) if setup else 0.0,
            "share_of_elapsed": (
                sum(setup) / sum(elapsed) if sum(elapsed) > 0 else 0.0),
        },
        "host_calibration_seconds": {
            "median": statistics.median(probe) if probe else 0.0,
            "mean": (sum(probe) / len(probe)) if probe else 0.0,
            "min": min(probe) if probe else 0.0,
            "max": max(probe) if probe else 0.0,
            "rows": len(probe),
            "excluded_from": ["solve clock", "grants"],
        },
        "probe_clock_exclusion": {
            "rule": (
                "every host-calibration probe must finish at or before the "
                "solve-start mark of the rollout it precedes"),
            "rows_checked": len(rows),
            "overlapping_rows": overlaps,
            "holds": overlaps == 0,
        },
    }
    if output["arm"] == "classical":
        under = [float(row["solve"]["under_run_seconds"]) for row in rows]
        out["under_run_seconds"] = {
            "mean": (sum(under) / len(under)) if under else 0.0,
            "max": max(under) if under else 0.0,
            "min": min(under) if under else 0.0,
            "negative_rows": sum(1 for value in under if value < 0.0),
        }
        # Rows whose grant did not cover the initial construction (should be 0).
        out["over_run_rows"] = sum(
            1 for row in rows if row["solve"].get("over_run") is True)
        out["iteration_ceiling_hits"] = sum(
            1 for row in rows if row["solve"].get("iteration_ceiling_hit"))
    nodes = sorted({
        str(row["execution"]["node_id"]["node"]) for row in rows})
    out["node_ids"] = nodes
    out["single_node"] = len(nodes) <= 1
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nralns equal-time",
        description=(
            "Equal-time comparison (Sections 4.3 and 5.6, Tables 10 and 11). One invocation runs "
            "one arm over a panel (instances x reading seeds) on --rollout-devices worker processes "
            "and writes one result document. --arm learned times a learned cell for --budget "
            "iterations: each rollout's solve clock covers the initial construction, the encodes and "
            "every iteration. It also writes a grant table: the per-instance time limits, the mean "
            "solve time of each instance over the reading seeds. --arm classical runs classical ALNS "
            "(worst, random and Shaw removal with the --classical-repair-pool repair) under an "
            "elapsed-time limit per instance: the common limit T(n) of a limit record "
            "(--limit-record / --limit-key; Table 10) or each instance's time from a learned pass's "
            "grant table (--grant-table; the sensitivity check of Section 5.6). Its cost is the best "
            "solution at the last iteration that ends within the limit. A time limit holds only on "
            "the machine it was measured on: a classical pass refuses a record or table whose "
            "execution pin differs from this machine's unless --allow-pin-mismatch is given."))
    parser.add_argument(
        "--arm", choices=_ARMS, required=True,
        help=(
            "'learned' times one learned cell and writes its grant table; "
            "'classical' runs the classical portfolio under a time limit (limit "
            "record or grant table)"))
    parser.add_argument("--label", required=True, help="label recorded in every row")
    parser.add_argument(
        "--cell", choices=CELLS, default=None,
        help=(
            "learned arm: the cell to time: LDxCR = the solver (learned intensifier and "
            "diversifier, classical Shaw removal in the related slot, classical repair; "
            "evaluate's classical_slot_related), LDxLR = the solver's destroy side with the "
            "learned repair head (classical_slot_related_lr), CDxLR = classical destroy with the "
            "learned repair head (classical_destroy). Classical arm with --limit-record: the "
            "cell of the run configuration the pass takes its annealing schedule and destruction "
            "buckets from"))
    parser.add_argument(
        "--run-dir", default=None,
        help=(
            "the run directory holding the checkpoint (learned arm) or the config "
            "source (classical arm with --limit-record); a grant-table classical "
            "pass inherits it from the table"))
    parser.add_argument(
        "--epoch", type=int, default=None,
        help="checkpoint epoch (checkpoints/ckpt_epoch<E>.pt; the released solvers: 0)")
    parser.add_argument("--panel-path", required=True,
                        help="panel JSON (nralns panel uniform / import / xml100 / x)")
    parser.add_argument("--panel-size", type=int, default=None,
                        help="run only the first N panel instances (default: all)")
    parser.add_argument(
        "--budget", type=int, default=None,
        help=(
            "learned arm: the iteration budget (default 2000). Classical arm: with "
            "--limit-record REQUIRED (the iteration-budget anneal denominator and "
            "the --classical-marks bound); with --grant-table inherited from the "
            "table"))
    parser.add_argument(
        "--marks", type=int, nargs="*", default=[],
        help=(
            "learned arm: extra absolute iterations to read (the budget read is "
            "always recorded)"))
    parser.add_argument(
        "--reading-seeds", type=int, nargs="+", default=[0, 1, 2, 3],
        help="reading seeds: one rollout stream per instance and seed (default: 0 1 2 3)")
    parser.add_argument(
        "--grant-out", default=None,
        help=(
            "learned arm: where to write the grant table, the per-instance time limits "
            "(default: <out stem>_grants.json)"))
    parser.add_argument(
        "--grant-table", default=None,
        help=(
            "classical arm: a learned pass's grant table, consumed as a "
            "per-instance elapsed-time limit (exclusive with --limit-record)"))
    parser.add_argument(
        "--classical-anneal", choices=_ANNEAL_RULES, default=None,
        help=(
            "classical arm, required: 'iteration-budget' anneals over --budget "
            "iterations (frac = it / budget, then tau_end; deterministic "
            "trajectory), 'elapsed-fraction' over the time limit (frac = elapsed / "
            "limit; depends on the realized clock)"))
    parser.add_argument(
        "--classical-max-iterations", type=int, default=0,
        help=(
            "classical arm: stop after N counted iterations even if the time "
            "limit is not reached (0 = no ceiling); recorded as "
            "iteration_ceiling_hit"))
    parser.add_argument(
        "--classical-repair-pool", choices=_CLASSICAL_REPAIR_POOLS, default=None,
        help=(
            "classical arm, required: the repair pool ('mix' = uniform over "
            "cheapest / regret-2 insertion, 'regret2' = regret-2 alone)"))
    parser.add_argument(
        "--classical-marks", type=int, nargs="*", default=[],
        help=(
            "classical arm: completed iterations at which to read costs, route "
            "digests, work and acceptance count (a mark the time-limited rollout "
            "never reaches is absent)"))
    parser.add_argument(
        "--role-temps", type=float, nargs=3, default=None,
        metavar=("T_INT", "T_DIV", "T_REL"),
        help=(
            "learned arm: override the destroy heads' role temperatures "
            "(intensifier, diversifier, related). Classical arm with "
            "--grant-table: the paired learned pass's temperatures, which must "
            "equal the table's"))
    parser.add_argument(
        "--limit-record", default=None, metavar="JSON",
        help=(
            "classical arm: an equal_time_limit_record_v1 document; every instance "
            "and reading seed gets the limit T = keys[KEY].T_seconds. Requires "
            "--limit-key, --budget and --run-dir/--epoch/--cell (the config "
            "source, whose SA schedule must be 0.02 / 0.001); the record's "
            "execution pin must equal this pass's"))
    parser.add_argument(
        "--limit-key", default=None, metavar="KEY",
        help="with --limit-record: the record key whose T_seconds is the limit")
    parser.add_argument(
        "--fresh-instance", action="store_true",
        help=(
            "rebuild each rollout's instance from the panel's raw coordinates "
            "inside the clock, so instance-static caches (kNN graph, Laplacian PE) "
            "are paid by every rollout"))
    parser.add_argument(
        "--time-trace", action="store_true",
        help=(
            "learned arm: record the cumulative clock with every improvement point "
            "and every 100 iterations (solve.mark_elapsed)"))
    parser.add_argument(
        "--capacity-tolerance-q", action="store_true",
        help=(
            "capacity tolerance, as in nralns evaluate: add 0.5/Q_j to the bound of the "
            "repair load check, so routes loaded exactly to the capacity Q_j are accepted and "
            "over-full ones still rejected (Q_j: the instance's cvrplib block, else the "
            "panel's recorded capacity). Applies to the classical arm's insertions and to "
            "every learned cell's repair (classical insertion in LDxCR, the learned repair "
            "decode in LDxLR and CDxLR). A classical pass uses it exactly when the grant "
            "table it consumes was measured with it. The paper's XML100 runs use it on "
            "every classical-repair pass (the LDxCR timing, regret-2 at T and the "
            "per-instance time check); no other result does"))
    parser.add_argument(
        "--warmup-rollouts", type=int, default=1,
        help="untimed burn-in rollouts per worker before any timed rollout; they absorb "
             "one-time costs such as model loading (>= 1; default: %(default)s)")
    parser.add_argument(
        "--dispatch-seed", type=int, default=70,
        help="seed of the randomized (instance, reading) dispatch order; it changes no random "
             "draw of a rollout (default: %(default)s)")
    parser.add_argument(
        "--device", default=None,
        help="learned arm: the policy device; every --rollout-devices entry must equal it (default: the device "
             "recorded in the run's config.json, else cuda, mps or cpu, whichever is available)")
    parser.add_argument(
        "--rollout-devices", nargs="+", required=True, metavar="DEV",
        help=(
            "one worker process per entry (repeat a device to oversubscribe). The "
            "number of workers is part of the execution pin: it sets the "
            "contention being timed"))
    parser.add_argument("--out", required=True, help="result JSON path")
    parser.add_argument(
        "--resume", action="store_true",
        help="resume a matching incomplete document at row granularity")
    parser.add_argument(
        ALLOW_PIN_MISMATCH_FLAG, action="store_true",
        help=(
            "classical arm: run even if this machine's execution pin (CPU model, GPU "
            "count and names, fan-out width, threads per process) differs from the "
            "limit record's or grant table's; the mismatches are printed and every "
            "compared field is recorded in invocation.pin_comparison. Also lets "
            "--resume continue a document on another machine. Without it such a run "
            "is refused: a time limit is only meaningful on the machine class it "
            "was measured on"))
    return parser


def _validate_args(args: argparse.Namespace, panel: Panel) -> tuple[
        int, tuple[int, ...], tuple[int, ...]]:
    if args.budget <= 0:
        raise ValueError("--budget must be positive")
    if args.warmup_rollouts < 1:
        raise ValueError("--warmup-rollouts must be >= 1")
    if args.classical_max_iterations < 0:
        raise ValueError("--classical-max-iterations must be >= 0")
    selected_size = panel.size if args.panel_size is None else args.panel_size
    if not 0 < selected_size <= panel.size:
        raise ValueError(
            f"--panel-size must be in [1, {panel.size}], got {selected_size}")
    marks = tuple(sorted(set([*args.marks, args.budget])))
    if any(mark <= 0 or mark > args.budget for mark in marks):
        raise ValueError("every --marks value must be in [1, budget]")
    readings = tuple(dict.fromkeys(args.reading_seeds))
    if not readings:
        raise ValueError("--reading-seeds must be non-empty")
    return selected_size, marks, readings


def _run_pass(
    *,
    state_payload: dict[str, Any],
    units: list[tuple[int, int, int]],
    rollout_devices: list[str],
    output: dict[str, Any],
    out_path: Path,
    done: set[str],
) -> None:
    """Execute the pending units across the worker pool, writing after every row."""
    if not units:
        return
    ctx = torch.multiprocessing.get_context("spawn")
    device_q = ctx.Queue()
    for device in rollout_devices:
        device_q.put(device)
    try:
        with ProcessPoolExecutor(
                max_workers=len(rollout_devices), mp_context=ctx,
                initializer=_eq_worker_init,
                initargs=(device_q, state_payload)) as pool:
            # Submit everything at once, so all workers start together.
            futures = {pool.submit(_eq_run_unit, unit): unit for unit in units}
            for fut in as_completed(futures):
                result = fut.result()
                row = result["row"]
                if row["row_id"] in done:
                    continue
                output["rows"].append(row)
                done.add(row["row_id"])
                atomic_write_json(out_path, output)
                print(
                    f"[eq] instance {row['instance_id']} reading "
                    f"{row['reading_seed']} [{result['device']}]: "
                    f"{row['solve']['elapsed_seconds']:.3f}s, "
                    f"{row['solve']['iterations_counted']} iters "
                    f"({len(output['rows'])} rows)",
                    flush=True)
    finally:
        device_q.close()
        device_q.join_thread()


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Torch determinism stays off for timing; the state is recorded in every document.
    pin_process_threads()

    arm = cast(Arm, args.arm)
    role_temps: list[float] | None = None
    classical_slots: tuple[int, ...] | None = None
    if args.role_temps is not None:
        try:
            role_temps = list(_validate_role_temps(args.role_temps, len(args.role_temps)))
        except ValueError as exc:
            parser.error(str(exc))
    anneal: AnnealRule | None = None
    grant_source: dict[str, Any] | None = None
    grants: dict[int, float] = {}
    grant_document: dict[str, Any] | None = None
    limit_mode = args.limit_record is not None or args.limit_key is not None
    if args.budget is None:
        if limit_mode and arm == "classical":
            parser.error(
                "--limit-record requires --budget N: it is the iteration-budget "
                "anneal denominator and the --classical-marks bound")
        args.budget = 2000
    if arm == "learned":
        for flag, value in (("--grant-table", args.grant_table),
                            ("--classical-anneal", args.classical_anneal),
                            ("--classical-repair-pool", args.classical_repair_pool),
                            ("--limit-record", args.limit_record),
                            ("--limit-key", args.limit_key)):
            if value is not None:
                parser.error(f"{flag} is reserved for --arm classical")
        if args.classical_marks:
            parser.error("--classical-marks is reserved for --arm classical")
        if args.cell is None or args.run_dir is None or args.epoch is None:
            parser.error("--arm learned requires --cell, --run-dir and --epoch")
        # The learned-destroy cells run classical Shaw removal in the related slot
        # (slot 2), recorded as the slot set ``[2]``.
        classical_slots = None if args.cell == "CDxLR" else (2,)
    else:
        if args.time_trace:
            parser.error(
                "--time-trace is reserved for --arm learned: the classical arm's "
                "improvement trace already carries the cumulative solve clock")
        if args.marks:
            parser.error(
                "--marks is reserved for --arm learned: the classical arm's "
                "iteration count is an outcome of the time limit; use "
                "--classical-marks")
        if args.grant_out is not None:
            parser.error("--grant-out is reserved for --arm learned")
        if args.classical_repair_pool is None:
            parser.error("--arm classical requires --classical-repair-pool")
        if args.classical_anneal is None:
            parser.error(
                "--arm classical requires --classical-anneal "
                "{iteration-budget,elapsed-fraction}")
        anneal = cast(AnnealRule, args.classical_anneal)
        if limit_mode:
            if args.limit_record is None or args.limit_key is None:
                parser.error("--limit-record and --limit-key must be given together")
            for flag, value in (("--grant-table", args.grant_table),
                                ("--role-temps", args.role_temps)):
                if value is not None:
                    parser.error(f"--limit-record is mutually exclusive with {flag}")
            if args.run_dir is None or args.epoch is None or args.cell is None:
                parser.error(
                    "--limit-record requires --run-dir PATH --epoch E --cell C: "
                    "the config source (SA schedule, destruction buckets)")
        else:
            if args.grant_table is None:
                parser.error(
                    "--arm classical requires --grant-table PATH or "
                    "--limit-record JSON --limit-key KEY")
            for flag, value in (("--cell", args.cell), ("--epoch", args.epoch),
                                ("--run-dir", args.run_dir)):
                if value is not None:
                    parser.error(
                        f"{flag} does not apply with --grant-table: the classical "
                        "pass inherits its cell and source job from the table")
            try:
                grant_document, fingerprint = _load_grant_table(args.grant_table)
            except ValueError as exc:
                parser.error(str(exc))
            assert grant_document is not None
            grants = {
                int(row["instance_id"]): float(row["grant_seconds"])
                for row in grant_document["rows"]
            }
            grant_source = {
                "path": str(Path(args.grant_table).expanduser()),
                "source": fingerprint,
                "cell": grant_document["cell"],
                "label": grant_document["label"],
                "budget": grant_document["invocation"]["budget"],
                "reading_seeds": grant_document["invocation"]["reading_seeds"],
                "panel": grant_document["invocation"]["panel"],
                "job": grant_document["invocation"]["job"],
                "held_constant_across_reading_seeds": True,
                "determinism": grant_document.get("determinism"),
            }
            try:
                grant_role_temps = _grant_role_temps(grant_document)
                grant_slots = _grant_classical_slots(grant_document)
            except ValueError as exc:
                parser.error(str(exc))
            if grant_role_temps != role_temps:
                # A classical pass is paired with one learned pass; it must declare
                # that pass's temperatures.
                parser.error(
                    f"grant table {args.grant_table} was measured with role "
                    f"temperatures {grant_role_temps} (None = the checkpoint's own), "
                    f"but this pass declares --role-temps {role_temps}")
            if grant_role_temps is not None:
                grant_source["role_temps"] = grant_role_temps
            if grant_slots is not None:
                grant_source["classical_slots"] = grant_slots
            for flag_key in ("fresh_instance", "time_trace"):
                if grant_document.get(flag_key):
                    grant_source[flag_key] = True

    # The learned arm and the limit-record classical arm name their job explicitly;
    # a grant-table classical pass takes it from the table's source invocation
    # (whose job records the run directory under the key "attempt").
    explicit_job = arm == "learned" or limit_mode
    cell: Cell = (
        cast(Cell, args.cell) if explicit_job
        else cast(Cell, cast(dict[str, Any], grant_document)["cell"]))
    run_dir_token = (
        args.run_dir if explicit_job
        else cast(dict[str, Any], grant_document)["invocation"]["job"]["attempt"])
    epoch = (
        int(args.epoch) if explicit_job
        else int(cast(dict[str, Any], grant_document)
                 ["invocation"]["job"]["requested_epoch"]))
    budget = (
        int(args.budget) if explicit_job
        else int(cast(dict[str, Any], grant_document)["invocation"]["budget"]))

    job: PreparedJob | None = None
    try:
        if explicit_job:
            job = prepare_job(
                label=args.label,
                group="equal-time-limit-record" if limit_mode else "equal-time",
                run_dir=run_dir_token, epoch=epoch, cell=cell)
            run_dir = job.run_dir
            run_config = job.run_config
        else:
            run_dir = resolve_run_dir(run_dir_token)
            run_config = load_run_config(run_dir)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    device = torch.device("cpu") if arm == "classical" else torch.device(
        args.device or run_config.runtime.device or default_device())
    panel = load_panel(
        args.panel_path, device="cpu" if arm == "classical" else device)
    args.budget = budget
    try:
        selected_size, marks, readings = _validate_args(args, panel)
        require_single_n(panel.instances[:selected_size], consumer="equal_time")
    except ValueError as exc:
        parser.error(str(exc))
    capacity_record: dict[str, Any] | None = None
    if args.capacity_tolerance_q:
        try:
            capacity_record = capacity_tolerance_record(
                panel, selected_size, learned_repair=(
                    arm == "learned" and cell_parts(cast(Cell, args.cell))[1] == "LR"))
        except ValueError as exc:
            raise Refusal(str(exc)) from exc
    if grant_document is not None:
        try:
            grant_capacity = _grant_capacity_tolerance_q(grant_document)
            _assert_grant_capacity_tolerance(
                grant_capacity, capacity_record, selected_size=selected_size,
                source=str(args.grant_table))
        except ValueError as exc:
            raise Refusal(str(exc)) from exc
        if grant_capacity is not None:
            assert grant_source is not None
            grant_source["capacity_tolerance_q"] = True
    limit_document: dict[str, Any] | None = None
    limit_source: dict[str, Any] | None = None
    if limit_mode:
        sa = (float(run_config.optimization.sa_tau0),
              float(run_config.optimization.sa_tau_end))
        if sa != _LIMIT_RECORD_SA:
            parser.error(
                f"--run-dir {run_dir}'s SA schedule (sa_tau0, sa_tau_end) {sa} "
                f"!= {_LIMIT_RECORD_SA}, the schedule the classical comparator runs at")
        try:
            limit_document, limit_fingerprint, limit_entry, limit_source = (
                load_limit_record(
                    args.limit_record, key=str(args.limit_key),
                    panel_content_sha256=panel.content_sha256,
                    selected_size=selected_size))
        except ValueError as exc:
            parser.error(str(exc))
        grants = {
            instance_id: float(limit_source["T_seconds"])
            for instance_id in range(selected_size)}
        grant_source = {
            "kind": LIMIT_RECORD_KIND,
            "path": str(Path(args.limit_record).expanduser()),
            "source": limit_fingerprint,
            "limit_source": dict(limit_source),
            "status": limit_entry.get("status"),
            "calibration_panel": limit_entry.get("calibration_panel"),
            "measurand": _LIMIT_RECORD_SEMANTICS,
            "held_constant_across_instances_and_reading_seeds": True,
            "classical_sa": {
                "sa_tau0": _LIMIT_RECORD_SA[0],
                "sa_tau_end": _LIMIT_RECORD_SA[1],
            },
        }
    if arm == "classical":
        marks = ()
        classical_marks = tuple(args.classical_marks)
        if any(mark <= 0 or mark > budget for mark in classical_marks):
            parser.error("every --classical-marks value must be in [1, budget]")
        if tuple(sorted(set(classical_marks))) != classical_marks:
            parser.error("--classical-marks must be strictly increasing and unique")
        missing = [
            instance_id for instance_id in range(selected_size)
            if instance_id not in grants
        ]
        if missing:
            parser.error(
                f"grant table has no grant for panel instances {missing[:8]}"
                f"{' ...' if len(missing) > 8 else ''}; the classical pass covers "
                "exactly the instances the granting pass measured")
    else:
        classical_marks = ()

    rollout_devices = [
        spec for entry in args.rollout_devices for spec in entry.split()]
    for spec in rollout_devices:
        if arm == "learned" and torch.device(spec) != device:
            parser.error(
                f"--rollout-devices entry {spec!r} must match the base "
                f"--device {str(device)!r}")
        if arm == "classical" and torch.device(spec).type != "cpu":
            # The classical arm runs on CPU; a device token would be an inert label
            # on a worker slot, and the worker count is part of the pin.
            parser.error(
                f"--rollout-devices entry {spec!r} is invalid for --arm classical: "
                "it runs on CPU. Pass 'cpu' once per worker process")
    fanout_width = len(rollout_devices)
    execution_pin = measure_execution_pin(fanout_width)

    # A time limit is only meaningful on the machine class it was measured on.
    recorded_pin: dict[str, Any] | None = None
    if arm == "classical":
        if limit_mode:
            what = f"limit record {args.limit_record}"
            recorded_pin = cast(dict[str, Any], limit_document)["execution_pin"]
            problems = pin_mismatches(recorded_pin, execution_pin, label="limit record")
            refusal = _pin_refusal(problems, what=what, measured="T was",
                                   hint=LIMIT_RECORD_HINT)
        else:
            what = f"grant table {args.grant_table}"
            table = cast(dict[str, Any], grant_document)
            header = table.get("execution_pin")
            recorded_pin = header if isinstance(header, dict) else {}
            problems = _grant_pin_problems(table, execution_pin=execution_pin)
            refusal = _pin_refusal(
                problems, what=what, measured="the grants are times",
                hint=("Run on the configuration the table was measured on, or pass "
                      f"{ALLOW_PIN_MISMATCH_FLAG} to run anyway (the mismatching "
                      "fields are recorded in the document)"))
        if problems and not args.allow_pin_mismatch:
            raise Refusal(refusal)
        if problems:
            warn_pin_mismatch(problems, against=what)

    expected = _output_document(
        arm=arm,
        label=args.label,
        cell=cell,
        panel=panel,
        selected_size=selected_size,
        budget=budget,
        marks=marks,
        readings=readings,
        job=job,
        grant_source=grant_source,
        anneal=anneal,
        max_iterations=int(args.classical_max_iterations),
        warmup_rollouts=int(args.warmup_rollouts),
        dispatch_seed=int(args.dispatch_seed),
        fanout_width=fanout_width,
        execution_pin=execution_pin,
        device=device,
        classical_marks=classical_marks,
        classical_repair_pool=cast(
            ClassicalRepairPool | None, args.classical_repair_pool),
        role_temps=role_temps,
        classical_slots=None if classical_slots is None else list(classical_slots),
        fresh_instance=bool(args.fresh_instance),
        time_trace=bool(args.time_trace),
        limit_source=limit_source,
        capacity_tolerance_q=capacity_record,
        compared_pin=(pin_comparison(recorded_pin, execution_pin)
                        if args.allow_pin_mismatch and recorded_pin is not None else None),
    )
    out_path = Path(args.out).expanduser()
    try:
        output = open_output(out_path, expected, resume=args.resume,
                             allow_pin_mismatch=args.allow_pin_mismatch)
    except (ValueError, FileExistsError) as exc:
        raise Refusal(str(exc)) from exc
    if output.get("execution_complete") is True:
        print(f"already execution-complete: {out_path}")
        return
    append_execution_history(output, allow_pin_mismatch=args.allow_pin_mismatch,
                             execution_pin=execution_pin)
    done = {row["row_id"] for row in output["rows"]}

    # A row's identity: every setting its numbers depend on (keys the resume).
    identity: dict[str, Any] = {
        "arm": arm,
        "label": args.label,
        "cell": cell,
        "budget": budget,
        "panel_content_sha256": panel.content_sha256,
        "checkpoint_sha256": (
            job.checkpoint_ref["sha256"] if job is not None
            else cast(dict[str, Any], grant_source)["job"]["checkpoint"]["sha256"]),
        "classical_anneal": anneal,
        "grant_table_sha256": (
            None if grant_source is None
            else grant_source["source"]["sha256"]),
    }
    if args.classical_repair_pool is not None:
        identity["classical_repair_pool"] = args.classical_repair_pool
        if classical_marks:
            identity["classical_absolute_marks"] = list(classical_marks)
    if role_temps is not None:
        identity["role_temps"] = list(role_temps)
    if classical_slots is not None:
        identity["classical_slots"] = list(classical_slots)
    if args.fresh_instance:
        identity["fresh_instance"] = True
    if args.time_trace:
        identity["time_trace"] = True
    if limit_source is not None:
        identity["limit_source"] = dict(limit_source)
    if capacity_record is not None:
        identity["capacity_tolerance_q"] = True

    state_payload = {
        "arm": arm,
        "panel_path": str(args.panel_path),
        "selected_size": selected_size,
        "run_dir": str(run_dir_token),
        "epoch": epoch,
        "label": args.label,
        "cell": cell,
        "budget": budget,
        "marks": tuple(marks),
        "identity": identity,
        "execution_pin": execution_pin,
        "grants": {str(k): v for k, v in grants.items()},
        "anneal": anneal or "iteration-budget",
        "max_iterations": int(args.classical_max_iterations),
        "warmup_rollouts": int(args.warmup_rollouts),
        "classical_marks": classical_marks,
        "classical_repair_pool": args.classical_repair_pool,
        "role_temps": role_temps,
        "classical_slots": (
            None if classical_slots is None else list(classical_slots)),
        "fresh_instance": bool(args.fresh_instance),
        "time_trace": bool(args.time_trace),
        "limit_source": limit_source,
    }
    if capacity_record is not None:
        state_payload["capacity_tolerance_q"] = list(capacity_record["capacities"])

    all_units = [
        (instance_id, reading)
        for instance_id in range(selected_size)
        for reading in readings
    ]
    dispatched = dispatch_order(all_units, dispatch_seed=int(args.dispatch_seed))
    units = [
        (index, instance_id, reading)
        for index, (instance_id, reading) in enumerate(dispatched)
        if _row_id(identity, instance_id, reading) not in done
    ]

    print(
        f"equal-time [{arm}]: label {args.label}, cell {cell}, panel "
        f"{panel.panel_id} {panel.content_sha256[:12]}, {selected_size} "
        f"instances x {len(readings)} readings, budget {budget}, device "
        f"{device}, fan-out width {fanout_width}, warmup "
        f"{args.warmup_rollouts}, dispatch seed {args.dispatch_seed}"
        + (f", anneal {anneal}" if anneal else "")
        + (f", classical repair pool {args.classical_repair_pool}"
           if args.classical_repair_pool is not None else "")
        + (f", role temps {role_temps}" if role_temps is not None else "")
        + (f", classical slots {list(classical_slots)}"
           if classical_slots is not None else "")
        + (", fresh instance" if args.fresh_instance else "")
        + (", time trace" if args.time_trace else "")
        + (f", limit record {args.limit_record} key {args.limit_key} "
           f"T={limit_source['T_seconds']}s" if limit_source is not None else "")
        + (f", capacity tolerance q (Q_j sources "
           f"{capacity_record['capacity_sources']})"
           if capacity_record is not None else "")
        + f"; {len(units)} pending units; output {out_path}",
        flush=True)

    _run_pass(
        state_payload=state_payload,
        units=units,
        rollout_devices=rollout_devices,
        output=output,
        out_path=out_path,
        done=done,
    )

    _canonicalize_rows(output, readings=readings)
    if len(output["rows"]) != len(all_units):
        output["complete"] = False
        output["execution_complete"] = False
        atomic_write_json(out_path, output)
        raise RuntimeError(
            f"equal-time pass cannot complete: {len(output['rows'])}/"
            f"{len(all_units)} rows present")
    output["diagnostics"] = _diagnostics(output)
    output["execution_complete"] = True
    output["complete"] = True
    if arm == "learned":
        grant_path = Path(
            args.grant_out if args.grant_out is not None
            else str(out_path.with_name(out_path.stem + "_grants.json"))
        ).expanduser()
        table = _grant_table_document(
            output, readings=readings, cell=cell, execution_pin=execution_pin)
        atomic_write_json(grant_path, table)
        output["grant_table"] = {
            "path": str(grant_path),
            "sha256": source_fingerprint(grant_path)["sha256"],
            "rows": len(table["rows"]),
            "cell": cell,
        }
        print(
            f"grant table written: {len(table['rows'])} instances, mean grant "
            f"{table['summary']['grant_seconds_mean']:.3f}s -> {grant_path}",
            flush=True)
    atomic_write_json(out_path, output)
    diagnostics = output["diagnostics"]
    print(
        f"execution complete [{arm}]: {len(output['rows'])} rows; median "
        f"iterations {diagnostics['iterations_counted']['median']}; mean "
        f"elapsed {diagnostics['elapsed_seconds']['mean']:.3f}s; "
        f"single_node={diagnostics['single_node']}; {out_path}")
