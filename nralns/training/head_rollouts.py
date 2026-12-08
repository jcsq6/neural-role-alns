"""Classical rollouts of the per-role head training (Section 3.7): the state bank and the
CPU evaluation machinery.

:func:`harvest_classical_trajectory` builds the state bank: one classical ALNS trajectory per
call (worst / random / Shaw removal by the role-matched operator map, a classical insertion
pool, SA acceptance), captured at configurable iteration depths so training sees deep,
hard-to-repair solutions and not only fresh nearest-neighbour constructions. Each captured
:class:`TrajectoryState` carries the plateau flag and the full search statistics of its state.
The trajectories never encode: they run on a bookkeeping-only ALNS instance that borrows the
real ``_accept`` / ``_search_tokens`` methods, so a captured state carries the same search
statistics and search-token features a live search would present at that depth.

Three host-bound workloads, all fanned out over one persistent process pool whose
workers pin ``torch.set_num_threads(1)`` (default intra-op threading on these tiny
per-instance tensors is about 300x slower on the same repairs):

* **State-bank harvest**: :func:`harvest_task` runs one classical trajectory
  (worst / random / Shaw removal x cheapest / regret-2 insertion,
  :func:`harvest_classical_trajectory`) from its own seed, so a bank
  is identical however it is sharded.
* **Repair-pool evaluator**: :func:`pool_repair_costs` repairs one candidate destroy
  with cheapest insertion and with regret-2 (both deterministic) and returns both
  costs; the one-step reward averages them. Unlike
  :class:`~nralns.search.variants.ClassicalRepairALNS`, which draws one operator per iteration,
  this is the exact expectation over the pool; per operator it is the identical
  repair.
* **H-step windows** (Eqs. (14)-(15)): :func:`run_recovery` continues a banked
  search state for a fixed number of classical moves under the SA rule of
  Eqs. (12)-(13), optionally after a kick that the same rule accepts or rejects at
  the state's own iteration fraction. Move ``t`` draws its arm / destroy / repair /
  acceptance randomness from a :class:`~nralns.rng.ComponentRNG` stream keyed by
  ``(key, t, component)``, so the no-kick control and every kicked branch of a state
  share common random numbers move for move.

The continuation runs on a bookkeeping-only :class:`~nralns.search.alns.ALNSInstance`
(the real acceptance and search-token bookkeeping, no encode): each move draws a
head uniformly over the three roles on the ``arm`` stream, applies that role's
classical destroy and one pool repair drawn on the ``repair`` stream.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from typing import Any, cast

import torch
from torch import Tensor

from ..graph import ArchConfig, DecodeMode
from ..instance import CVRPInstance
from ..model import SharedRepr
from ..rng import ComponentRNG, gen_device, randint
from ..search.alns import ALNSInstance, StepResult, _SearchState, make_sa_accept
from ..search.operators import (
    CLASSICAL_DESTROY_OPS,
    ROLE_OPS,
    cheapest_insertion,
    regret2_insertion,
)
from ..search.selection import head_subset_selector
from ..search.state import Snapshot
from ..search.variants import ClassicalRepairALNS, _cpu_copy

__all__ = ["TrajectoryState", "harvest_classical_trajectory", "capture_trajectory_states",
           "REPAIR_POOL", "ALL_HEADS", "InstPayload", "StartState",
           "classical_task", "classical_orders_task", "RecoverySpec", "RecoveryTrace",
           "WorkerPool", "arch_config_from_dict", "pool_repair_costs", "pool_repairs",
           "pool_repair_task", "harvest_task", "recovery_task", "run_recovery"]

def _bookkeeping_runner(cfg: ArchConfig, insts: list[CVRPInstance],
                        *, sa_tau0: float, sa_tau_end: float,
                        total_iters: int) -> ALNSInstance:
    """An :class:`ALNSInstance` with the search bookkeeping but no policy.

    Mirrors ``ALNSInstance.__init__`` minus the policy and the static encode
    (``__new__`` skips the constructor). Only the bookkeeping state and the
    ``_accept`` / ``_search_tokens`` / ``seed_from`` methods may be used; ``step``
    would dereference the absent policy.
    """
    runner = ALNSInstance.__new__(ALNSInstance)
    runner.cfg = cfg
    runner.snaps = [Snapshot.initial(cfg, i) for i in insts]
    runner.device = runner.snaps[0].device
    runner.costs = [s.inst.solution_cost(s.routes) for s in runner.snaps]
    runner.best_costs = list(runner.costs)
    runner.best_routes = [[list(r) for r in s.routes] for s in runner.snaps]
    runner.accept = make_sa_accept(sa_tau0, sa_tau_end)
    runner.iter = 0
    runner.total_iters = total_iters
    runner.search_state = [_SearchState() for _ in runner.snaps]
    runner.frac_offset = [0.0 for _ in runner.snaps]
    return runner


def _classical_step(runner: ALNSInstance, cpu_insts: list[CVRPInstance],
                    generator: torch.Generator | None,
                    repair_ops: Sequence[Callable]) -> None:
    """One classical destroy x classical insertion iteration over the batch.

    The arm is drawn as head, decode mode and bucket (three draws per call): the
    head picks the role-matched classical operator, the bucket its removal size, and
    the decode mode, unused by classical repair, still enters the search token's
    previous-arm one-hot as it does in the search loop. One repair operator is drawn
    uniformly from ``repair_ops`` per rollout right after its destroy, as
    :class:`~nralns.search.variants.ClassicalRepairALNS` does.
    """
    cfg = runner.cfg
    B = len(runner.snaps)
    dev = gen_device(generator) if generator is not None else runner.device
    head = torch.randint(len(ROLE_OPS), (B,), generator=generator, device=dev)
    mode = torch.randint(cfg.n_decode_modes, (B,), generator=generator, device=dev)
    bucket = torch.randint(len(cfg.destruction_buckets), (B,), generator=generator,
                           device=dev)
    selected = cast(Tensor, cfg.pack_arm(head, mode, bucket))

    removed_b: list[list[int]] = []
    new_routes: list[list[list[int]] | None] = []
    new_costs: list[float | None] = []
    for b, snap in enumerate(runner.snaps):
        q = cfg.num_to_remove(snap.inst.n_nodes, int(bucket[b]))
        op = ROLE_OPS[int(head[b])]
        order = op(cpu_insts[b], snap.routes, q, generator=generator)
        removed_b.append(order)
        if not order:
            new_routes.append(None)
            new_costs.append(None)
            continue
        removed = set(order)
        partial = [kept for r in snap.routes
                   if (kept := [c for c in r if c not in removed])]
        op_r = repair_ops[randint(len(repair_ops), generator)]
        proposal = op_r(cpu_insts[b], partial, order)
        new_routes.append(proposal)
        new_costs.append(float(cpu_insts[b].solution_cost(proposal)))
    runner._accept(selected, removed_b, new_routes, new_costs, generator=generator)
    runner.iter += 1


# ---------------------------------------------------------------------------
# State bank of the per-role head training (``nralns.training.heads``)
# ---------------------------------------------------------------------------
@dataclass
class TrajectoryState:
    """One captured state of a classical trajectory, for the per-role head training.

    The instance, its solution at ``depth`` classical iterations and the search-token
    features ``search_x`` entering the next iteration, plus the trajectory
    bookkeeping: the search statistics (so an H-step window from this state presents the search token a live
    search would), the incumbent and best-so-far costs and best-so-far routes, the
    initial construction cost ``init_cost`` (the reward scale C_init of
    Eq. (14)), the stagnation counter (iterations since the last best-so-far
    improvement) and the ``plateau`` flag (``stagnation >= plateau_window``).
    ``frac`` is the SA iteration fraction at capture (``depth / horizon``); ``traj``
    the trajectory index within its bank.
    """

    inst: CVRPInstance
    routes: list[list[int]]
    search_x: Tensor
    depth: int
    search_state: _SearchState
    cost: float
    best_cost: float
    best_routes: list[list[int]]
    init_cost: float
    stagnation: int
    plateau: bool
    frac: float
    traj: int


def capture_trajectory_states(runner: ALNSInstance, *, depth: int, init_costs: list[float],
                              plateau_window: int, horizon: int,
                              traj_ids: list[int]) -> list[TrajectoryState]:
    """Snapshot every rollout of ``runner`` at its current iteration ``depth``."""
    search_x = runner._search_tokens()
    out: list[TrajectoryState] = []
    for b, snap in enumerate(runner.snaps):
        st = runner.search_state[b]
        out.append(TrajectoryState(
            inst=snap.inst,
            routes=[list(route) for route in snap.routes],
            search_x=search_x[b].detach().cpu().clone(),
            depth=depth,
            search_state=copy.deepcopy(st),
            cost=float(runner.costs[b]),
            best_cost=float(runner.best_costs[b]),
            best_routes=[list(route) for route in runner.best_routes[b]],
            init_cost=float(init_costs[b]),
            stagnation=int(st.stagnation),
            plateau=bool(st.stagnation >= plateau_window),
            frac=min(1.0, depth / max(1, horizon)),
            traj=traj_ids[b],
        ))
    return out


def harvest_classical_trajectory(
        cfg: ArchConfig, inst: CVRPInstance, depths: list[int], *,
        sa_tau0: float, sa_tau_end: float, horizon: int, plateau_window: int,
        repair_ops: Sequence[Callable], generator: torch.Generator,
        traj: int) -> list[TrajectoryState]:
    """One classical trajectory captured at every requested depth.

    Worst / random / Shaw destroy (uniform arm over head x mode x bucket) x
    ``repair_ops`` (one operator drawn uniformly per iteration) under SA acceptance
    annealed over ``horizon`` iterations, so a state at depth d carries iteration
    fraction ``d / horizon``. One trajectory per call with its own ``generator``, so
    a bank is identical however it is sharded across worker processes.
    """
    depths = sorted(set(depths))
    if not depths or any(d < 0 for d in depths):
        raise ValueError(f"depths must be non-negative (got {depths})")
    if not repair_ops:
        raise ValueError("repair_ops must name at least one repair operator")
    runner = _bookkeeping_runner(cfg, [inst], sa_tau0=sa_tau0, sa_tau_end=sa_tau_end,
                                 total_iters=max(1, horizon))
    cpu_insts = [_cpu_copy(inst)]
    init_costs = list(runner.costs)
    states: list[TrajectoryState] = []
    for depth in depths:
        while runner.iter < depth:
            _classical_step(runner, cpu_insts, generator, repair_ops=repair_ops)
        states.extend(capture_trajectory_states(
            runner, depth=depth, init_costs=init_costs, plateau_window=plateau_window,
            horizon=horizon, traj_ids=[traj]))
    return states


# The classical repair pool, in ClassicalRepairALNS._REPAIR_OPS order (index 0
# cheapest, index 1 regret-2).
REPAIR_POOL: tuple[Callable, ...] = tuple(ClassicalRepairALNS._REPAIR_OPS)
assert (cheapest_insertion, regret2_insertion) == REPAIR_POOL
# Continuation moves draw their role over all three destroy heads.
ALL_HEADS: tuple[int, ...] = (0, 1, 2)


def arch_config_from_dict(data: dict[str, Any]) -> ArchConfig:
    """Rebuild an :class:`ArchConfig` from a checkpoint's ``asdict`` payload.

    Unknown keys (of the config and of each decode mode) are dropped; tuple-typed
    fields come back as tuples and ``decode_modes`` entries as :class:`DecodeMode`.
    """
    known = {f.name for f in fields(ArchConfig)}
    mode_keys = {f.name for f in fields(DecodeMode)}
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key not in known:
            continue
        if key == "decode_modes":
            value = tuple(DecodeMode(**{k: v for k, v in m.items() if k in mode_keys})
                          if isinstance(m, dict) else m for m in value)
        elif isinstance(value, list):
            value = tuple(value)
        kwargs[key] = value
    return ArchConfig(**kwargs)


@dataclass(frozen=True)
class InstPayload:
    """CPU tensors of one instance, the transport form for pool tasks."""

    depot: Tensor
    coords: Tensor
    demand: Tensor
    distance: Tensor

    @classmethod
    def of(cls, inst: CVRPInstance) -> InstPayload:
        return cls(inst.depot.detach().cpu(), inst.coords.detach().cpu(),
                   inst.demand.detach().cpu(), inst.distance.detach().cpu())

    def build(self) -> CVRPInstance:
        return CVRPInstance(depot=self.depot, coords=self.coords,
                            demand=self.demand, distance=self.distance)


@dataclass(frozen=True)
class StartState:
    """The search bookkeeping a continuation resumes from."""

    routes: list[list[int]]
    search_state: _SearchState
    best_cost: float
    best_routes: list[list[int]]
    frac: float

    @classmethod
    def of(cls, state: TrajectoryState) -> StartState:
        return cls(routes=state.routes, search_state=state.search_state,
                   best_cost=state.best_cost, best_routes=state.best_routes,
                   frac=state.frac)


# ---------------------------------------------------------------------------
# Repair-pool evaluator
# ---------------------------------------------------------------------------
def _partial(routes: list[list[int]], order: list[int]) -> list[list[int]]:
    """``routes`` minus the removal set -- the same construction as
    :meth:`ClassicalRepairALNS._repair` (empty routes dropped)."""
    removed = set(order)
    return [kept for r in routes if (kept := [c for c in r if c not in removed])]


def pool_repairs(inst: CVRPInstance, routes: list[list[int]], order: list[int],
                 ) -> list[tuple[list[list[int]], float]]:
    """Repair ``routes \\ order`` with every pool operator: ``[(routes, cost)]`` per op."""
    partial = _partial(routes, order)
    out: list[tuple[list[list[int]], float]] = []
    for op in REPAIR_POOL:
        proposal = op(inst, partial, order)
        out.append((proposal, float(inst.solution_cost(proposal))))
    return out


def pool_repair_costs(inst: CVRPInstance, routes: list[list[int]],
                      order: list[int]) -> tuple[float, ...]:
    """Per-op repaired costs ``(cheapest, regret-2)`` of one candidate destroy."""
    return tuple(cost for _routes, cost in pool_repairs(inst, routes, order))


def pool_repair_task(args: tuple[InstPayload, list[list[int]], list[list[int]]]
                     ) -> list[tuple[float, ...]]:
    """Pool task: every order of one state -> its per-op pool repair costs."""
    payload, routes, orders = args
    inst = payload.build()
    return [pool_repair_costs(inst, routes, order) for order in orders]


def classical_task(args: tuple[InstPayload, list[list[int]], str, int, int, int]
                   ) -> list[tuple[float, ...]]:
    """Pool task: ``draws`` classical ``op`` removals of size ``q`` from one
    fixed-seed generator, each -> its per-op pool repair costs."""
    payload, routes, op, q, seed, draws = args
    inst = payload.build()
    gen = torch.Generator().manual_seed(int(seed))
    fn = CLASSICAL_DESTROY_OPS[op]
    return [pool_repair_costs(inst, routes, fn(inst, routes, q, generator=gen))
            for _ in range(draws)]


def classical_orders_task(args: tuple[InstPayload, list[list[int]], str, int, int, int]
                          ) -> list[list[int]]:
    """Pool task: the removal orders :func:`classical_task` repairs, unrepaired (same
    arguments, same fixed-seed draws: the pool repair consumes no randomness)."""
    payload, routes, op, q, seed, draws = args
    inst = payload.build()
    gen = torch.Generator().manual_seed(int(seed))
    fn = CLASSICAL_DESTROY_OPS[op]
    return [fn(inst, routes, q, generator=gen) for _ in range(draws)]


# ---------------------------------------------------------------------------
# Trajectory harvest
# ---------------------------------------------------------------------------
def harvest_task(args: tuple) -> list[TrajectoryState]:
    """Pool task: one classical trajectory on a fresh random instance, from its own seed."""
    (cfg, n_customers, seed, depths, sa_tau0, sa_tau_end, horizon,
     plateau_window, traj) = args
    gen = torch.Generator().manual_seed(int(seed))
    inst = CVRPInstance.random(int(n_customers), torch.device("cpu"), generator=gen)
    return harvest_classical_trajectory(
        cfg, inst, list(depths), sa_tau0=sa_tau0, sa_tau_end=sa_tau_end,
        horizon=horizon, plateau_window=plateau_window,
        repair_ops=REPAIR_POOL, generator=gen, traj=int(traj))


# ---------------------------------------------------------------------------
# H-step windows
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RecoverySpec:
    """One H-step branch from a banked state.

    ``kick_order is None`` is the no-kick control: ``moves`` continuation moves from
    iteration slot 0. Otherwise slot 0 is the kick -- ``kick_order`` removed,
    repaired by ``REPAIR_POOL[kick_repair]`` and accepted or rejected by the SA
    rule at the state's own iteration fraction ``start.frac`` -- followed by
    ``moves`` continuation moves in slots 1..moves. The kick's arm (``kick_head``,
    ``kick_bucket``) enters the search token's previous-arm channel. Every slot's
    randomness comes from ``ComponentRNG(*crn)`` keyed by the slot.
    """

    payload: InstPayload
    start: StartState
    kick_order: list[int] | None
    kick_repair: int
    kick_bucket: int
    moves: int
    crn: tuple[str, int, int]
    sa_tau0: float
    sa_tau_end: float
    horizon: int
    kick_head: int


@dataclass(frozen=True)
class RecoveryTrace:
    """Per-slot bookkeeping of one branch.

    ``best[t]`` / ``work[t]`` are the best-so-far and working cost after executed
    iteration slot ``t`` (a kicked branch: slot 0 is the kick, slots 1..moves the
    continuation; the control: slots 0..moves-1), so the first ``h`` entries of a
    longer branch ARE the ``h``-slot branch on the same key (slot-keyed CRN streams
    and a fixed SA horizon make a prefix independent of the branch length).
    ``kick_accepted`` is the kick's acceptance decision (None for the control);
    ``start_best`` is the state's best-so-far B(s) before the branch.
    """

    kick_accepted: bool | None
    best: tuple[float, ...]
    work: tuple[float, ...]
    start_best: float

    @property
    def best_after(self) -> float:
        """Best-so-far at the end of the branch (never above ``start_best``)."""
        return self.best[-1] if self.best else self.start_best

    def best_at(self, slots: int) -> float:
        """Best-so-far after the first ``slots`` executed slots (``slots`` >= 1)."""
        if not 1 <= slots <= len(self.best):
            raise ValueError(f"trace has {len(self.best)} slots, asked for {slots}")
        return self.best[slots - 1]

    def work_min(self, slots: int) -> float:
        """Minimum working cost over the first ``slots`` executed slots."""
        if not 1 <= slots <= len(self.work):
            raise ValueError(f"trace has {len(self.work)} slots, asked for {slots}")
        return min(self.work[:slots])


def _classical_move(runner: ALNSInstance, cfg: ArchConfig, selected: Tensor,
                    streams) -> StepResult:
    """One continuation move: the classical destroy of the drawn head's role
    (worst / random / Shaw) x one pool repair drawn on the repair stream, SA
    acceptance on the acceptance stream (:class:`~nralns.search.variants.ClassicalALNS` without its
    unused per-iteration encode)."""
    head, _mode, bucket = cfg.arm(selected)
    snap = runner.snaps[0]
    q = cfg.num_to_remove(snap.inst.n_nodes, int(bucket[0]))
    order = ROLE_OPS[int(head[0])](snap.inst, snap.routes, q, generator=streams.destroy)
    new_routes: list[list[list[int]] | None] = [None]
    new_costs: list[float | None] = [None]
    if order:
        op = REPAIR_POOL[randint(len(REPAIR_POOL), streams.repair)]
        proposal = op(snap.inst, _partial(snap.routes, order), order)
        new_routes[0] = proposal
        new_costs[0] = float(snap.inst.solution_cost(proposal))
    res = runner._accept(selected, [order], new_routes, new_costs,
                         generator=streams.acceptance)
    runner.iter += 1
    return res


def run_recovery(spec: RecoverySpec, cfg: ArchConfig) -> tuple[float, RecoveryTrace]:
    """Run one branch; returns ``(kicked_cost, trace)``, ``kicked_cost`` the kick's
    repaired (proposal) cost (``nan`` for the control)."""
    inst = spec.payload.build()
    crn = ComponentRNG(*spec.crn)
    cpu = torch.device("cpu")
    runner = _bookkeeping_runner(cfg, [inst], sa_tau0=spec.sa_tau0,
                                 sa_tau_end=spec.sa_tau_end,
                                 total_iters=max(1, spec.horizon))
    start = spec.start
    runner.seed_from(0, start.routes, copy.deepcopy(start.search_state),
                     start.best_routes, start.best_cost, start.frac)
    runner.iter = 0
    kicked_cost = math.nan
    kick_accepted: bool | None = None
    best_trace: list[float] = []
    work_trace: list[float] = []
    if spec.kick_order is not None:
        streams0 = crn.for_iteration(0)
        # The kick's arm carries a uniformly drawn decode mode (unused by classical
        # repair), as the search loop's arms do.
        mode = int(torch.randint(cfg.n_decode_modes, (1,), generator=streams0.arm))
        arm = torch.tensor([int(cfg.pack_arm(spec.kick_head, mode, spec.kick_bucket))])
        proposal, kicked_cost = pool_repairs(inst, start.routes, spec.kick_order)[spec.kick_repair]
        # runner.iter = 0, so _accept reads the SA temperature at start.frac.
        res = runner._accept(arm, [list(spec.kick_order)], [proposal], [kicked_cost],
                             generator=streams0.acceptance)
        runner.iter = 1
        kick_accepted = bool(res.accepted[0])
        best_trace.append(float(runner.best_costs[0]))
        work_trace.append(float(runner.costs[0]))
    for _ in range(spec.moves):
        streams = crn.for_iteration(runner.iter)
        selector = head_subset_selector(cfg, cpu, 1, ALL_HEADS, streams.arm)
        selected = selector(cast(SharedRepr, None))
        _classical_move(runner, cfg, selected, streams)
        best_trace.append(float(runner.best_costs[0]))
        work_trace.append(float(runner.costs[0]))
    trace = RecoveryTrace(kick_accepted=kick_accepted,
                          best=tuple(best_trace), work=tuple(work_trace),
                          start_best=float(start.best_cost))
    return kicked_cost, trace


# ---------------------------------------------------------------------------
# Process pool
# ---------------------------------------------------------------------------
def _worker_init() -> None:
    torch.set_num_threads(1)


def recovery_task(args: tuple[RecoverySpec, ArchConfig]) -> tuple[float, RecoveryTrace]:
    """Pool task: one H-step branch."""
    spec, cfg = args
    return run_recovery(spec, cfg)


class WorkerPool:
    """A persistent spawn pool (``workers > 0``) or the in-process fallback (0).

    The in-process path pins one intra-op thread for the duration of each map
    (restoring the learner's setting afterwards), so both paths compute the same
    single-threaded repairs.
    """

    def __init__(self, workers: int):
        self.workers = max(0, int(workers))
        self._ex: ProcessPoolExecutor | None = None
        if self.workers > 0:
            self._ex = ProcessPoolExecutor(
                max_workers=self.workers, initializer=_worker_init,
                mp_context=torch.multiprocessing.get_context("spawn"))

    def map(self, fn: Callable[[Any], Any], tasks: Sequence[Any]) -> list[Any]:
        if not tasks:
            return []
        if self._ex is None:
            prev = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                return [fn(t) for t in tasks]
            finally:
                torch.set_num_threads(prev)
        chunk = max(1, len(tasks) // (4 * self.workers))
        return list(self._ex.map(fn, tasks, chunksize=chunk))

    def pool_repair_costs(self, items: Sequence[tuple[InstPayload, list[list[int]], list[list[int]]]]
                          ) -> list[list[tuple[float, ...]]]:
        """Per-op pool repair costs of every ``(state, orders)`` item, orders split for balance."""
        n_orders = sum(len(orders) for _p, _r, orders in items)
        per = max(1, math.ceil(n_orders / max(1, 4 * max(1, self.workers))))
        tasks: list[tuple[InstPayload, list[list[int]], list[list[int]]]] = []
        owners: list[int] = []
        for i, (payload, routes, orders) in enumerate(items):
            for s in range(0, len(orders), per):
                tasks.append((payload, routes, orders[s:s + per]))
                owners.append(i)
        out: list[list[tuple[float, ...]]] = [[] for _ in items]
        for owner, res in zip(owners, self.map(pool_repair_task, tasks)):
            out[owner].extend(res)
        return out

    def close(self) -> None:
        if self._ex is not None:
            self._ex.shutdown(wait=True, cancel_futures=True)
            self._ex = None
