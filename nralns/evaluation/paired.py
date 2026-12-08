"""Equal-iteration paired evaluation of a trained solver on a panel (Section 4.4).

Every evaluation cell (one ALNS variant, :mod:`nralns.search.variants`) runs on
the same panel instances and the same deterministic initial solutions, once per
rollout stream: stream ``s`` seeds its generator with ``9000 + 137 * s`` in every
cell, which makes the cells paired as in Section 4.2 (Reporting Metric) of the paper.
One rollout runs the whole panel in lockstep for ``max(budgets)`` iterations under
the run's simulated-annealing schedule (the iteration fraction is measured against
the run's ``deploy_horizon``), and the best-so-far cost of every instance is read
at each budget.

Cells (``--cells``, row suffix ``+<cell>``):

* ``classical_slot_related``: the solver -- learned intensifier and diversifier,
  Shaw removal in the third slot, the cheapest/regret-2 repair draw;
* ``classical_slot_int_rel`` / ``classical_slot_div_rel``: the role-test swaps
  (intensifier -> worst removal, diversifier -> random removal);
* ``classical_both``: the classical portfolio (worst / random / Shaw removal, the
  same repair draw);
* ``classical_regret2``: the strongest classical solver (regret-2 repair only);
* ``classical_destroy`` / ``classical_slot_related_lr``: classical destroy, or the
  solver's destroy side, with the learned repair decode (Section 5.9.2, Learned
  versus classical repair).

``--heads`` restricts the uniform head draw to a two-head subset (the role-test
removals and the Shaw-slot removal, row suffix ``+head_<subset>``); ``--role-temps``
overrides the Plackett-Luce sampling temperatures of the learned heads (row suffix
``+rt<T_INT>_<T_DIV>_<T_REL>``); ``--selectors`` crosses every cell with uniform
selection (no suffix) and the adaptive roulette wheel of Section 5.7 (Selector
Robustness; ``+sel_roulette`` / ``+sel_floored``). Every rollout
records a selection log with best-so-far traces every 100 iterations.

``--capacity-tolerance-q`` relaxes the load check of repair by ``0.5 / Q_j`` per
instance (:func:`~nralns.search.operators.capacity_tolerance_slack`): demands are stored
as float32 ratios ``q_i / Q_j``, and a route loaded exactly to ``Q_j`` can sum to
slightly more than 1 and be rejected (in the float32 check of classical repair on some
instances with unit demands and a small ``Q_j``; in the double-precision check of the
learned repair decode on many more). With the slack every exactly-full route is accepted
and every over-full one still rejected. ``Q_j`` is the instance's ``cvrplib`` block
capacity on an imported panel, else ``default_capacity(n_j)``, which must equal the
panel's recorded capacity and reproduce integer demands. The tolerance applies to the
classical insertions of the classical-repair cells and to the learned repair decode of
the learned-repair cells, tags every row ``+capq`` and is recorded in the document and
the job-cache invocation as ``capacity_tolerance_q``; when the run has learned-repair
cells, the record's ``rule`` describes the classical check only and ``learned_repair_rule``
the learned one. The paper's XML100 results use it on every classical-repair cell; every
other result, including the learned-repair comparison, runs without it.
``--capacity-tolerance-q-initial`` applies the same slack to the initial
nearest-neighbour construction of every row (recorded as ``capacity_tolerance_q_initial``;
no paper result uses it). It is a separate flag because the cells of one document are
paired only if they start from the same initial solutions.

Rollouts run in a pool of worker processes (``--rollout-devices`` / ``--jobs``); each
(row, stream) is one job with its own seeded generator, so the result does not
depend on the number of workers. The result document holds per-row summaries and
``per_instance[row][budget]`` = per-stream lists of per-instance best costs.

Usage (the solver of training run 41 and its swap role tests on the T^100 panel;
``checkpoints/s41`` is an assembled solver directory holding ``config.json`` and
``checkpoints/``)::

    nralns evaluate checkpoints/s41 --epochs 0 \\
        --cells classical_slot_related classical_slot_int_rel classical_slot_div_rel \\
        --role-temps 0.4 14.4 1.0 --budgets 150 500 2000 \\
        --panel-path panels/H_203_100.json --panel-size 320 --seeds 6 \\
        --rollout-devices cuda:0 cuda:0 cuda:0 cuda:0 --device cuda:0 --out eval_T100_s41.json

An interrupted panel (a crash, a transient CUDA fault, a killed job) is resumed by
rerunning the same command: every finished (row, stream) job is stored in the job
cache (``<out>.jobs`` by default) as it completes, the rerun reuses each of them and
runs only the missing ones, and the final document is the one an uninterrupted run
writes. There is no automatic retry.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, cast

import torch

from ..cli import Refusal
from ..instance import CVRPInstance, default_capacity
from ..model import DestroyHead
from ..panels.format import Panel, cvrplib_instance_mapping, exact_integer_demands, load_panel
from ..search.alns import ALNSInstance, make_sa_accept
from ..search.operators import capacity_tolerance_slack
from ..search.selection import (
    RP_FLOOR,
    RP_RHO,
    RP_SEGMENT,
    RP_SIGMA,
    SELECTION_RULES,
    LoggedSelector,
    RouletteSelector,
    SelectionLog,
    head_subset_selector,
    uniform_selector,
)
from ..search.variants import (
    ClassicalALNS,
    ClassicalDestroyALNS,
    ClassicalRegret2ALNS,
    ClassicalRepairALNS,
    ClassicalSlotDivRelALNS,
    ClassicalSlotIntRelALNS,
    ClassicalSlotRelatedALNS,
    ClassicalSlotRelatedLearnedRepairALNS,
)
from ..training.config import SavedRunConfig, default_device
from .checkpoint import (
    PolicyHolder,
    _locate_checkpoint,
    config_path,
    load_policy_checkpoint,
    load_run_config,
    resolve_run_dir,
)
from .execution import (
    atomic_write_json,
    json_digest,
    pin_threads,
    sha256_file,
    source_fingerprint,
)

# Cell name -> ALNS loop class. Worker jobs ship the name, not the class.
_EVAL_CELLS: dict[str, type[ALNSInstance]] = {
    "classical_slot_related": ClassicalSlotRelatedALNS,
    "classical_slot_int_rel": ClassicalSlotIntRelALNS,
    "classical_slot_div_rel": ClassicalSlotDivRelALNS,
    "classical_both": ClassicalALNS,
    "classical_regret2": ClassicalRegret2ALNS,
    "classical_destroy": ClassicalDestroyALNS,
    "classical_slot_related_lr": ClassicalSlotRelatedLearnedRepairALNS,
}

# The repair pool each cell draws from, recorded in the result document:
#   MIX      uniform per-iteration draw of {cheapest, regret-2} insertion
#   R2       regret-2 insertion only
#   learned  the learned repair head decodes every insertion
_CELL_REPAIR_POOL: dict[str, str] = {
    "classical_slot_related": "MIX",
    "classical_slot_int_rel": "MIX",
    "classical_slot_div_rel": "MIX",
    "classical_both": "MIX",
    "classical_regret2": "R2",
    "classical_destroy": "learned",
    "classical_slot_related_lr": "learned",
}
_REPAIR_POOL_LEGEND = {
    "MIX": "uniform per-iteration draw of {cheapest, regret-2}",
    "R2": "regret-2 insertion only",
    "learned": "learned repair head decodes every insertion",
}

_HEAD_IDS = {
    "intensifier": 0,
    "diversifier": 1,
    "related": 2,
}
# Two-head subsets drawn uniformly by ``--heads``: ``divrel`` removes the
# intensifier, ``intrel`` the diversifier and ``intdiv`` the Shaw slot.
_HEAD_SUBSETS: dict[str, tuple[str, ...]] = {
    "intdiv": ("intensifier", "diversifier"),
    "divrel": ("diversifier", "related"),
    "intrel": ("intensifier", "related"),
}
_HEAD_CHOICES = ("uniform", *_HEAD_SUBSETS)

# A job is (row, checkpoint label, checkpoint path, cell, head, seed, selection rule).
Job = tuple[str, str, str, str, str, int, str]


class _PolicyJobCache:
    """One JSON file per completed rollout job, so an interrupted run resumes per job.

    The namespace directory is the digest of the whole invocation (run config, panel,
    checkpoint bytes, budgets, streams, rows, worker devices), so a file is only
    reused by an identical invocation.
    """

    def __init__(self, root: Path, invocation: dict[str, Any]) -> None:
        # Round-trip through JSON so tuples compare equal to the manifest read back.
        self.invocation = json.loads(json.dumps(invocation))
        self.directory = root / json_digest({"invocation": self.invocation})
        self.directory.mkdir(parents=True, exist_ok=True)
        manifest = self.directory / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text()).get("invocation") != self.invocation:
                raise ValueError(f"job-cache manifest mismatch at {manifest}")
        else:
            atomic_write_json(manifest, {"invocation": self.invocation})

    @staticmethod
    def _identity(job: Job) -> dict[str, Any]:
        row, token, _ckpt, cell, head, seed, _rule = job
        return {"row": row, "checkpoint": token, "cell": cell, "head": head, "seed": seed}

    def _path(self, job: Job) -> Path:
        return self.directory / f"{json_digest(self._identity(job))}.json"

    def load(self, job: Job, *, want_routes: bool
             ) -> tuple[dict[int, list[float]], str, dict[str, Any],
                        dict[int, list[list[list[int]]]] | None] | None:
        """``(costs, device, selection_log, best_routes)`` of a cached job, or ``None``.

        A file without best routes is a miss when ``want_routes`` is set: the job is
        rerun and :meth:`store` adds the routes after checking the costs agree.
        """
        path = self._path(job)
        if not path.exists():
            return None
        payload = json.loads(path.read_text())
        if payload.get("identity") != self._identity(job):
            raise ValueError(f"job-cache identity mismatch at {path}")
        costs = payload.get("costs")
        device = payload.get("rollout_device")
        log = payload.get("selection_log")
        if not isinstance(costs, dict) or not isinstance(device, str) or not isinstance(log, dict):
            raise ValueError(f"incomplete job-cache entry: {path}")
        routes = payload.get("best_routes")
        if want_routes and not isinstance(routes, dict):
            return None
        return ({int(b): list(v) for b, v in costs.items()}, device, log,
                {int(b): r for b, r in routes.items()} if want_routes else None)

    def store(self, job: Job, costs: dict[int, list[float]], device: str,
              selection_log: dict[str, Any],
              best_routes: dict[int, list[list[list[int]]]] | None) -> None:
        """Write ``job``'s file.

        Best routes for a job whose file already exists (cached without routes, then
        rerun to obtain them) are added to that file only if the rerun reproduced the
        cached costs exactly; otherwise this raises and leaves the file untouched.
        """
        path = self._path(job)
        if best_routes is not None and path.exists():
            stored = json.loads(path.read_text())
            new_costs = {str(b): list(v) for b, v in costs.items()}
            if stored.get("identity") != self._identity(job) or stored.get("costs") != new_costs:
                raise RuntimeError(
                    f"--dump-best-routes: the rerun of cached job {self._identity(job)} "
                    f"({path}) did not reproduce its cached costs; refusing to replace them")
            stored["best_routes"] = {str(b): r for b, r in best_routes.items()}
            atomic_write_json(path, stored)
            return
        payload: dict[str, Any] = {
            "identity": self._identity(job),
            "costs": {str(b): v for b, v in costs.items()},
            "rollout_device": device,
            "selection_log": selection_log,
        }
        if best_routes is not None:
            payload["best_routes"] = {str(b): r for b, r in best_routes.items()}
        atomic_write_json(path, payload)


def _role_temps_suffix(role_temps: Sequence[float] | None) -> str:
    """Row suffix of a ``--role-temps`` override: ``+rt<T0>_<T1>_<T2>`` (``""`` unset)."""
    if role_temps is None:
        return ""
    return "+rt" + "_".join(str(float(t)) for t in role_temps)


def _validate_role_temps(role_temps: Sequence[float], n_heads: int) -> tuple[float, ...]:
    """One finite positive temperature per destroy head."""
    temps = tuple(float(t) for t in role_temps)
    if len(temps) != n_heads:
        raise ValueError(f"--role-temps needs {n_heads} temperatures (one per destroy "
                         f"head), got {len(temps)}")
    if not all(math.isfinite(t) and t > 0.0 for t in temps):
        raise ValueError(f"--role-temps must be finite positive temperatures, got {temps}")
    return temps


def _apply_role_temps(trainer: PolicyHolder, role_temps: Sequence[float] | None) -> None:
    """Set the role temperatures every learned-destroy draw of this holder samples at.

    The rollout loops read ``policy.cfg.role_temps[h]`` (the Plackett-Luce
    Gumbel-top-k temperature of head ``h``), and ``policy.cfg`` is the holder's
    ``cfg`` object, so the override is set once per process before any rollout.
    ``None`` keeps the checkpoint architecture's temperatures.
    """
    if role_temps is None:
        return
    temps = _validate_role_temps(role_temps, trainer.cfg.n_destroy_heads)
    trainer.cfg.role_temps = temps
    trainer.policy.cfg.role_temps = temps
    for h, head_module in enumerate(trainer.policy.destroy_heads):
        cast(DestroyHead, head_module).role_temp = temps[h]


# The ``capacity_tolerance_q.rule`` string of the result documents (recorded data, kept
# verbatim; its module names are those of the code that first produced such documents).
# It describes the classical-repair check and ends by saying that learned repair and the
# initial construction run unchanged. A run with learned-repair cells records the
# classical part only (CAPACITY_TOLERANCE_CLASSICAL_RULE) and describes its learned repair
# decode in ``learned_repair_rule``.
CAPACITY_TOLERANCE_CLASSICAL_RULE = (
    "classical-repair float32 load check fl32(fl32(load) + ratio) <= 1 + 0.5/Q_j "
    "(helpers/classical._insertion_costs capacity_slack): every exactly-full integer "
    "route reachable, every over-full one rejected")
CAPACITY_TOLERANCE_RULE = (
    CAPACITY_TOLERANCE_CLASSICAL_RULE
    + "; learned repair (repair.py) and the initial construction (snapshot.py) unchanged")
CAPACITY_TOLERANCE_LEARNED_RULE = (
    "learned-repair decode load check load + ratio <= 1 + 1e-9 + 0.5/Q_j on the double "
    "sum of the float32 ratios (nralns.search.repair._repair_gap_ids_batch capacity_slack): "
    "every exactly-full integer route reachable, every over-full one rejected; applies to "
    "every learned-repair cell of this run")
CAPACITY_TOLERANCE_INITIAL_RULE = (
    "initial nearest-neighbour construction load check load + ratio <= 1 + 1e-9 + 0.5/Q_j "
    "on the double sum of the float32 ratios (nralns.search.state.Snapshot.initial "
    "capacity_slack): a customer joins a route whenever the integer load stays <= Q_j; "
    "applies to every row of this run")
CAPACITY_TOLERANCE_ROW_SUFFIX = "+capq"


def _tolerance_capacities(panel: Panel, size: int, flag: str = "--capacity-tolerance-q",
                          ) -> tuple[list[int], dict[str, int]]:
    """Per-instance integer ``Q_j`` of the first ``size`` panel instances (+ source counts).

    ``Q_j`` is the instance's ``cvrplib`` block capacity when present (checked against
    the float32 ratios by :func:`cvrplib_instance_mapping`), else ``default_capacity(n_j)``,
    which must equal the panel's ``distribution.capacity`` and reproduce integer
    demands. Anything else raises ``ValueError``: a wrong ``Q_j`` would mis-scale the
    tolerance.
    """
    capacities: list[int] = []
    sources = {"cvrplib": 0, "default_capacity": 0}
    for j in range(size):
        inst = panel.instances[j]
        if panel.block(j, "cvrplib") is not None:
            try:
                capacity, _ = cvrplib_instance_mapping(panel, j)
            except ValueError as exc:
                raise ValueError(
                    f"{flag}: panel {panel.panel_id} instance {j}: {exc}") from exc
            sources["cvrplib"] += 1
        else:
            nominal = default_capacity(inst.n_nodes)
            recorded = panel.distribution.get("capacity")
            if not isinstance(recorded, (int, float)) or float(recorded) != nominal:
                raise ValueError(
                    f"{flag}: panel {panel.panel_id} instance {j} has "
                    f"no 'cvrplib' block and the panel's distribution.capacity "
                    f"{recorded!r} != default_capacity({inst.n_nodes}) = {nominal!r}; "
                    "the per-instance Q_j is unknown")
            capacity = int(nominal)
            try:
                exact_integer_demands(inst, capacity)
            except ValueError as exc:
                raise ValueError(
                    f"{flag}: panel {panel.panel_id} instance {j}: "
                    f"{exc}") from exc
            sources["default_capacity"] += 1
        capacities.append(capacity)
    return capacities, sources


def capacity_tolerance_record(panel: Panel, size: int, *,
                              learned_repair: bool = False) -> dict[str, Any]:
    """The ``capacity_tolerance_q`` record of a panel prefix (``ValueError`` when a ``Q_j``
    is unknown); ``learned_repair`` (the run has learned-repair cells) records the classical
    rule without its "learned repair unchanged" clause and adds ``learned_repair_rule``, the
    run's learned repair decode running with the slack."""
    capacities, sources = _tolerance_capacities(panel, size)
    record: dict[str, Any] = {
        "rule": CAPACITY_TOLERANCE_CLASSICAL_RULE if learned_repair else CAPACITY_TOLERANCE_RULE,
        "slack": "0.5 / Q_j",
        "capacities": capacities,
        "capacity_sources": sources,
    }
    if learned_repair:
        record["learned_repair_rule"] = CAPACITY_TOLERANCE_LEARNED_RULE
    return record


def capacity_tolerance_initial_record(panel: Panel, size: int) -> dict[str, Any]:
    """The ``capacity_tolerance_q_initial`` record of a panel prefix (``ValueError`` when a
    ``Q_j`` is unknown)."""
    capacities, sources = _tolerance_capacities(
        panel, size, flag="--capacity-tolerance-q-initial")
    return {
        "rule": CAPACITY_TOLERANCE_INITIAL_RULE,
        "slack": "0.5 / Q_j",
        "capacities": capacities,
        "capacity_sources": sources,
    }


@torch.no_grad()
def _run_policy(trainer: PolicyHolder, insts: list[CVRPInstance], budgets: list[int],
                optimization, deploy_horizon: int, seed: int,
                alns_cls: type[ALNSInstance] = ALNSInstance,
                head: str = "uniform",
                selection: dict[str, Any] | None = None,
                log_out: dict[str, Any] | None = None,
                routes_out: dict[int, list[list[list[int]]]] | None = None,
                capacity_slack: list[float] | None = None,
                initial_capacity_slack: list[float] | None = None,
                ) -> dict[int, list[float]]:
    """One lockstep panel rollout of ``max(budgets)`` iterations; ``{budget: best costs}``.

    The iteration fraction of the annealing schedule is ``it / deploy_horizon``, so
    every budget is a best-so-far read of the same run. ``head`` is ``"uniform"`` or a
    two-head subset of ``_HEAD_SUBSETS``.

    ``selection={"rule": ...}`` (+ optional ``"window_unit_stats"``) selects the arm
    rule (``uniform``: the plain uniform draw, logged; ``roulette`` / ``floored``:
    :class:`RouletteSelector`) and records a :class:`SelectionLog` into
    ``log_out[str(max(budgets))]``. ``routes_out`` receives the best-so-far routes at
    every budget. ``capacity_slack`` (one slack per instance) is the capacity tolerance of
    the cell's repair (:attr:`ALNSInstance.capacity_slack`), ``initial_capacity_slack``
    that of the initial construction.
    """
    trainer.policy.eval()
    B = len(insts)
    n_iters = max(budgets)
    budget_marks = set(budgets)
    out: dict[int, list[float]] = {}

    gen = torch.Generator(device=trainer.device).manual_seed(seed)
    alns = alns_cls(insts, trainer.policy, initial_capacity_slack=initial_capacity_slack)
    alns.accept = make_sa_accept(optimization.sa_tau0, optimization.sa_tau_end)
    alns.total_iters = deploy_horizon
    if capacity_slack is not None:
        if len(capacity_slack) != B:
            raise ValueError("capacity_slack must list one slack per instance")
        alns.capacity_slack = list(capacity_slack)
    if head == "uniform":
        selector = uniform_selector(trainer.cfg, trainer.device, B, gen)
    elif head in _HEAD_SUBSETS:
        selector = head_subset_selector(
            trainer.cfg, trainer.device, B,
            [_HEAD_IDS[h] for h in _HEAD_SUBSETS[head]], gen)
    else:
        raise ValueError(f"unknown rollout head selector {head!r}")
    logged: LoggedSelector | RouletteSelector | None = None
    log: SelectionLog | None = None
    if selection is not None:
        rule = selection["rule"]
        if rule == "uniform":
            logged = LoggedSelector(selector)
        else:
            logged = RouletteSelector(trainer.cfg, trainer.device, B, gen, rule=rule)
        trace_marks = set(budget_marks)
        trace_marks.update(range(RP_SEGMENT, n_iters + 1, RP_SEGMENT))
        log = SelectionLog(trainer.cfg, B,
                           sorted(m for m in trace_marks if 0 < m <= n_iters),
                           window=RP_SEGMENT,
                           unit_stats=bool(selection.get("window_unit_stats", False)))

    for it in range(n_iters):
        if logged is None or log is None:
            alns.step(selector, generator=gen)
        else:
            # Pre-step costs give the roulette outcome tiers and the log's counters.
            old_cost = list(alns.costs)
            old_best = list(alns.best_costs)
            res = alns.step(logged, generator=gen)
            logged.observe(res, alns, old_cost, old_best)
            log.record(res, alns, old_cost, old_best, it)
        if (it + 1) in budget_marks:
            out[it + 1] = list(alns.best_costs)
            if routes_out is not None:
                routes_out[it + 1] = [[list(r) for r in best] for best in alns.best_routes]
    if log is not None and logged is not None and log_out is not None:
        log_out[str(n_iters)] = {**log.to_payload(), **logged.state_payload()}
    return out


# ---------------------------------------------------------------------------
# Worker pool: every (row, stream) rollout is an independent job. The panel is
# loaded once in the parent and shipped to the workers as CPU tensors; a job runs
# wholly on one worker's device. Rollouts are host-bound, so repeating a device
# entry in --rollout-devices puts several workers on it.
# ---------------------------------------------------------------------------
_POLICY_WORKER: dict[str, Any] = {}


def _policy_worker_init(device_q, config_json: str, inst_payload: list,
                        budgets: list[int], selection: dict[str, Any],
                        role_temps: list[float] | None, want_routes: bool,
                        capacity_slack: list[float] | None,
                        initial_capacity_slack: list[float] | None) -> None:
    """Claim a device from ``device_q`` and build this worker's policy holder and panel."""
    pin_threads()
    device = device_q.get()
    print(f"[eval worker {os.getpid()}] claimed {device}", flush=True)
    run_config = SavedRunConfig.model_validate_json(config_json).config
    trainer = PolicyHolder(run_config.arch_config.to_arch_config(), device=device)
    _apply_role_temps(trainer, role_temps)
    dev = trainer.device
    insts = [CVRPInstance(depot=d.to(dev), coords=c.to(dev), demand=q.to(dev), distance=m.to(dev))
             for d, c, q, m in inst_payload]
    _POLICY_WORKER.update(
        device=device, trainer=trainer, insts=insts, budgets=budgets,
        training=run_config.training, optimization=run_config.optimization,
        selection=selection, want_routes=want_routes, capacity_slack=capacity_slack,
        initial_capacity_slack=initial_capacity_slack, loaded=None)


def _policy_worker_run(job: Job) -> tuple[str, int, int, str, dict[int, list[float]], float,
                                          dict[str, Any], dict[int, list[list[list[int]]]] | None]:
    """Run one job; returns ``(row, seed, epoch, device, costs, seconds, log, routes)``.

    The last loaded checkpoint is kept, since jobs are submitted checkpoint-major.
    """
    row, token, ckpt, cell, head, seed, rule = job
    w = _POLICY_WORKER
    trainer = w["trainer"]
    if w["loaded"] != token:
        w["epoch"] = load_policy_checkpoint(trainer, Path(ckpt))
        w["loaded"] = token
    print(f"[eval worker {os.getpid()}] start {row} seed {seed} [{w['device']}]", flush=True)
    t0 = time.perf_counter()
    log_out: dict[str, Any] = {}
    routes_out: dict[int, list[list[list[int]]]] | None = {} if w["want_routes"] else None
    costs = _run_policy(
        trainer, w["insts"], w["budgets"], w["optimization"],
        w["training"].deploy_horizon, seed, alns_cls=_EVAL_CELLS[cell], head=head,
        selection={**w["selection"], "rule": rule}, log_out=log_out, routes_out=routes_out,
        capacity_slack=w["capacity_slack"], initial_capacity_slack=w["initial_capacity_slack"])
    return (row, seed, w["epoch"], w["device"], costs, time.perf_counter() - t0,
            log_out, routes_out)


def _run_policy_jobs_parallel(
    jobs: list[Job], devices: list[str], run_config, insts: list[CVRPInstance],
    budgets: list[int], *, selection: dict[str, Any], role_temps: list[float] | None,
    want_routes: bool, cache: _PolicyJobCache | None,
    results: dict[tuple[str, int], dict[str, Any]],
    capacity_slack: list[float] | None = None,
    initial_capacity_slack: list[float] | None = None,
) -> None:
    """Run the jobs missing from ``results`` (keyed ``(row, seed)``) on a worker pool.

    Each completed job lands in ``results`` as ``{"costs", "device", "log", "routes"}``
    and, when ``cache`` is given, in the job cache.
    """
    pending = [job for job in jobs if (job[0], job[5]) not in results]
    if results:
        print(f"rollout cache: {len(results)} completed jobs reused; "
              f"{len(pending)} remain")
    if not pending:
        return
    inst_payload = [(i.depot.cpu(), i.coords.cpu(), i.demand.cpu(), i.distance.cpu())
                    for i in insts]
    ctx = torch.multiprocessing.get_context("spawn")
    device_q = ctx.Queue()
    for d in devices:
        device_q.put(d)
    try:
        with ProcessPoolExecutor(
                max_workers=len(devices), mp_context=ctx, initializer=_policy_worker_init,
                initargs=(device_q, run_config.model_dump_json(), inst_payload, budgets,
                          selection, role_temps, want_routes, capacity_slack,
                          initial_capacity_slack)) as pool:
            futures = {pool.submit(_policy_worker_run, job): job for job in pending}
            try:
                for fut in as_completed(futures):
                    row, seed, epoch, device, costs, elapsed, log, routes = fut.result()
                    results[(row, seed)] = {"costs": costs, "device": device, "log": log,
                                            "routes": routes}
                    if cache is not None:
                        cache.store(futures[fut], costs, device, log, routes)
                    print(f"{row} (epoch {epoch}) seed {seed} [{device}]: "
                          + " ".join(f"@{b}={_mean(costs[b]):.4f}" for b in budgets)
                          + f" ({elapsed:.1f}s)")
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
    finally:
        device_q.close()
        device_q.join_thread()


# ---------------------------------------------------------------------------
# Aggregation and output
# ---------------------------------------------------------------------------
def _mean(xs: Sequence[float]) -> float:
    """Mean of a possibly-empty sequence (0.0 when empty)."""
    return sum(xs) / max(len(xs), 1)


def _sem(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


def _summarize(per_policy: dict[str, dict[int, list[list[float]]]],
               budgets: list[int]) -> dict[str, dict[str, dict[str, float]]]:
    """Per-(row, budget) mean and standard error over instances.

    ``per_policy[row][budget]`` is a list over streams of per-instance best costs;
    each instance is averaged over its streams first (instances are the sampling unit).
    """
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for name, by_budget in per_policy.items():
        summary[name] = {}
        for b in budgets:
            v = [_mean(inst_costs) for inst_costs in zip(*by_budget[b])]
            summary[name][str(b)] = {"mean": _mean(v), "sem": _sem(v)}
    return summary


def _print_table(summary: dict[str, dict[str, dict[str, float]]], budgets: list[int]) -> None:
    name_w = max(len(n) for n in summary) + 2
    print("policy".ljust(name_w) + "".join(f"{('@' + str(b)):>24}" for b in budgets))
    for name, by_budget in summary.items():
        cells = []
        for b in budgets:
            row = by_budget[str(b)]
            cell = f"{row['mean']:.4f}±{row['sem']:.4f}"
            cells.append(f"{cell:>24}")
        print(name.ljust(name_w) + "".join(cells))


def _write_best_routes_dump(
    path: Path, *, rows: list[str],
    routes: dict[tuple[str, int], dict[int, list[list[list[int]]]]],
    per_policy: dict[str, dict[int, list[list[float]]]],
    seeds: list[int], budgets: list[int], insts: list[CVRPInstance],
    panel_sha256: str,
) -> dict[str, Any]:
    """Write the ``--dump-best-routes`` JSONL; return its record for the result document.

    One record per (row, budget, instance, stream) in that nesting order. Every
    record's routes must visit customers 1..n exactly once and re-cost to the
    reported cost within 1e-5 relative.
    """
    cpu = [CVRPInstance(depot=i.depot.cpu(), coords=i.coords.cpu(),
                        demand=i.demand.cpu(), distance=i.distance.cpu()) for i in insts]
    tmp = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tmp.open("w") as handle:
        for row in rows:
            for budget in budgets:
                for reading, seed in enumerate(seeds):
                    by_budget = routes[(row, seed)]
                    costs = per_policy[row][budget][reading]
                    for j, inst in enumerate(cpu):
                        sol = [list(map(int, r)) for r in by_budget[budget][j]]
                        visited = sorted(c for r in sol for c in r)
                        if visited != list(range(1, inst.n_nodes + 1)):
                            raise RuntimeError(
                                f"--dump-best-routes: {row} @{budget} reading {reading} "
                                f"instance {j}: routes do not cover 1..{inst.n_nodes}")
                        cost = float(costs[j])
                        recost = inst.solution_cost(sol)
                        if abs(recost - cost) > 1e-5 * max(1.0, abs(cost)):
                            raise RuntimeError(
                                f"--dump-best-routes: {row} @{budget} reading {reading} "
                                f"instance {j}: routes re-cost {recost!r} != reported "
                                f"{cost!r}")
                        handle.write(json.dumps({
                            "row": row, "budget": budget, "instance": j,
                            "reading": reading, "seed": seed, "panel": panel_sha256,
                            "cost": cost, "routes": sol,
                        }, separators=(",", ":")) + "\n")
                        count += 1
    tmp.replace(path)
    digest = sha256_file(path)
    return {
        "path": str(path), "records": count, "sha256": digest, "rows": rows,
        "format": ("JSONL, one record per (row, budget, instance, reading): row, "
                   "budget, instance (panel index), reading (seed index), seed, panel "
                   "(content_sha256), cost (as in per_instance), routes (LOCAL "
                   "customer ids 1..n, depot implied)"),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nralns evaluate",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="""\
Equal-iteration paired evaluation of a trained solver and its classical comparators on a
panel (Sections 4.2 and 4.4). Every evaluation cell runs on the same instances from the same
initial solutions, once per rollout stream (stream s is seeded with 9000 + 137 s in every
cell), so the cells' costs are paired. The best-so-far cost of every instance is read at each
of --budgets iterations. The result document has one row per checkpoint, cell, head draw and
selector, named <checkpoint>+<cell>[+head_<draw>][+sel_<selector>][+rt<role temperatures>][+capq].

evaluation cells (--cells):
  classical_slot_related     the solver: learned intensifier and diversifier, classical Shaw
                             removal in the related slot, the cheapest / regret-2 repair draw
  classical_slot_int_rel     swap role test: the intensifier replaced by worst removal
  classical_slot_div_rel     swap role test: the diversifier replaced by random removal
  classical_both             the classical portfolio: worst, random and Shaw removal with the
                             same repair draw
  classical_regret2          the strongest classical solver: the classical portfolio with
                             regret-2 repair only
  classical_destroy          classical destroy with the learned repair head (Section 5.9.2)
  classical_slot_related_lr  the solver's destroy side with the learned repair head
                             (Section 5.9.2)

The removal role tests and the Shaw-slot removal are head draws of the solver cell
(--heads divrel / intrel / intdiv).""",
        epilog="""\
An interrupted panel is resumed by rerunning the same command: the job cache (--job-cache,
default <out>.jobs) keeps every finished (row, stream) job, the rerun runs only the missing
ones and writes the same document. There is no automatic retry.""")
    parser.add_argument("run_dir", metavar="RUN_DIR",
                        help="run directory holding config.json and checkpoints/")
    parser.add_argument("--epochs", type=int, nargs="+", default=None,
                        help="checkpoint epochs to evaluate (checkpoints/ckpt_epochN.pt; "
                             "rows are named ckpt_epochN+...)")
    parser.add_argument("--ckpt-path", nargs="+", default=None, metavar="LABEL=PATH",
                        help="further solver checkpoints by path (rows are named LABEL+...); "
                             "they must match the run's architecture")
    parser.add_argument("--cells", nargs="+", required=True, choices=tuple(_EVAL_CELLS), metavar="CELL",
                        help="evaluation cells, one row each (listed above)")
    parser.add_argument("--heads", nargs="+", default=None, choices=_HEAD_CHOICES,
                        help="destroy-head draw: uniform over all three slots, or uniform "
                             "over two (divrel: intensifier removed, intrel: diversifier "
                             "removed, intdiv: Shaw slot removed); one +head_<draw> row each "
                             "(default: uniform, no suffix)")
    parser.add_argument("--role-temps", type=float, nargs=3, default=None,
                        metavar=("T_INT", "T_DIV", "T_REL"),
                        help="role temperatures of the learned destroy heads (default: the "
                             "training temperatures recorded in the checkpoint; the solver is "
                             "deployed at 0.4 14.4 1.0); rows get the suffix "
                             "+rt<T_INT>_<T_DIV>_<T_REL>")
    parser.add_argument("--selectors", nargs="+", default=["uniform"], choices=SELECTION_RULES,
                        help="operator-selection rules crossed with every cell: uniform "
                             "(no row suffix), roulette (Ropke-Pisinger adaptive wheel over "
                             "destroy head x destruction bucket, +sel_roulette) or floored "
                             f"(the wheel with selection probabilities floored at {RP_FLOOR}/K, "
                             "+sel_floored)")
    parser.add_argument("--window-unit-stats", action="store_true",
                        help="also log, per 100-iteration window and per head x bucket "
                             "unit, the accepted / improving / new-best counts and gains")
    parser.add_argument("--budgets", type=int, nargs="+", default=[150, 500, 2000],
                        help="iteration budgets at which the best-so-far cost is read; the "
                             "rollouts run max(budgets) iterations (default: 150 500 2000)")
    parser.add_argument("--panel-path", required=True,
                        help="panel JSON (nralns panel uniform / import / xml100 / x)")
    parser.add_argument("--panel-size", type=int, default=None,
                        help="evaluate only the first N panel instances (default: all)")
    parser.add_argument("--seeds", type=int, default=2,
                        help="rollout streams per instance and row (default: %(default)s; "
                             "the paper: 6 on the n = 100 panels)")
    parser.add_argument("--rollout-devices", nargs="+", default=None, metavar="DEV",
                        help="one worker process per entry (repeat a device to run several "
                             "workers on it); default: --jobs workers on a CPU --device, "
                             "else one worker on --device")
    parser.add_argument("--jobs", "-j", type=int, default=8,
                        help="CPU worker count when --rollout-devices is not given (default: "
                             "%(default)s); the result does not depend on it")
    parser.add_argument("--device", default=None,
                        help="device the panel is loaded on (default: the device recorded in the run's "
                             "config.json, else cuda, mps or cpu, whichever is available)")
    parser.add_argument("--job-cache", default=None,
                        help="per-job result cache directory (default: <out>.jobs); a "
                             "relaunch of the same invocation runs only missing jobs")
    parser.add_argument("--no-job-cache", action="store_true",
                        help="disable the per-job result cache")
    parser.add_argument("--dump-best-routes", default=None, metavar="PATH",
                        help="write the best-so-far routes of every (row, budget, instance, "
                             "stream) as JSONL; a relative path resolves inside the run "
                             "directory")
    parser.add_argument("--capacity-tolerance-q", action="store_true",
                        help="capacity tolerance: accept routes loaded exactly to the capacity "
                             "Q_j. Demands are stored as float32 ratios q_i/Q_j, whose sum on "
                             "an exactly-full route can exceed 1 and fail the load check; this "
                             "adds 0.5/Q_j to the bound of every repair load check (classical "
                             "insertion and the learned repair decode), which still rejects "
                             "every over-full route (Q_j: the instance's cvrplib block, else the "
                             "panel's recorded capacity). Use it on panels with small integer "
                             "capacities: the paper's XML100 results use it on every "
                             "classical-repair cell, no other result does. Rows get the suffix "
                             "+capq")
    parser.add_argument("--capacity-tolerance-q-initial", action="store_true",
                        help="the same capacity tolerance for the initial nearest-neighbour "
                             "construction of every row (Q_j as for --capacity-tolerance-q); "
                             "recorded as capacity_tolerance_q_initial, no row suffix. A "
                             "separate flag because the cells of a document are paired only "
                             "if they start from the same initial solutions; no paper result "
                             "uses it")
    parser.add_argument("--out", default=None,
                        help="result JSON; a relative path resolves inside the run "
                             "directory (default: <run_dir>/evaluation.json)")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    budgets = sorted(set(args.budgets))
    heads = list(dict.fromkeys(args.heads or ["uniform"]))
    selection_rules = list(dict.fromkeys(args.selectors))
    if args.heads and any(rule != "uniform" for rule in selection_rules):
        parser.error("--selectors roulette/floored adapt the destroy-head draw, so they "
                     "cannot be combined with --heads")
    if args.job_cache and args.no_job_cache:
        parser.error("--job-cache and --no-job-cache are mutually exclusive")
    if not args.epochs and not args.ckpt_path:
        parser.error("name the checkpoints to evaluate with --epochs and/or --ckpt-path")
    if args.panel_size is not None and args.panel_size <= 0:
        parser.error("--panel-size must be positive")

    run_dir = resolve_run_dir(args.run_dir)
    run_config = load_run_config(run_dir)
    role_temps: list[float] | None = None
    if args.role_temps is not None:
        try:
            role_temps = list(_validate_role_temps(
                args.role_temps, run_config.arch_config.to_arch_config().n_destroy_heads))
        except ValueError as exc:
            parser.error(str(exc))
    rt_suffix = _role_temps_suffix(role_temps)
    selection_config: dict[str, Any] = {
        "granularity": "head_bucket",
        "rho": float(RP_RHO),
        "segment": int(RP_SEGMENT),
        "sigmas": [float(x) for x in RP_SIGMA],
        "floor": float(RP_FLOOR),
        "trace_every": int(RP_SEGMENT),
    }
    if args.window_unit_stats:
        selection_config["window_unit_stats"] = True
    device = args.device or run_config.runtime.device or default_device()
    out_path = run_dir / (args.out or "evaluation.json")

    artifact = load_panel(args.panel_path, device=device)
    panel_size = artifact.size if args.panel_size is None else args.panel_size
    if panel_size > artifact.size:
        parser.error(f"--panel-size {panel_size} exceeds the panel size {artifact.size}")
    insts = artifact.instances[:panel_size]
    panel_ref = artifact.reference(selected_size=panel_size)
    # The capacity tolerance: per-instance slack 0.5 / Q_j (None: the default check).
    capacity_record: dict[str, Any] | None = None
    capacity_slacks: list[float] | None = None
    if args.capacity_tolerance_q:
        learned_repair = any(not issubclass(_EVAL_CELLS[cell], ClassicalRepairALNS)
                             for cell in args.cells)
        try:
            capacity_record = capacity_tolerance_record(
                artifact, panel_size, learned_repair=learned_repair)
        except ValueError as exc:
            raise Refusal(str(exc)) from exc
        capacity_slacks = [capacity_tolerance_slack(q) for q in capacity_record["capacities"]]
    capq_suffix = CAPACITY_TOLERANCE_ROW_SUFFIX if capacity_record is not None else ""
    # The capacity tolerance of the initial construction (every row), likewise.
    initial_record: dict[str, Any] | None = None
    initial_slacks: list[float] | None = None
    if args.capacity_tolerance_q_initial:
        try:
            initial_record = capacity_tolerance_initial_record(artifact, panel_size)
        except ValueError as exc:
            raise Refusal(str(exc)) from exc
        initial_slacks = [capacity_tolerance_slack(q) for q in initial_record["capacities"]]
    dump_path = run_dir / args.dump_best_routes if args.dump_best_routes else None
    print(f"run: {run_dir}")
    print(f"panel: {panel_size} instances ({panel_ref['id']}, sha256 "
          f"{panel_ref['content_sha256'][:12]}, device {device}); budgets {budgets}; "
          f"seeds {args.seeds}; heads {heads}; selectors {selection_rules}"
          + (f"; role_temps {role_temps}" if role_temps is not None else "")
          + ("; capacity_tolerance_q" if capacity_record is not None else "")
          + ("; capacity_tolerance_q_initial" if initial_record is not None else ""))

    seeds = [9000 + 137 * s for s in range(max(args.seeds, 1))]
    cells = list(dict.fromkeys(args.cells))
    # (row suffix, cell, head, selection rule), in the canonical row order.
    specs = [(f"+{cell}" + (f"+head_{head}" if args.heads is not None else "")
              + ("" if rule == "uniform" else f"+sel_{rule}") + rt_suffix + capq_suffix,
              cell, head, rule)
             for cell in cells for head in heads for rule in selection_rules]

    ckpt_tokens: list[tuple[str, Path]] = []
    for epoch in args.epochs or []:
        if epoch < 0:
            parser.error(f"checkpoint epochs must be non-negative (got {epoch})")
        ckpt_tokens.append((f"ckpt_epoch{epoch}", _locate_checkpoint(run_dir, epoch)))
    for token in args.ckpt_path or []:
        label, sep, path = token.partition("=")
        if not sep or not label or not path:
            parser.error(f"--ckpt-path expects LABEL=PATH (got {token!r})")
        ckpt_tokens.append((label, Path(path).expanduser()))

    if args.rollout_devices:
        devices = [d for v in args.rollout_devices for d in v.split()]
    elif str(device) == "cpu":
        devices = [str(device)] * max(args.jobs, 1)
    else:
        devices = [str(device)]
    jobs: list[Job] = [
        (name + row_suffix, name, str(ckpt), cell, head, seed, rule)
        for name, ckpt in ckpt_tokens
        for row_suffix, cell, head, rule in specs
        for seed in seeds]

    cache: _PolicyJobCache | None = None
    if not args.no_job_cache:
        cache_root = (Path(args.job_cache).expanduser() if args.job_cache
                      else Path(str(out_path) + ".jobs"))
        if not cache_root.is_absolute():
            cache_root = run_dir / cache_root
        invocation: dict[str, Any] = {
            "run_dir": str(run_dir.resolve()),
            "config_sha256": sha256_file(config_path(run_dir)),
            "panel": {**{k: v for k, v in panel_ref.items() if k != "source_path"},
                      "materialize_device": str(device)},
            "budgets": budgets, "seeds": seeds,
            "rollout_devices": devices,
            "checkpoints": {name: source_fingerprint(ckpt) for name, ckpt in ckpt_tokens},
            "rollout_specs": specs,
            "selection": {"selectors": selection_rules, **selection_config},
        }
        if role_temps is not None:
            invocation["role_temps"] = role_temps
        if capacity_record is not None:
            # Changes what a classical-repair rollout computes; the +capq row suffix
            # already separates the job identities, the record names the setting.
            invocation["capacity_tolerance_q"] = capacity_record
        if initial_record is not None:
            # Changes every row's initial solutions; the rows keep their names.
            invocation["capacity_tolerance_q_initial"] = initial_record
        cache = _PolicyJobCache(cache_root, invocation)
        print(f"job cache: {cache.directory}")

    results: dict[tuple[str, int], dict[str, Any]] = {}
    if cache is not None:
        for job in jobs:
            hit = cache.load(job, want_routes=dump_path is not None)
            if hit is None:
                continue
            costs, cached_device, log, routes = hit
            row, seed = job[0], job[5]
            if sorted(costs) != budgets or any(len(costs[b]) != panel_size for b in budgets):
                raise ValueError(f"invalid cached result for {row} seed {seed}")
            if cached_device not in devices:
                raise ValueError(f"cached result for {row} seed {seed} ran on "
                                 f"{cached_device!r}, outside the devices {devices}")
            results[(row, seed)] = {"costs": costs, "device": cached_device, "log": log,
                                    "routes": routes}

    print(f"rollout pool: {len(jobs)} jobs on {devices}")
    _run_policy_jobs_parallel(
        jobs, devices, run_config, insts, budgets, selection=selection_config,
        role_temps=role_temps, want_routes=dump_path is not None, cache=cache,
        results=results, capacity_slack=capacity_slacks,
        initial_capacity_slack=initial_slacks)
    per_policy: dict[str, dict[int, list[list[float]]]] = {}
    for name, _ckpt in ckpt_tokens:
        for row_suffix, _cell, _head, _rule in specs:
            row = name + row_suffix
            per_policy[row] = {b: [results[(row, seed)]["costs"][b] for seed in seeds]
                               for b in budgets}

    summary = _summarize(per_policy, budgets)
    print()
    _print_table(summary, budgets)

    output: dict[str, Any] = {
        # Recorded key name of the released documents: the run directory.
        "attempt": str(run_dir),
        "panel_size": panel_size,
        "panel": panel_ref,
        "device": str(device),
        "budgets": budgets,
        "seeds": seeds,
        # The annealing clock (it / deploy_horizon); the report's readers check it.
        "frac_horizon": "deploy",
        "cells": {f"+{cell}": cell for cell in cells},
        "heads": heads,
        "job_cache": str(cache.directory) if cache is not None else None,
        "rollout_devices_configured": devices,
        "rollout_device_by_job": {
            f"{row}::seed{seed}": results[(row, seed)]["device"]
            for row, seed in sorted(results)
        },
        "summary": summary,
        "per_instance": {
            name: {str(b): runs for b, runs in by_budget.items()}
            for name, by_budget in per_policy.items()
        },
    }
    if role_temps is not None:
        output["role_temps"] = role_temps
        output["role_temps_row_suffix"] = rt_suffix
    if capacity_record is not None:
        output["capacity_tolerance_q"] = capacity_record
        output["capacity_tolerance_q_row_suffix"] = capq_suffix
    if initial_record is not None:
        output["capacity_tolerance_q_initial"] = initial_record
    if dump_path is not None:
        output["best_routes_dump"] = _write_best_routes_dump(
            dump_path, rows=list(per_policy),
            routes={key: r["routes"] for key, r in results.items()}, per_policy=per_policy,
            seeds=seeds, budgets=budgets, insts=insts,
            panel_sha256=panel_ref["content_sha256"])
        print(f"wrote {output['best_routes_dump']['records']} best-routes records "
              f"to {dump_path}")
    # The repair pool is a property of each cell, recorded separately from the
    # head x destruction-size selection rule.
    output["selection"] = {
        "selectors": selection_rules,
        **selection_config,
        "head_size_selection": selection_rules,
        "repair_pool_selection": {f"+{cell}": _CELL_REPAIR_POOL[cell] for cell in cells},
        "repair_pool_legend": _REPAIR_POOL_LEGEND,
    }
    # Written last: ``nralns report slim`` parses the document head up to this key.
    selection_log: dict[str, dict[str, Any]] = {}
    for (row, seed), r in sorted(results.items()):
        selection_log.setdefault(row, {})[f"seed{seed}"] = r["log"]
    output["selection_log"] = selection_log
    atomic_write_json(out_path, output)
    print(f"\nwrote {out_path}")
