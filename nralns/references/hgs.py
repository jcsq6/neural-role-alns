"""HGS reference: PyVRP 0.12.2's hybrid genetic search at the equal-time limit.

For every (instance of the panel prefix, PyVRP seed) the instance is solved with
PyVRP under ``MaxRuntime(T)``, ``T = keys[KEY].T_seconds`` of an equal-time limit
record (the same limit our solver runs at), and one row is recorded. Example (the
T^100 row of the paper's HGS comparison)::

    nralns hgs --panel-path panels/H_203_100.json \\
      --panel-size 320 --limit-record results/equal_time/time_limits.json --limit-key n100 \\
      --seeds 0 1 2 3 --workers 14 --scale 1000000 --out hgs_T100.json --resume

Instance mapping
----------------
* Uniform panels (``--capacity-source default_capacity``): ``Q = default_capacity(n)``
  (cross-checked against the panel's ``distribution.capacity``); integer demands
  ``round(ratio x Q)``, refused unless ``|ratio x Q - round(ratio x Q)| < 1e-4``, so an
  exactly-full route is as feasible for PyVRP as for our integers.
* Benchmark panels (``--capacity-source panel-instance``): ``Q_j`` and the integer
  demands come from each instance's ``cvrplib`` block, cross-checked against the
  panel's float32 ratios.
* ``--distance scaled``: every ordered edge is ``round(distance x scale)`` (self loops
  0) and every location ``round(coord x scale)``. ``--distance official``: the VRPLIB
  EUC_2D metric ``floor(sqrt(dx^2 + dy^2) + 0.5)`` over the block's original integer
  coordinates (no scale); PyVRP costs are then official integer units, and
  ``result.official_cost_int`` re-costs the decoded routes in that metric.
* The fleet is unlimited (``num_available = n``); no durations or time windows.
* PyVRP 0.12.x orders the depot before the clients (in insertion order), so a visit
  index IS our LOCAL customer id; every decoded route's integer load is asserted equal
  to PyVRP's ``route.delivery()``.
* The reported ``result.cost`` is our float ``CVRPInstance.solution_cost`` of the
  decoded routes, in panel units. Feasibility is re-checked per route under
  ``sum demand_int <= Q``; separately, the number of routes the learned repair
  decoder's default double-precision capacity check (``load + dc <= 1.0 + 1e-9``, also
  the initial construction's) would reject is counted. That count says nothing about
  the solver, whose repair is classical: its float32 load check of
  ``nralns.search.operators._insertion_costs`` rejects far fewer routes (see
  ``nralns.panels.cvrplib``).

Clock and execution
-------------------
``MaxRuntime`` clocks PyVRP's search only; the model build and ``Model.solve``'s
internal ``ProblemData`` build are outside it. ``--workers`` spawned single-threaded
processes (``OMP_NUM_THREADS=1``, torch pools pinned to 1) each run one untimed,
discarded warm-up solve of panel instance 0 under ``MaxRuntime(1)`` before their
first row. Rows are dispatched in a fixed shuffled order, and a host-calibration
probe is timed before every solve (outside its clock). The limit record pins the CPU
model it was calibrated on; a run on another CPU model is refused. The output is one
JSON document, atomically rewritten after every row; ``--resume`` continues a
matching incomplete document.

PyVRP is an optional dependency pinned to :data:`PYVRP_VERSION`: 0.12.2 is the last
release whose ``Model.solve`` runs the hybrid genetic search (``GeneticAlgorithm``);
later releases run an iterated local search, which is refused.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import math
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import torch

from ..cli import Refusal
from ..evaluation.execution import (
    ALLOW_PIN_MISMATCH_FLAG,
    LIMIT_RECORD_HINT,
    append_execution_history,
    atomic_write_json,
    dispatch_order,
    host_calibration_probe,
    json_digest,
    load_limit_record,
    measure_execution_pin,
    node_id,
    open_output,
    pin_field_matches,
    pin_process_threads,
    utc_now,
    warn_pin_mismatch,
)
from ..graph import ArchConfig
from ..instance import CVRPInstance, default_capacity
from ..panels.cvrplib import nint_euc2d_matrix
from ..panels.format import (
    DEMAND_EXACTNESS_TOL,
    Panel,
    cvrplib_instance_mapping,
    load_panel,
)

PYVRP_VERSION = "0.12.2"
_SOLVER_ALGORITHM = "GeneticAlgorithm"
_ARTIFACT_KIND = "hgs_reference_v1"
# The time-limit rule and the (empty) grant-table list are part of every row's
# identity digest; they keep their recorded values so row ids stay comparable.
_TIME_LIMIT_RULE = "constant-record"
_WARMUP_SOLVES = 1
_WARMUP_RUNTIME_SECONDS = 1.0
_WARMUP_INSTANCE = 0
_WARMUP_SEED = 0
_CAPACITY_SOURCE = "default_capacity"
_CAPACITY_SOURCES: tuple[str, ...] = (_CAPACITY_SOURCE, "panel-instance")
_DISTANCE_MODES: tuple[str, ...] = ("scaled", "official")
_OVERRUN_FACTOR = 1.05
# The learned repair decoder's default capacity check (float64 ``load + dc <= 1.0 + eps``).
_FLOAT_RULE_EPS = 1e-9
# Rows are solved in a seeded shuffled order so that slow drift of the machine
# (thermal, allocator) lands as noise across instances, not on particular ones.
_DISPATCH_SEED = 118
_INSTALL_HINT = (
    f"Install it as the optional `hgs` extra (pyvrp=={PYVRP_VERSION}), preferably in a "
    "separate environment: `uv sync --extra hgs`.")

# Descriptions recorded verbatim in every output document (covered by its
# invocation digest, which --resume matches).
_MAPPING_SEMANTICS = (
    "Q = default_capacity(n) (cross-checked against the panel's recorded "
    "capacity); demand_int = round(ratio x Q) after asserting |ratio x Q - "
    "round(ratio x Q)| < 1e-4 for every customer (lossless: an exactly-full route "
    "is PyVRP-feasible); vehicle capacity = Q; num_available = n; distances "
    "round(distance x scale) for every ordered pair via Model.add_edge (self loops "
    "0); locations round(coord x scale); no durations or time windows")
_CLOCK_SEMANTICS = (
    "MaxRuntime(T_j) clocks PyVRP's search only (started at its first stopping "
    "check); the Model build and Model.solve's ProblemData build are outside it, "
    "which is pro-PyVRP relative to the learned grant (encode + construction "
    "inside) -- disclosed, not corrected. wall_seconds brackets Model.solve. The "
    "host-calibration probe runs before the model build and is excluded from both")
_MAPPING_SEMANTICS_PANEL_INSTANCE = (
    "Q_j and integer demands from each panel instance's cvrplib block, cross-checked "
    "against round(ratio x Q_j) of the panel's float32 ratios; vehicle capacity = Q_j; "
    "num_available = n_j; no durations or time windows")
_DISTANCE_SEMANTICS = {
    "scaled": (
        "distances round(distance x scale) for every ordered pair via Model.add_edge "
        "(self loops 0); locations round(coord x scale)"),
    "official": (
        "distances = the official VRPLIB EUC_2D metric floor(sqrt(dx^2+dy^2)+0.5) of the "
        "cvrplib block's original integer coordinates for every ordered pair (self loops "
        "0); locations = those coordinates; no scale. PyVRP costs and stats_trace are "
        "official integer units; result.cost is our float cost in panel units"),
}


# ---------------------------------------------------------------------------
# Guarded, deferred PyVRP import.
# ---------------------------------------------------------------------------
def _import_pyvrp() -> tuple[Any, Any]:
    """Return ``(pyvrp, pyvrp.stop)`` or refuse with the install instructions."""
    try:
        pyvrp = importlib.import_module("pyvrp")
        stop = importlib.import_module("pyvrp.stop")
    except ImportError as exc:
        raise Refusal(
            f"nralns.references.hgs needs PyVRP {PYVRP_VERSION}, which is not "
            f"importable in this environment ({exc}). {_INSTALL_HINT}") from exc
    version = importlib.metadata.version("pyvrp")
    if version != PYVRP_VERSION:
        raise Refusal(
            f"PyVRP {version} is installed but the HGS reference needs "
            f"pyvrp=={PYVRP_VERSION}. {_INSTALL_HINT}")
    if _pyvrp_identity(pyvrp)["solver_algorithm"] != _SOLVER_ALGORITHM:
        raise Refusal(
            f"PyVRP {version} does not expose the HGS {_SOLVER_ALGORITHM}")
    return pyvrp, stop


def _pyvrp_identity(pyvrp: Any) -> dict[str, Any]:
    algorithm = (
        "GeneticAlgorithm" if hasattr(pyvrp, "GeneticAlgorithm")
        else "IteratedLocalSearch" if hasattr(pyvrp, "IteratedLocalSearch")
        else None)
    try:
        vrplib_version: str | None = importlib.metadata.version("vrplib")
    except importlib.metadata.PackageNotFoundError:
        vrplib_version = None
    return {
        "package": "pyvrp",
        "version": importlib.metadata.version("pyvrp"),
        "vrplib_version": vrplib_version,
        # The search class Model.solve runs: GeneticAlgorithm = hybrid genetic search
        # (HGS); PyVRP >= 0.13 replaced it with an IteratedLocalSearch.
        "solver_algorithm": algorithm,
        "solver_label": "PyVRP HGS (hybrid genetic search)",
        "solve_call": (
            "Model.solve(stop=MaxRuntime(T_j), seed=seed, display=False, "
            "collect_stats=True), default SolveParams"),
    }


# ---------------------------------------------------------------------------
# Instance mapping (the numeric contract).
# ---------------------------------------------------------------------------
def resolve_capacity(n_customers: int, panel_capacity: Any = None) -> int:
    """``Q = default_capacity(n)`` as an integer; refuse a disagreeing panel."""
    capacity = default_capacity(n_customers)
    if capacity != round(capacity) or capacity <= 0:
        raise ValueError(
            f"default_capacity({n_customers}) = {capacity!r} is not a positive "
            "integer; the exact demand mapping needs an integer Q")
    if panel_capacity is not None and float(panel_capacity) != capacity:
        raise ValueError(
            f"the panel records capacity {panel_capacity!r} but the mapping pins "
            f"Q = default_capacity({n_customers}) = {capacity!r}")
    return int(capacity)


def integer_demands(
    inst: CVRPInstance,
    capacity: int,
    *,
    tol: float = DEMAND_EXACTNESS_TOL,
) -> tuple[list[int], float]:
    """Exact integer demands ``round(ratio x Q)``; returns (demands, max residual).

    Refuses any customer whose ``ratio x Q`` is not within ``tol`` of an integer
    (naming the customer and its residual), or whose integer demand exceeds Q.
    """
    ratios = [float(value) for value in inst.demand.detach().cpu().tolist()]
    out: list[int] = []
    max_residual = 0.0
    for customer, ratio in enumerate(ratios, start=1):
        scaled = ratio * capacity
        nearest = round(scaled)
        residual = abs(scaled - nearest)
        if not residual < tol:
            raise ValueError(
                f"customer {customer} has demand ratio {ratio!r}; ratio x Q = "
                f"{scaled!r} (Q = {capacity}) is not an integer demand (residual "
                f"{residual:.6g} >= {tol:g}); the demand mapping is exact and refuses "
                "rather than rounds")
        if not 0 <= nearest <= capacity:
            raise ValueError(
                f"customer {customer} integer demand {nearest} is outside "
                f"[0, Q={capacity}]")
        out.append(int(nearest))
        max_residual = max(max_residual, residual)
    return out, max_residual


def integer_distances(inst: CVRPInstance, scale: int) -> list[list[int]]:
    """``round(distance x scale)`` for every ordered pair (depot = row/col 0)."""
    matrix = torch.round(inst.distance.detach().cpu().double() * scale)
    table = [[int(v) for v in row] for row in matrix.to(torch.int64).tolist()]
    bad = [i for i in range(len(table)) if table[i][i] != 0]
    if bad:
        raise ValueError(
            f"nonzero self-loop distance at nodes {bad[:8]}; PyVRP requires 0 and "
            "the panel's distance diagonal should be exact 0")
    return table


def integer_coords(inst: CVRPInstance, scale: int) -> list[tuple[int, int]]:
    """Depot + customers as ``round(coord x scale)`` integer locations."""
    coords = torch.round(inst.all_coords().detach().cpu().double() * scale)
    return [(int(x), int(y)) for x, y in coords.to(torch.int64).tolist()]


def official_distances(coords_original: list[list[int]]) -> list[list[int]]:
    """The official VRPLIB EUC_2D integer matrix (depot = row/col 0), refusing a
    nonzero self loop exactly like :func:`integer_distances`."""
    table = [[int(v) for v in row] for row in nint_euc2d_matrix(coords_original).tolist()]
    bad = [i for i in range(len(table)) if table[i][i] != 0]
    if bad:
        raise ValueError(f"nonzero official self-loop distance at nodes {bad[:8]}")
    return table


def instance_mapping(
    panel: Panel,
    index: int,
    *,
    capacity_source: str,
    distance: str,
    scale: int,
    capacity: int | None = None,
) -> dict[str, Any]:
    """Every numeric input of instance ``index``'s model under the chosen mapping.

    ``capacity_source='default_capacity'`` uses the run-wide ``capacity`` (resolved by
    :func:`resolve_capacity`) and :func:`integer_demands`; ``'panel-instance'`` reads ``Q_j`` / integer demands from the
    instance's ``cvrplib`` block (:func:`cvrplib_instance_mapping`).
    ``distance='scaled'`` is :func:`integer_distances` / :func:`integer_coords` at
    ``scale``; ``'official'`` is :func:`official_distances` over the block's original
    integer coordinates. Returns ``capacity, demands, max_residual, distances,
    coords`` (plus ``official_matrix`` under ``official``). ``ValueError`` on refusal.
    """
    inst = panel.instances[index]
    if capacity_source == _CAPACITY_SOURCE:
        if capacity is None:
            raise ValueError("the default_capacity mapping needs the run-wide capacity")
        cap = int(capacity)
        demands, max_residual = integer_demands(inst, cap)
    elif capacity_source == "panel-instance":
        try:
            cap, demands = cvrplib_instance_mapping(panel, index)
        except ValueError as exc:
            raise ValueError(f"--capacity-source panel-instance REFUSAL: {exc}") from exc
        ratios = [float(v) for v in inst.demand.detach().cpu().tolist()]
        max_residual = max(abs(r * cap - d) for r, d in zip(ratios, demands))
    else:
        raise ValueError(f"unknown capacity source {capacity_source!r}")
    out: dict[str, Any] = {"capacity": cap, "demands": demands,
                           "max_residual": max_residual}
    if distance == "scaled":
        out["distances"] = integer_distances(inst, scale)
        out["coords"] = integer_coords(inst, scale)
    elif distance == "official":
        block = panel.block(index, "cvrplib")
        original = None if block is None else block.get("coords_original")
        if not isinstance(original, list) or len(original) != inst.n_nodes + 1:
            raise ValueError(
                f"--distance official REFUSAL: panel {panel.panel_id} instance {index} "
                "has no cvrplib.coords_original with n+1 integer points (depot first)")
        out["distances"] = official_distances(original)
        out["coords"] = [(int(x), int(y)) for x, y in original]
    else:
        raise ValueError(f"unknown distance mode {distance!r}")
    return out


def build_model(
    pyvrp: Any,
    inst: CVRPInstance,
    *,
    capacity: int,
    demands: list[int],
    distances: list[list[int]],
    coords: list[tuple[int, int]],
) -> Any:
    """The PyVRP ``Model`` of one instance (depot first, then customers 1..n)."""
    n = inst.n_nodes
    model = pyvrp.Model()
    # PyVRP 0.12.x: coordinates live on the depot/client objects themselves.
    # Depot first, then customers 1..n in order: location index == LOCAL id.
    locations = [model.add_depot(x=coords[0][0], y=coords[0][1])]
    model.add_vehicle_type(num_available=n, capacity=[capacity])
    for customer in range(1, n + 1):
        x, y = coords[customer]
        locations.append(
            model.add_client(x=x, y=y, delivery=[demands[customer - 1]]))
    for frm in range(n + 1):
        row = distances[frm]
        for to in range(n + 1):
            model.add_edge(
                locations[frm], locations[to], distance=row[to], duration=0)
    return model


def decode_routes(result: Any, demands: list[int]) -> list[list[int]]:
    """LOCAL-id routes (1..n) of ``result.best``; asserts PyVRP's own loads.

    PyVRP 0.12.x ``Route.visits()`` returns LOCATION indices with the depot at 0
    and clients at 1..n in insertion order, i.e. our LOCAL ids directly.  The
    integer load of every decoded route must equal PyVRP's ``route.delivery()``
    -- an off-by-one decode fails here.
    """
    routes: list[list[int]] = []
    for route in result.best.routes():
        local = [int(v) for v in route.visits()]
        delivered = [int(v) for v in route.delivery()]
        ours = sum(demands[c - 1] for c in local)
        if delivered != [ours]:
            raise RuntimeError(
                f"internal error: decoded route {local} carries integer "
                f"load {ours} but PyVRP reports delivery {delivered}; the "
                "Route.visits() -> LOCAL id decode is wrong")
        routes.append(local)
    return routes


def route_checks(
    inst: CVRPInstance,
    routes: list[list[int]],
    demands: list[int],
    capacity: int,
) -> dict[str, Any]:
    """Coverage, the exact integer capacity rule, and the float-rule count.

    ``int_feasible`` is ``sum demand_int <= Q`` per route, the exact rule.
    ``float_rule_rejects`` replays the route customer by customer through the learned
    repair decoder's default float64 check ``load + dc <= 1.0 + 1e-9``: a descriptive
    count, never a feasibility flag. It is not the solver's rule: the solver repairs with
    classical insertion, whose float32 load check accepts different routes.
    """
    n = inst.n_nodes
    visited = sorted(c for route in routes for c in route)
    per_route: list[dict[str, Any]] = []
    for route in routes:
        load_int = sum(demands[c - 1] for c in route)
        load_float = 0.0
        float_rejects = False
        for customer in route:
            dc = float(inst.demand_of(customer))
            if not load_float + dc <= 1.0 + _FLOAT_RULE_EPS:
                float_rejects = True
            load_float += dc
        per_route.append({
            "size": len(route),
            "load_int": load_int,
            "int_feasible": load_int <= capacity,
            "load_float": load_float,
            "float_rule_rejects": float_rejects,
        })
    return {
        "coverage_ok": visited == list(range(1, n + 1)),
        "capacity": capacity,
        "routes": len(routes),
        "int_infeasible_routes": sum(not r["int_feasible"] for r in per_route),
        "all_routes_int_feasible": all(r["int_feasible"] for r in per_route),
        "float_rule_rejected_routes": sum(
            r["float_rule_rejects"] for r in per_route),
        "full_routes": sum(r["load_int"] == capacity for r in per_route),
        "per_route": per_route,
    }


def _stats_trace(result: Any) -> dict[str, Any] | None:
    """Best-feasible-cost-vs-runtime step function from ``res.stats`` (0.12.x).

    PyVRP 0.12.x's genetic algorithm collects, per iteration, a per-iteration
    runtime delta and the FEASIBLE subpopulation's best cost (``feas_stats``;
    NaN while that subpopulation is empty).  The running minimum of the latter
    is the best-feasible-so-far curve; only the points where it changes are kept,
    which reconstructs it losslessly.  (``Result.best`` is the run's best
    solution and is what the row's costs are read from.)
    """
    stats = getattr(result, "stats", None)
    feas = list(getattr(stats, "feas_stats", []) or [])
    runtimes = list(getattr(stats, "runtimes", []) or [])
    if not feas or len(feas) != len(runtimes):
        return None
    points: list[list[Any]] = []
    cumulative = 0.0
    best: int | None = None
    for iteration, (datum, delta) in enumerate(zip(feas, runtimes), start=1):
        cumulative += float(delta)
        value = float(datum.best_cost)
        if math.isnan(value) or math.isinf(value):
            continue
        if best is None or int(value) < best:
            best = int(value)
            points.append([iteration, cumulative, best])
    return {
        "columns": [
            "iteration", "cumulative_runtime_seconds", "best_feasible_cost_int"],
        "points": points,
        "iterations_collected": len(feas),
        "runtime_collected_seconds": cumulative,
        "semantics": (
            "PyVRP 0.12.x GeneticAlgorithm Statistics: running minimum of the "
            "feasible subpopulation's best integer cost, kept only where it "
            "improves; cumulative_runtime_seconds sums PyVRP's per-iteration "
            "runtimes. Divide by the distance scale for float cost"),
    }


# ---------------------------------------------------------------------------
# Time limit.
# ---------------------------------------------------------------------------
def _record_time_limits(
    document: dict[str, Any],
    fingerprint: dict[str, Any],
    entry: dict[str, Any],
    limit_source: dict[str, Any],
    *,
    path: str,
    selected_size: int,
) -> dict[str, Any]:
    """T_j = T = keys[KEY].T_seconds of the limit record for every instance."""
    limit = float(limit_source["T_seconds"])
    return {
        "rule": _TIME_LIMIT_RULE,
        "semantics": (
            "T_j = T = keys[KEY].T_seconds of the equal_time limit record for "
            "EVERY instance j of the served panel (no grant tables)"),
        "limit_source": dict(limit_source),
        "record": {
            "path": path,
            "sha256": fingerprint["sha256"],
            "source": fingerprint,
            "kind": document.get("kind"),
            "entry": document.get("entry"),
            "key": limit_source["key"],
            "status": entry.get("status"),
            "calibration_panel": entry.get("calibration_panel"),
            "N": entry.get("N"),
        },
        "per_instance": [
            {"instance_id": j, "time_limit_seconds": limit}
            for j in range(selected_size)],
        "summary": {
            "instances": selected_size,
            "time_limit_seconds_median": limit,
            "time_limit_seconds_mean": limit,
            "time_limit_seconds_min": limit,
            "time_limit_seconds_max": limit,
            "time_limit_seconds_total": limit * selected_size,
        },
    }


def _check_record_cpu_model(
    document: dict[str, Any], *, cpu_model: str | None, source: str,
    allow_mismatch: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """This node's cpu_model against the limit record's pinned one (the asserted field).

    Returns ``(record pin, {"node_class.cpu_model": {record, here, match}})``. A
    mismatch is refused unless ``allow_mismatch`` (then it is printed as a warning).
    The solver is single-threaded CPU code, so only the CPU model is asserted; the
    other pin fields are recorded (``pin_comparison.recorded``).
    """
    pin = document["execution_pin"]
    record_cpu = (pin.get("node_class") or {}).get("cpu_model")
    field = {"record": record_cpu, "here": cpu_model, "match": cpu_model == record_cpu}
    if not field["match"]:
        problem = (f"this machine's cpu_model {cpu_model!r} != {source}'s execution_pin "
                   f"cpu_model {record_cpu!r}")
        if not allow_mismatch:
            raise ValueError(
                "the HGS reference must run on the CPU model its time limit was "
                f"calibrated on: {problem}. {LIMIT_RECORD_HINT}")
        warn_pin_mismatch([problem], against=f"limit record {source}")
    return pin, {"node_class.cpu_model": field}


# ---------------------------------------------------------------------------
# One row.
# ---------------------------------------------------------------------------
def _row_id(identity: dict[str, Any], instance_id: int, seed: int) -> str:
    return json_digest({**identity, "instance_id": instance_id, "seed": seed})


def solve_instance(
    pyvrp: Any,
    inst: CVRPInstance,
    *,
    capacity: int,
    scale: int,
    seed: int,
    stop: Any,
    mapping: dict[str, Any] | None = None,
    capacity_source: str = _CAPACITY_SOURCE,
    distance: str = "scaled",
) -> dict[str, Any]:
    """Build + solve one instance; the row's science (no identity/execution).

    ``mapping`` (from :func:`instance_mapping`) supplies the inputs of the
    panel-instance / official mappings; ``None`` = the default_capacity + scaled
    mapping, computed here inside the build clock. Under ``official`` the row also
    records the official re-cost of the decoded routes.
    """
    build_started = time.perf_counter()
    if mapping is None:
        demands, max_residual = integer_demands(inst, capacity)
        distances = integer_distances(inst, scale)
        coords = integer_coords(inst, scale)
    else:
        capacity = int(mapping["capacity"])
        demands, max_residual = mapping["demands"], float(mapping["max_residual"])
        distances, coords = mapping["distances"], mapping["coords"]
    model = build_model(
        pyvrp, inst, capacity=capacity, demands=demands,
        distances=distances, coords=coords)
    build_seconds = time.perf_counter() - build_started
    solve_started = time.perf_counter()
    result = model.solve(stop=stop, seed=seed, display=False, collect_stats=True)
    solve_finished = time.perf_counter()
    routes = decode_routes(result, demands)
    feasible = bool(result.is_feasible())
    pyvrp_cost = result.cost() if feasible else None
    ours = float(inst.solution_cost(routes))
    official = distance == "official"
    official_cost_int: int | None = None
    if official:
        official_cost_int = sum(
            distances[a][b] for route in routes
            for a, b in zip([0, *route], [*route, 0]))
        if pyvrp_cost is not None and int(pyvrp_cost) != official_cost_int:
            raise RuntimeError(
                f"--distance official internal error: PyVRP cost {pyvrp_cost} != "
                f"official re-cost {official_cost_int} of the decoded routes")
    row: dict[str, Any] = {
        "model": {
            "build_seconds": build_seconds,
            "capacity": capacity,
            "capacity_source": capacity_source,
            "max_demand_residual": max_residual,
            "distance_scale": scale,
            "n_customers": inst.n_nodes,
        },
        "solve": {
            "seed": seed,
            "wall_seconds": solve_finished - solve_started,
            "pyvrp_runtime_seconds": float(result.runtime),
            "num_iterations": int(result.num_iterations),
            "clock_marks": {
                "solve_started": solve_started,
                "solve_finished": solve_finished,
                "note": (
                    "raw process-relative time.perf_counter() values, for "
                    "interval arithmetic within this row (probe exclusion)"),
            },
            "clock": _CLOCK_SEMANTICS,
        },
        "result": {
            "pyvrp_feasible": feasible,
            "pyvrp_cost_int": None if pyvrp_cost is None else int(pyvrp_cost),
            "pyvrp_cost_scaled": (
                None if pyvrp_cost is None else float(pyvrp_cost) / scale),
            "cost": ours,
            "cost_minus_pyvrp_scaled": (
                None if pyvrp_cost is None or official
                else ours - float(pyvrp_cost) / scale),
            "cost_semantics": (
                "cost = our float CVRPInstance.solution_cost of the decoded LOCAL "
                "routes (the reported cost); pyvrp_cost_scaled = PyVRP's integer "
                "objective / distance scale"),
            "routes": routes,
            "routes_sha256": json_digest(routes),
        },
        "feasibility": route_checks(inst, routes, demands, capacity),
        "stats_trace": _stats_trace(result),
    }
    if official:
        row["model"]["distance"] = "official"
        result_rec: dict[str, Any] = row["result"]
        result_rec["official_cost_int"] = official_cost_int
        result_rec["cost_metric"] = {
            "cost": "our float solution_cost in PANEL units (normalized coordinates)",
            "pyvrp_cost_int": "OFFICIAL integer VRPLIB EUC_2D nint units",
            "pyvrp_cost_scaled": "OFFICIAL integer units (scale 1)",
            "official_cost_int": "decoded routes re-costed in the official metric",
            "stats_trace": "best_feasible_cost_int in OFFICIAL integer units",
        }
    return row


# ---------------------------------------------------------------------------
# Execution: one code path for the serial run and every pool worker.
# ---------------------------------------------------------------------------
_WORKER: dict[str, Any] = {}


def _worker_setup(payload: dict[str, Any]) -> dict[str, Any]:
    pin_process_threads()
    pyvrp, stop_mod = _import_pyvrp()
    panel = load_panel(payload["panel_path"], device="cpu")
    if panel.content_sha256 != payload["panel_content_sha256"]:
        raise RuntimeError("worker loaded a different panel than the parent")
    state = {
        "pyvrp": pyvrp,
        "stop": stop_mod,
        "insts": panel.instances[: int(payload["selected_size"])],
        "panel": panel,
        "probe_cfg": ArchConfig(),
        "payload": payload,
        "node_id": node_id(),
    }
    warmup_solves = int(payload["warmup_solves"])
    if warmup_solves > 0:
        _run_warmup(state, warmup_solves)
    return state


def _run_warmup(state: dict[str, Any], solves: int) -> None:
    """Untimed, discarded solves of panel instance 0.

    Each runs the worker's own mapping/solve path under MaxRuntime(1 s) before any
    timed row, so per-process one-time costs (imports already done, first-solve
    allocations, page faults) land outside every row.  No row, probe or result is
    kept; only the count and the wall-clock it took are recorded per row.
    """
    started = time.perf_counter()
    for _ in range(solves):
        _solve(state, _WARMUP_INSTANCE, _WARMUP_SEED,
               state["stop"].MaxRuntime(_WARMUP_RUNTIME_SECONDS))
    state["warmup"] = {
        "solves": int(solves),
        "instance_id": _WARMUP_INSTANCE,
        "seed": _WARMUP_SEED,
        "stop": f"MaxRuntime({_WARMUP_RUNTIME_SECONDS:g})",
        "seconds": time.perf_counter() - started,
        "scope": "untimed burn-in; discarded (no row, no probe, no result kept)",
        "pid": os.getpid(),
    }


def _solve(state: dict[str, Any], instance_id: int, seed: int, stop: Any) -> dict[str, Any]:
    """Build + solve one (instance, seed) through this worker's mapping path."""
    payload = state["payload"]
    inst: CVRPInstance = state["insts"][instance_id]
    capacity_source = payload["capacity_source"]
    distance = payload["distance"]
    if capacity_source == _CAPACITY_SOURCE and distance == "scaled":
        # The default mapping is computed inside solve_instance's build clock.
        return solve_instance(
            state["pyvrp"], inst,
            capacity=int(payload["capacity"]), scale=int(payload["scale"]),
            seed=seed, stop=stop)
    mapping = instance_mapping(
        state["panel"], instance_id, capacity_source=capacity_source,
        distance=distance, scale=int(payload["scale"]),
        capacity=payload.get("capacity"))
    return solve_instance(
        state["pyvrp"], inst, capacity=int(mapping["capacity"]),
        scale=int(payload["scale"]), seed=seed, stop=stop, mapping=mapping,
        capacity_source=capacity_source, distance=distance)


def _worker_init(payload: dict[str, Any]) -> None:
    _WORKER.clear()
    _WORKER.update(_worker_setup(payload))


def _run_unit(state: dict[str, Any], unit: tuple[int, int, int]) -> dict[str, Any]:
    """Probe, then build + solve one (instance, seed); return the full row."""
    dispatch_index, instance_id, seed = unit
    payload = state["payload"]
    inst: CVRPInstance = state["insts"][instance_id]
    limit = float(payload["time_limits"][str(instance_id)])
    started_utc = utc_now()
    # The panel is loaded CPU-resident, so the probe runs on the instance itself.
    host_calibration = host_calibration_probe(inst, state["probe_cfg"])
    science = _solve(state, instance_id, seed, state["stop"].MaxRuntime(limit))
    finished_utc = utc_now()
    science["solve"].update({
        "stop": "MaxRuntime",
        "time_limit_seconds": limit,
        "overrun": science["solve"]["pyvrp_runtime_seconds"]
        > _OVERRUN_FACTOR * limit,
        "overrun_rule": f"pyvrp_runtime_seconds > {_OVERRUN_FACTOR} x time_limit",
    })
    row: dict[str, Any] = {
        "row_id": _row_id(payload["identity"], instance_id, seed),
        "kind": "hgs_reference",
        "instance_id": instance_id,
        "seed": seed,
        "time_limit_seconds": limit,
        "host_calibration": host_calibration,
        **science,
        "execution": {
            "node_id": state["node_id"],
            "node_class": payload["execution_pin"]["node_class"],
            "fanout_width": payload["execution_pin"]["fanout_width"],
            "thread_pins": payload["execution_pin"]["thread_pins"],
            "dispatch": {
                "index": dispatch_index,
                "started_utc": started_utc,
                "finished_utc": finished_utc,
                "pid": os.getpid(),
            },
        },
        "limit_source": dict(payload["limit_source"]),
    }
    if "warmup" in state:
        row["execution"]["warmup"] = dict(state["warmup"])
    return row


def _pool_run_unit(unit: tuple[int, int, int]) -> dict[str, Any]:
    return _run_unit(_WORKER, unit)


def _diagnostics(output: dict[str, Any]) -> dict[str, Any]:
    rows = output["rows"]
    iterations = [int(row["solve"]["num_iterations"]) for row in rows]
    costs = [float(row["result"]["cost"]) for row in rows]
    recost = [
        abs(float(row["result"]["cost_minus_pyvrp_scaled"])) for row in rows
        if row["result"]["cost_minus_pyvrp_scaled"] is not None]
    probe = [float(row["host_calibration"]["seconds"]) for row in rows]
    overlaps = sum(
        1 for row in rows
        if float(row["host_calibration"]["finished_mark"])
        > float(row["solve"]["clock_marks"]["solve_started"]))
    probe_median = statistics.median(probe) if probe else 0.0
    nodes = sorted({str(row["execution"]["node_id"]["node"]) for row in rows})
    return {
        "scope": "descriptive only",
        "rows": len(rows),
        "cost": {
            "mean": sum(costs) / len(costs) if costs else 0.0,
            "median": statistics.median(costs) if costs else 0.0,
        },
        "iterations": {
            "median": statistics.median(iterations) if iterations else 0,
            "min": min(iterations) if iterations else 0,
            "max": max(iterations) if iterations else 0,
        },
        "overrun_rows": sum(bool(row["solve"]["overrun"]) for row in rows),
        "pyvrp_infeasible_rows": sum(
            not row["result"]["pyvrp_feasible"] for row in rows),
        "coverage_failures": sum(
            not row["feasibility"]["coverage_ok"] for row in rows),
        "int_infeasible_routes": sum(
            int(row["feasibility"]["int_infeasible_routes"]) for row in rows),
        "all_routes_int_feasible": all(
            row["feasibility"]["all_routes_int_feasible"]
            and row["feasibility"]["coverage_ok"] for row in rows),
        "float_rule_rejected_routes": sum(
            int(row["feasibility"]["float_rule_rejected_routes"]) for row in rows),
        "routes_total": sum(int(row["feasibility"]["routes"]) for row in rows),
        "float_rule_note": (
            "descriptive count: PyVRP routes the learned repair decoder's float64 "
            "capacity rule would reject (not the solver's classical-repair rule)"),
        "max_demand_residual": max(
            (float(row["model"]["max_demand_residual"]) for row in rows),
            default=0.0),
        "recost_max_abs_diff": max(recost, default=0.0),
        "host_calibration_seconds_median": probe_median,
        "probe_clock_exclusion": {
            "rows_checked": len(rows),
            "overlapping_rows": overlaps,
            "holds": overlaps == 0,
        },
        "node_ids": nodes,
        "single_node": len(nodes) <= 1,
        **({"official_cost_int_mean": sum(
                int(row["result"]["official_cost_int"]) for row in rows) / len(rows)}
           if rows and "official_cost_int" in rows[0]["result"] else {}),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nralns hgs",
        description=(
            "HGS reference (Section 5.8, Table 11): every panel instance is solved with PyVRP "
            "0.12.2's hybrid genetic search under the equal-time limit T(n) our solver runs at "
            "(MaxRuntime(T), T from an equal-time limit record), once per --seeds entry, one row "
            "each. Distances and demands are mapped to the integers PyVRP needs (--distance, "
            "--scale, --capacity-source), and the decoded routes are costed in the panel's own "
            "metric. The limit record's CPU model must match this machine's unless "
            "--allow-pin-mismatch is given. Needs the optional `hgs` extra."))
    parser.add_argument("--panel-path", required=True,
                        help="panel JSON (nralns panel uniform / import / xml100 / x)")
    parser.add_argument(
        "--panel-size", type=int, default=None,
        help="panel prefix to solve (default: the whole panel)")
    parser.add_argument(
        "--limit-record", required=True, metavar="JSON",
        help=(
            "the equal_time_limit_record_v1 document. Refused: wrong kind, missing "
            "key, non-final key status, a panel (prefix) its keys[KEY].serves does "
            "not cover, and a cpu_model differing from the record's execution_pin"))
    parser.add_argument(
        "--limit-key", required=True, metavar="KEY",
        help="the record key whose T_seconds is the time limit")
    parser.add_argument(
        "--seeds", type=int, nargs="+", required=True,
        help="PyVRP solve seeds (one row per instance x seed)")
    parser.add_argument(
        "--workers", type=int, default=1,
        help=(
            "single-threaded solver processes (spawned; OMP_NUM_THREADS=1, torch "
            "pools pinned to 1). 1 = in-process serial (default: %(default)s)"))
    parser.add_argument(
        "--scale", type=int, default=None,
        help=(
            "DISTANCE scale: integer edge = round(distance x scale), locations "
            "round(coord x scale). Required with --distance scaled; not used by "
            "--distance official (omit it or pass 1)"))
    parser.add_argument(
        "--capacity-source", choices=_CAPACITY_SOURCES, default=_CAPACITY_SOURCE,
        help=(
            "default_capacity (Q(n) of Eq. (17), for the uniform panels) or "
            "panel-instance (Q_j and integer demands from each instance's cvrplib "
            "block, for the benchmark panels; mixed-n panels accepted) (default: "
            "%(default)s)"))
    parser.add_argument(
        "--distance", choices=_DISTANCE_MODES, default="scaled",
        help=(
            "scaled (round(distance x --scale)) or official (the VRPLIB EUC_2D nint "
            "matrix of the cvrplib block's original integer coordinates) (default: "
            "%(default)s)"))
    parser.add_argument("--out", required=True, help="result JSON path")
    parser.add_argument(
        "--resume", action="store_true",
        help="resume a matching incomplete output document at row granularity")
    parser.add_argument(
        ALLOW_PIN_MISMATCH_FLAG, action="store_true",
        help=(
            "run even if this machine's CPU model differs from the limit record's; "
            "the mismatch is printed and recorded in "
            "invocation.pin_comparison.compared. Also lets --resume continue a document "
            "on another machine. Without it such a run is refused: a time limit is only "
            "meaningful on the machine class it was measured on"))
    return parser


def _output_document(invocation: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": _ARTIFACT_KIND,
        "complete": False,
        "execution_complete": False,
        "invocation_sha256": json_digest(invocation),
        "invocation": invocation,
        "scientific_scope": (
            "raw per-(instance, seed) PyVRP rows at MaxRuntime(T_j): a descriptive "
            "external reference. Timing is hardware-conditional "
            "(invocation.execution_pin)"),
        "rows": [],
        "execution_history": [],
        "diagnostics": None,
    }


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    official = args.distance == "official"
    if official:
        if args.scale not in (None, 1):
            parser.error(
                "--distance official uses the integer VRPLIB EUC_2D metric of the "
                "original coordinates; --scale does not apply (omit it or pass 1)")
        args.scale = 1
    if args.scale is None:
        parser.error("--scale is required with --distance scaled")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.scale <= 0:
        parser.error("--scale must be positive")
    capacity_source: str = args.capacity_source
    default_mapping = capacity_source == _CAPACITY_SOURCE and not official
    seeds = tuple(dict.fromkeys(int(s) for s in args.seeds))

    # Workers inherit the environment at spawn; set before any pool exists.
    os.environ["OMP_NUM_THREADS"] = "1"
    pin_process_threads()
    pyvrp, _stop = _import_pyvrp()

    panel = load_panel(args.panel_path, device="cpu")
    selected_size = panel.size if args.panel_size is None else int(args.panel_size)
    if not 0 < selected_size <= panel.size:
        parser.error(f"--panel-size must be in [1, {panel.size}]")
    n_customers = {inst.n_nodes for inst in panel.instances[:selected_size]}
    capacities: list[int] | None = None
    if capacity_source == _CAPACITY_SOURCE:
        if len(n_customers) != 1:
            parser.error(f"panel mixes instance sizes {sorted(n_customers)}")
        n = n_customers.pop()
    try:
        if capacity_source == _CAPACITY_SOURCE:
            capacity: int | None = resolve_capacity(n, panel.distribution.get("capacity"))
        else:
            capacity = None
        execution_pin = measure_execution_pin(int(args.workers))
        record, record_fp, record_entry, limit_source = load_limit_record(
            args.limit_record, key=str(args.limit_key),
            panel_content_sha256=panel.content_sha256,
            selected_size=selected_size)
        record_pin, cpu_field = _check_record_cpu_model(
            record, cpu_model=(execution_pin["node_class"] or {}).get("cpu_model"),
            source=str(args.limit_record), allow_mismatch=args.allow_pin_mismatch)
        limits = _record_time_limits(
            record, record_fp, record_entry, limit_source,
            path=str(Path(args.limit_record).expanduser()),
            selected_size=selected_size)
        # Refuse a non-exact demand panel BEFORE any row, not on row 1.
        if default_mapping:
            assert capacity is not None
            max_residual = max(
                integer_demands(inst, capacity)[1]
                for inst in panel.instances[:selected_size])
        else:
            mappings = [
                instance_mapping(panel, j, capacity_source=capacity_source,
                                 distance=args.distance, scale=int(args.scale),
                                 capacity=capacity)
                for j in range(selected_size)]
            max_residual = max(float(m["max_residual"]) for m in mappings)
            capacities = [int(m["capacity"]) for m in mappings]
            del mappings
    except ValueError as exc:
        raise Refusal(str(exc)) from exc

    invocation: dict[str, Any] = {
        "version": 1,
        "panel": panel.reference(selected_size=selected_size),
        "mapping": {
            "capacity": capacity,
            "capacity_source": capacity_source,
            "panel_distribution_capacity": panel.distribution.get("capacity"),
            "demand_exactness_tolerance": DEMAND_EXACTNESS_TOL,
            "max_demand_residual": max_residual,
            "distance_scale": int(args.scale),
            "semantics": _MAPPING_SEMANTICS,
        },
        "time_limits": limits,
        "seeds": list(seeds),
        "workers": int(args.workers),
        "execution_pin": execution_pin,
        "pin_comparison": {
            "asserted": ["node_class.cpu_model"],
            "recorded": {
                f"{key}_equal": pin_field_matches(record_pin, execution_pin, key)
                for key in ("fanout_width", "thread_pins", "node_class")
            },
            "against": "limit record execution_pin",
            # Only under --allow-pin-mismatch: asserted field -> {record, here, match}.
            **({"compared": cpu_field} if args.allow_pin_mismatch else {}),
        },
        "pyvrp": _pyvrp_identity(pyvrp),
        "stop": "MaxRuntime(time_limit_seconds)",
        "overrun_factor": _OVERRUN_FACTOR,
        "float_rule_eps": _FLOAT_RULE_EPS,
        "dispatch_seed": _DISPATCH_SEED,
        "clock": _CLOCK_SEMANTICS,
        "torch": torch.__version__,
        "limit_record_execution_pin": record_pin,
        "limit_source": dict(limit_source),
        "warmup_solves": {
            "solves": _WARMUP_SOLVES,
            "per": "worker process",
            "instance_id": _WARMUP_INSTANCE,
            "seed": _WARMUP_SEED,
            "stop": f"MaxRuntime({_WARMUP_RUNTIME_SECONDS:g})",
            "scope": "untimed and discarded; no row is written",
        },
    }
    if not default_mapping:
        mapping_record = invocation["mapping"]
        mapping_record["distance"] = args.distance
        mapping_record["distance_semantics"] = _DISTANCE_SEMANTICS[args.distance]
        if capacity_source == "panel-instance":
            assert capacities is not None
            mapping_record["capacities"] = capacities
            mapping_record["semantics"] = (
                _MAPPING_SEMANTICS_PANEL_INSTANCE + "; " + _DISTANCE_SEMANTICS[args.distance])
        else:
            mapping_record["semantics"] = (
                _MAPPING_SEMANTICS.split("; distances")[0] + "; "
                + _DISTANCE_SEMANTICS[args.distance])
    out_path = Path(args.out).expanduser()
    try:
        output = open_output(
            out_path, _output_document(invocation), resume=args.resume,
            allow_pin_mismatch=args.allow_pin_mismatch)
    except (ValueError, FileExistsError) as exc:
        raise Refusal(str(exc)) from exc
    if output.get("execution_complete") is True:
        print(f"already execution-complete: {out_path}")
        return
    append_execution_history(output, allow_pin_mismatch=args.allow_pin_mismatch,
                             execution_pin=execution_pin)
    done = {row["row_id"] for row in output["rows"]}

    # The row identity (digested into every row_id of the released documents) keeps an
    # empty grant-table list: one limit record, no per-instance grant tables.
    identity: dict[str, Any] = {
        "panel_content_sha256": panel.content_sha256,
        "grant_table_sha256": [],
        "time_limit_rule": _TIME_LIMIT_RULE,
        "capacity": capacity,
        "distance_scale": int(args.scale),
        "pyvrp_version": PYVRP_VERSION,
        "limit_source": dict(limit_source),
        "warmup_solves": _WARMUP_SOLVES,
    }
    if not default_mapping:
        identity["capacity_source"] = capacity_source
        identity["distance"] = args.distance
        if capacities is not None:
            identity["capacities_sha256"] = json_digest(capacities)
    payload = {
        "panel_path": str(args.panel_path),
        "panel_content_sha256": panel.content_sha256,
        "selected_size": selected_size,
        "capacity": capacity,
        "capacity_source": capacity_source,
        "distance": args.distance,
        "scale": int(args.scale),
        "time_limits": {
            str(item["instance_id"]): item["time_limit_seconds"]
            for item in limits["per_instance"]},
        "identity": identity,
        "execution_pin": execution_pin,
        "limit_source": dict(limit_source),
        "warmup_solves": _WARMUP_SOLVES,
    }
    units_all = [(j, s) for j in range(selected_size) for s in seeds]
    dispatched = dispatch_order(units_all, dispatch_seed=_DISPATCH_SEED)
    units = [
        (index, j, s) for index, (j, s) in enumerate(dispatched)
        if _row_id(identity, j, s) not in done]
    q_text = capacity if capacities is None else f"per-instance {min(capacities)}..{max(capacities)}"
    print(
        f"HGS reference, PyVRP {PYVRP_VERSION} "
        f"({invocation['pyvrp']['solver_algorithm']}): panel {panel.panel_id} "
        f"{panel.content_sha256[:12]}, {selected_size} instances x {len(seeds)} "
        f"seeds, Q={q_text}, scale {args.scale}"
        f"{'' if default_mapping else f' ({capacity_source}, {args.distance} distances)'}, "
        f"limit record {args.limit_record} key {args.limit_key}, "
        f"T {limits['summary']['time_limit_seconds_median']:.3f}s, "
        f"workers {args.workers}; {len(units)} pending; output {out_path}",
        flush=True)

    def record_row(row: dict[str, Any]) -> None:
        if row["row_id"] in done:
            return
        output["rows"].append(row)
        done.add(row["row_id"])
        atomic_write_json(out_path, output)
        print(
            f"[hgs] instance {row['instance_id']} seed {row['seed']}: "
            f"{row['solve']['num_iterations']} iters in "
            f"{row['solve']['pyvrp_runtime_seconds']:.2f}s "
            f"(T {row['time_limit_seconds']:.2f}s), cost "
            f"{row['result']['cost']:.4f} ({len(output['rows'])} rows)",
            flush=True)

    if units and args.workers == 1:
        state = _worker_setup(payload)
        for unit in units:
            record_row(_run_unit(state, unit))
    elif units:
        ctx = torch.multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
                max_workers=int(args.workers), mp_context=ctx,
                initializer=_worker_init, initargs=(payload,)) as pool:
            futures = [pool.submit(_pool_run_unit, unit) for unit in units]
            for future in as_completed(futures):
                record_row(future.result())

    order = {s: i for i, s in enumerate(seeds)}
    output["rows"].sort(key=lambda row: (int(row["instance_id"]), order[row["seed"]]))
    if len(output["rows"]) != len(units_all):
        atomic_write_json(out_path, output)
        raise RuntimeError(
            f"HGS reference incomplete: {len(output['rows'])}/{len(units_all)} rows")
    output["diagnostics"] = _diagnostics(output)
    output["execution_complete"] = True
    output["complete"] = True
    atomic_write_json(out_path, output)
    diagnostics = output["diagnostics"]
    print(
        f"execution complete: {len(output['rows'])} rows; mean cost "
        f"{diagnostics['cost']['mean']:.4f}; median iterations "
        f"{diagnostics['iterations']['median']}; overrun rows "
        f"{diagnostics['overrun_rows']}; int-infeasible routes "
        f"{diagnostics['int_infeasible_routes']}; routes rejected by the learned "
        f"repair rule {diagnostics['float_rule_rejected_routes']}/"
        f"{diagnostics['routes_total']}; single_node="
        f"{diagnostics['single_node']}; {out_path}")
