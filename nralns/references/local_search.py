"""PyVRP local-search polish of ``nralns evaluate --dump-best-routes`` solutions.

Applies one PyVRP 0.12.2 ``LocalSearch`` call to every dumped final solution (ours and
the baselines' alike) and keeps the result only if it is feasible and strictly
cheaper. Example::

    nralns polish --panel-path panels/V_100.json \\
        --dump routes_solver_s41.jsonl --budgets 500 1000 2000 --scale 1000000 --workers 14 \\
        --out local_search_solver_s41.jsonl

Per dump record (row, budget, instance, reading)
-----------------------------------------------
1. The record's ``panel`` digest must equal the loaded panel's; its routes must cover
   customers 1..n exactly once and be integer-feasible.
2. ``ProblemData`` = ``hgs.build_model(...).data()`` under the
   ``default_capacity`` / scaled-distance mapping of :mod:`nralns.references.hgs`
   (built once per instance and process, with the granular neighbourhood).
3. ``pyvrp.Solution(data, routes)``: LOCAL ids are PyVRP location indices (the single
   depot is location 0, clients 1..n in order -- asserted by decoding it back).
4. ``LocalSearch(data, RandomNumberGenerator(seed=0), compute_neighbours(data,
   NeighbourhoodParams(**NEIGHBOURHOOD)))`` -- a fresh search object per record, so a
   polish is independent of record order, worker and resume -- with PyVRP's default
   operators (``NODE_OPERATORS`` / ``ROUTE_OPERATORS`` filtered by ``supports(data)``,
   as ``pyvrp.solve`` adds them), and ONE ``ls(solution, cost_evaluator)`` call
   (search + intensify until no improvement: a local optimum of the penalised cost).
5. ``CostEvaluator([P], 0, 0)`` with ``P = LOAD_PENALTY_FACTOR x`` the largest
   integer edge; the int64 headroom of the worst penalised cost is asserted below
   ``2**62`` before any search.
6. Acceptance: the polished routes replace the original iff (a) every route is
   integer-feasible (``sum demand_int <= Q``), (b) every route is feasible under the
   classical-repair float32 load rule (:func:`classical_rule_feasible`) and (c) the
   float ``CVRPInstance.solution_cost`` is STRICTLY lower; otherwise the original is
   kept and the reason counted (``int_infeasible`` / ``classical_rule_infeasible`` /
   ``not_improved``).
7. ``t_pol_seconds`` (search object + Solution + ls() + decode + acceptance) and
   ``t_ls_seconds`` (the ls() call alone) are recorded per record; the per-instance
   build is reported once per instance and process as ``t_instance_build_seconds``,
   with ``instance_build_amortized`` true on every later record that reused it.

Output: JSONL -- a header line (``kind: ls_polish_header``, the invocation and its
digest) then one line per polished record, rewritten in dump order at completion,
plus ``<out>.summary.json``. ``--resume`` continues a header-matching partial output
at record granularity (a half-written last line is dropped and redone).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import torch

from ..cli import Refusal
from ..evaluation.execution import json_digest, sha256_file
from ..instance import CVRPInstance
from ..panels.format import Panel, load_panel
from ..search.operators import _insertion_costs, _route_loads
from .hgs import (
    PYVRP_VERSION,
    _import_pyvrp,
    _pyvrp_identity,
    build_model,
    instance_mapping,
    resolve_capacity,
)

_KIND = "ls_polish_v1"
#: Load penalty per unit of excess load = this factor x the largest integer edge.
LOAD_PENALTY_FACTOR = 100
#: PyVRP 0.12.2 ``NeighbourhoodParams`` defaults, pinned explicitly (and recorded).
NEIGHBOURHOOD: dict[str, Any] = {
    "weight_wait_time": 0.2,
    "weight_time_warp": 1.0,
    "num_neighbours": 40,
    "symmetric_proximity": True,
    "symmetric_neighbours": False,
}
_LS_SEED = 0
_INT64_HEADROOM = 2 ** 62
_REASONS = ("accepted", "not_improved", "int_infeasible", "classical_rule_infeasible")


def _record_key(rec: dict[str, Any]) -> tuple[str, int, int, int]:
    return (str(rec["row"]), int(rec["budget"]), int(rec["instance"]), int(rec["reading"]))


def classical_rule_feasible(inst: CVRPInstance, route: list[int]) -> bool:
    """Is ``route`` producible by the executed classical-repair load check?

    True iff some customer ``x`` of the route can be inserted (finite cost at a slot of
    that route) into the rest of the route by ``search/operators._insertion_costs`` --
    the construction ``nralns.panels.cvrplib.reach`` applies to a reference
    solution. A non-full integer route always passes; the check bites on exactly-full
    routes whose float32 ratio sum rounds above 1.
    """
    for x in route:
        rest = [c for c in route if c != x]
        cost, slots = _insertion_costs(inst, [rest], _route_loads(inst, [rest]), [x])
        if any(math.isfinite(float(cost[p, 0])) for p, (rid, _) in enumerate(slots)
               if rid == 0):
            return True
    return not route


def _check_cover(routes: list[list[int]], n: int, label: str) -> None:
    visited = sorted(c for r in routes for c in r)
    if visited != list(range(1, n + 1)):
        raise RuntimeError(f"{label}: routes do not cover customers 1..{n} exactly once")


# ---------------------------------------------------------------------------
# Worker state: one code path for serial runs and every pool worker.
# ---------------------------------------------------------------------------
_WORKER: dict[str, Any] = {}


def _worker_setup(payload: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    pyvrp, _stop = _import_pyvrp()
    search = __import__("pyvrp.search", fromlist=["LocalSearch"])
    panel = load_panel(payload["panel_path"], device="cpu")
    if panel.content_sha256 != payload["panel_content_sha256"]:
        raise RuntimeError("worker loaded a different panel than the parent")
    return {"pyvrp": pyvrp, "search": search, "panel": panel, "payload": payload,
            "instances": {}}


def _worker_init(payload: dict[str, Any]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    _WORKER.clear()
    _WORKER.update(_worker_setup(payload))


def _instance_state(state: dict[str, Any], j: int) -> tuple[dict[str, Any], bool]:
    """(the instance's model state, whether it was already built in this process)."""
    cache = state["instances"]
    if j in cache:
        return cache[j], True
    payload, panel = state["payload"], state["panel"]
    pyvrp, search = state["pyvrp"], state["search"]
    started = time.perf_counter()
    inst = panel.instances[j]
    capacity = resolve_capacity(inst.n_nodes, panel.distribution.get("capacity"))
    mapping = instance_mapping(
        panel, j, capacity_source="default_capacity", distance="scaled",
        scale=int(payload["scale"]), capacity=capacity)
    model = build_model(pyvrp, inst, capacity=int(mapping["capacity"]),
                        demands=mapping["demands"], distances=mapping["distances"],
                        coords=mapping["coords"])
    data = model.data()
    neighbours = search.compute_neighbours(data, search.NeighbourhoodParams(**NEIGHBOURHOOD))
    max_edge = max(max(row) for row in mapping["distances"])
    penalty = LOAD_PENALTY_FACTOR * max_edge
    bound = 2 * inst.n_nodes * max_edge + penalty * sum(mapping["demands"])
    if not bound < _INT64_HEADROOM:
        raise RuntimeError(
            f"int64 headroom: worst penalised cost bound {bound} >= 2**62 on instance "
            f"{j} (max edge {max_edge}, penalty {penalty}); lower --scale")
    entry = {
        "inst": inst, "data": data, "neighbours": neighbours,
        "capacity": int(mapping["capacity"]), "demands": mapping["demands"],
        "max_edge": int(max_edge), "load_penalty": int(penalty),
        "penalised_cost_bound": int(bound),
        "build_seconds": time.perf_counter() - started,
    }
    cache[j] = entry
    return entry, False


def polish_record(state: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    """Polish one dump record; returns the result row (no record-order state)."""
    pyvrp, search = state["pyvrp"], state["search"]
    panel: Panel = state["panel"]
    if rec.get("panel") != panel.content_sha256:
        raise RuntimeError(
            f"dump record {_record_key(rec)} is for panel {rec.get('panel')!r}, not "
            f"{panel.content_sha256!r}")
    j = int(rec["instance"])
    entry, amortized = _instance_state(state, j)
    inst: CVRPInstance = entry["inst"]
    capacity, demands = entry["capacity"], entry["demands"]
    original = [[int(c) for c in r] for r in rec["routes"] if r]
    label = f"record {_record_key(rec)}"
    _check_cover(original, inst.n_nodes, label)
    if any(sum(demands[c - 1] for c in r) > capacity for r in original):
        raise RuntimeError(f"{label}: the dumped solution is not integer-feasible")

    t0 = time.perf_counter()
    data = entry["data"]
    ls = search.LocalSearch(data, pyvrp.RandomNumberGenerator(seed=_LS_SEED),
                            entry["neighbours"])
    node_ops = [op.__name__ for op in search.NODE_OPERATORS if op.supports(data)]
    route_ops = [op.__name__ for op in search.ROUTE_OPERATORS if op.supports(data)]
    for op in search.NODE_OPERATORS:
        if op.supports(data):
            ls.add_node_operator(op(data))
    for op in search.ROUTE_OPERATORS:
        if op.supports(data):
            ls.add_route_operator(op(data))
    evaluator = pyvrp.CostEvaluator([entry["load_penalty"]], 0, 0)
    solution = pyvrp.Solution(data, original)
    decoded_in = [[int(v) for v in r.visits()] for r in solution.routes()]
    if decoded_in != original:
        raise RuntimeError(f"{label}: Solution(data, routes) does not round-trip the "
                           "LOCAL ids (location-index decode broken)")
    t_ls0 = time.perf_counter()
    polished_sol = ls(solution, evaluator)
    t_ls = time.perf_counter() - t_ls0
    polished = [[int(v) for v in r.visits()] for r in polished_sol.routes()]
    polished = [r for r in polished if r]
    _check_cover(polished, inst.n_nodes, f"{label} (polished)")
    cost_before = float(inst.solution_cost(original))
    cost_after = float(inst.solution_cost(polished))
    int_ok = all(sum(demands[c - 1] for c in r) <= capacity for r in polished)
    rule_ok = int_ok and all(classical_rule_feasible(inst, r) for r in polished)
    if not int_ok:
        reason = "int_infeasible"
    elif not rule_ok:
        reason = "classical_rule_infeasible"
    elif not cost_after < cost_before:
        reason = "not_improved"
    else:
        reason = "accepted"
    accepted = reason == "accepted"
    final = polished if accepted else original
    t_pol = time.perf_counter() - t0
    return {
        "row": rec["row"], "budget": int(rec["budget"]), "instance": j,
        "reading": int(rec["reading"]), "seed": rec.get("seed"),
        "cost_record": float(rec["cost"]),
        "cost_before": cost_before,
        "cost_polished": cost_after,
        "cost_final": cost_after if accepted else cost_before,
        "gain": (cost_after - cost_before) if accepted else 0.0,
        "accepted": accepted, "reason": reason,
        "pyvrp_penalised_before": int(evaluator.penalised_cost(solution)),
        "pyvrp_penalised_after": int(evaluator.penalised_cost(polished_sol)),
        "routes_final": final,
        "routes_polished": polished,
        "t_pol_seconds": t_pol, "t_ls_seconds": t_ls,
        "t_instance_build_seconds": entry["build_seconds"],
        "instance_build_amortized": amortized,
        "ls": {"node_operators": node_ops, "route_operators": route_ops,
               "load_penalty": entry["load_penalty"], "max_edge": entry["max_edge"],
               "penalised_cost_bound": entry["penalised_cost_bound"]},
    }


def _pool_polish(rec: dict[str, Any]) -> dict[str, Any]:
    return polish_record(_WORKER, rec)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nralns polish",
        description=(
            "Local-search polish of dumped best solutions (Section 5.8): one PyVRP 0.12.2 local "
            "search, with PyVRP's default operators, is applied to every final solution that "
            "`nralns evaluate --dump-best-routes` recorded, ours and the baselines' alike. The "
            "polished routes are kept only if they are feasible and strictly cheaper; otherwise the "
            "original solution is kept and the reason counted. Writes one JSONL record per dumped "
            "solution. Needs the optional `hgs` extra."))
    parser.add_argument("--panel-path", required=True,
                        help="the panel the dump was evaluated on (its digest must match the dump's)")
    parser.add_argument("--dump", required=True, help="nralns evaluate --dump-best-routes JSONL")
    parser.add_argument("--budgets", type=int, nargs="+", default=None,
                        help="polish only these budget marks (default: every mark)")
    parser.add_argument("--scale", type=int, required=True,
                        help="distance scale: integer edge = round(distance x scale)")
    parser.add_argument("--workers", type=int, default=1,
                        help="single-threaded spawned worker processes (1 = serial; default: "
                             "%(default)s); the polished routes do not depend on it")
    parser.add_argument("--out", required=True, help="output JSONL path")
    parser.add_argument("--resume", action="store_true",
                        help="continue a header-matching partial output")
    return parser


def _load_records(path: str, budgets: list[int] | None) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
    keep = [r for r in records if budgets is None or int(r["budget"]) in budgets]
    keys = [_record_key(r) for r in keep]
    if len(set(keys)) != len(keys):
        raise Refusal("duplicate (row, budget, instance, reading) records in the dump")
    return keep


def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_row: dict[str, dict[str, Any]] = {}
    for res in results:
        group = by_row.setdefault(f"{res['row']}@{res['budget']}", {
            "records": 0, **{k: 0 for k in _REASONS}, "gain_sum": 0.0,
            "cost_before_sum": 0.0, "cost_final_sum": 0.0, "t_pol_sum": 0.0})
        group["records"] += 1
        group[res["reason"]] += 1
        group["gain_sum"] += res["gain"]
        group["cost_before_sum"] += res["cost_before"]
        group["cost_final_sum"] += res["cost_final"]
        group["t_pol_sum"] += res["t_pol_seconds"]
    for group in by_row.values():
        k = group["records"]
        group["cost_before_mean"] = group["cost_before_sum"] / k
        group["cost_final_mean"] = group["cost_final_sum"] / k
        group["t_pol_mean_seconds"] = group["t_pol_sum"] / k
    t_pol = [r["t_pol_seconds"] for r in results]
    return {
        "records": len(results),
        "reasons": {k: sum(r["reason"] == k for r in results) for k in _REASONS},
        "by_row_budget": by_row,
        "t_pol_seconds": {"median": statistics.median(t_pol) if t_pol else 0.0,
                          "mean": sum(t_pol) / len(t_pol) if t_pol else 0.0,
                          "max": max(t_pol, default=0.0)},
        "scope": "descriptive per-record polish results; the reader computes every token",
    }


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.workers < 1 or args.scale <= 0:
        parser.error("--workers and --scale must be positive")
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    pyvrp, _stop = _import_pyvrp()
    panel = load_panel(args.panel_path, device="cpu")
    records = _load_records(args.dump, args.budgets)
    invocation = {
        "kind": _KIND,
        "panel": panel.reference(),
        "dump": {"path": str(Path(args.dump).expanduser()),
                 "sha256": sha256_file(args.dump)},
        "budgets": args.budgets,
        "mapping": {"capacity_source": "default_capacity", "distance": "scaled",
                    "scale": int(args.scale)},
        "local_search": {
            "class": "pyvrp.search.LocalSearch", "calls": 1,
            "rng": f"RandomNumberGenerator(seed={_LS_SEED}), fresh per record",
            "neighbourhood": dict(NEIGHBOURHOOD),
            "operators": "pyvrp.search.NODE_OPERATORS / ROUTE_OPERATORS filtered by "
                         "supports(data), as pyvrp.solve adds them",
            "cost_evaluator": f"CostEvaluator([{LOAD_PENALTY_FACTOR} x max integer "
                              "edge], tw_penalty=0, dist_penalty=0)",
        },
        # Recorded text, covered by invocation_sha256 of the released polish outputs: it stays
        # byte-identical (helpers/classical._insertion_costs is search/operators._insertion_costs).
        "acceptance": ("int-feasible (sum demand_int <= Q per route) AND every route "
                       "feasible under the executed classical-repair float32 load rule "
                       "(helpers/classical._insertion_costs; some customer insertable "
                       "last) AND float CVRPInstance.solution_cost strictly lower; "
                       "else keep the original"),
        "pyvrp": _pyvrp_identity(pyvrp),
        "torch": torch.__version__,
    }
    header = {"kind": "ls_polish_header", "invocation": invocation,
              "invocation_sha256": json_digest(invocation)}
    out = Path(args.out).expanduser()
    done: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    if out.exists():
        if not args.resume:
            raise Refusal(f"{out} exists; pass --resume to continue it")
        raw_lines = [line for line in out.read_text().splitlines() if line]
        lines: list[dict[str, Any]] = []
        for k, line in enumerate(raw_lines):
            try:
                lines.append(json.loads(line))
            except json.JSONDecodeError:
                if k != len(raw_lines) - 1:
                    raise Refusal(f"{out}: corrupt line {k + 1} (not the last)")
                # A half-written last line (killed mid-append): drop it and rewrite
                # the file from the complete lines so the appends below stay valid.
                print(f"resume: dropping a truncated last line of {out}", flush=True)
                out.write_text("".join(x + "\n" for x in raw_lines[:-1]))
        if not lines or lines[0].get("invocation_sha256") != header["invocation_sha256"]:
            raise Refusal(f"{out}: header does not match this invocation")
        done = {_record_key(r): r for r in lines[1:]}
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(header) + "\n")
    pending = [r for r in records if _record_key(r) not in done]
    print(f"ls_polish PyVRP {PYVRP_VERSION}: panel {panel.panel_id} "
          f"{panel.content_sha256[:12]}, {len(records)} records ({len(pending)} pending), "
          f"scale {args.scale}, workers "
          f"{args.workers}; output {out}", flush=True)
    payload = {"panel_path": str(args.panel_path),
               "panel_content_sha256": panel.content_sha256,
               "scale": int(args.scale)}

    with out.open("a") as handle:
        def record(res: dict[str, Any]) -> None:
            done[_record_key(res)] = res
            handle.write(json.dumps(res) + "\n")
            handle.flush()

        if pending and args.workers == 1:
            state = _worker_setup(payload)
            for rec in pending:
                record(polish_record(state, rec))
        elif pending:
            ctx = torch.multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx,
                                     initializer=_worker_init, initargs=(payload,)) as pool:
                futures = [pool.submit(_pool_polish, rec) for rec in pending]
                for fut in as_completed(futures):
                    record(fut.result())
    ordered = [done[_record_key(r)] for r in records]
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text("".join(json.dumps(x) + "\n" for x in [header, *ordered]))
    tmp.replace(out)
    summary = {**header, "summary": _summary(ordered)}
    Path(str(out) + ".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"polished {len(ordered)} records: {summary['summary']['reasons']}; "
          f"t_pol median {summary['summary']['t_pol_seconds']['median']:.4f}s; {out}")
