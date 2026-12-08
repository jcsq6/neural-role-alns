"""Learned versus classical repair (Section 5.9.2): each training run's pretraining repair head spliced onto its final
solver (``nralns splice-repair``), evaluated on T^100 like the final solver.

Costs (equal iterations; b2000, with b150 / b500 as context), per training run D / SE / t / P, range, mean +- SD:
  (i)   R(solver with learned repair, final solver): evaluation cell ``classical_slot_related_lr`` on the splice vs
        the final solver's ``classical_slot_related``;
  (ii)  R(classical destroy with learned repair, classical portfolio): cell ``classical_destroy`` on the splice vs
        ``classical_both`` (one classical row shared by all six runs, so the six comparisons share their comparator);
  plus both against regret-2 at b2000.
Per-iteration time: ``nralns equal-time`` on C^100[0:64] (panel id CAL204_100), one reading, 2,000 iterations,
``--fresh-instance``: per cell and run, ms per iteration = mean over rows of 1000 (elapsed - setup) / iterations,
latency p50 / max; per cell the six-run mean +- SD; the ratios learned / classical repair.

Docs under --data-root, ``learned_repair/``: ``solver_s<d>.json`` (rows ``classical_slot_related_lr``),
``classical_destroy_s<d>.json``, and ``timing/<cell>_s<d>.json`` for the cells ``solver`` (``nralns equal-time --cell
LDxCR``), ``solver_learned_repair`` (--cell LDxLR), ``classical_destroy_learned_repair`` (--cell CDxLR) and
``classical`` (--arm classical, mix pool, iteration-budget anneal with a 2,000-iteration ceiling); the deployed role
temperatures on the solver cells. The comparators are ``equal_iterations/T100/solver_s<d>.json`` and
``equal_iterations/T100/classical.json``. The ``learned_repair/`` docs are not part of the shipped result data (the paper's values are in
``reads/learned_repair.txt`` and ``reads/learned_repair_timing.txt``); produce them with ``nralns evaluate`` /
``nralns equal-time`` on the spliced checkpoints.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st

from ...cli import Refusal
from ..common import PORTFOLIO, REGRET2, SEEDS, require_inputs
from ..stats import pct
from . import ablation_core as C
from . import ablation_names as N

BUDGET = 2000
# timing cell -> (contrast, equal-time arm, equal-time --cell value)
CELLS = {
    "solver": ("(i)", "learned", "LDxCR"),
    "solver_learned_repair": ("(i)", "learned", "LDxLR"),
    "classical_destroy_learned_repair": ("(ii)", "learned", "CDxLR"),
    "classical": ("(ii)", "classical", "LDxCR"),
}
_W = max(map(len, CELLS))
RATIOS = [("(i)", "solver_learned_repair", "solver"), ("(ii)", "classical_destroy_learned_repair", "classical")]


def timing_rows(path, tag):
    """One timing doc's rows [(instance, elapsed, setup, iterations, ceiling_hit, over_run, node)], instance order;
    the per-iteration time divides by 2,000, so every learned row must have completed them."""
    doc = json.load(open(path))
    _read, arm, cell = CELLS[tag]
    inv = doc.get("invocation") or {}
    bad = []
    if doc.get("kind") != "equal_time_eval_v1" or doc.get("arm") != arm or inv.get("cell") != cell:
        bad.append(f"kind/arm/cell {doc.get('kind')}/{doc.get('arm')}/{inv.get('cell')} != "
                   f"equal_time_eval_v1/{arm}/{cell}")
    if doc.get("complete") is not True or doc.get("execution_complete") is not True:
        bad.append("the run is not complete")
    if inv.get("budget") != BUDGET or inv.get("fresh_instance") is not True:
        bad.append(f"budget {inv.get('budget')} / fresh_instance {inv.get('fresh_instance')} != {BUDGET} / True")
    recs, short = [], []
    for r in sorted(doc.get("rows") or [], key=lambda x: (int(x["instance_id"]), int(x["reading_seed"]))):
        s = r.get("solve") or {}
        e, su, k = s.get("elapsed_seconds"), s.get("setup_seconds"), s.get("iterations_counted")
        rid = (r.get("instance_id"), r.get("reading_seed"))
        if not (isinstance(e, (int, float)) and isinstance(su, (int, float)) and isinstance(k, int)
                and math.isfinite(e) and math.isfinite(su) and 0 <= su <= e and 1 <= k <= BUDGET):
            bad.append(f"row {rid}: solve elapsed {e} / setup {su} / iterations_counted {k} malformed")
            break
        if arm == "learned" and k != BUDGET:
            short.append((rid, k))
        recs.append((int(r["instance_id"]), float(e), float(su), k, bool(s.get("iteration_ceiling_hit")),
                     bool(s.get("over_run")), str(((r.get("execution") or {}).get("node_id") or {}).get("node"))))
    if short:
        bad.append(f"iterations_counted != {BUDGET} on {len(short)}/{len(recs)} learned rows (first {short[0][0]}: "
                   f"{short[0][1]})")
    if not recs:
        bad.append("no rows")
    if bad:
        raise Refusal(f"{path}: " + "; ".join(bad))
    nc = (inv.get("execution_pin") or {}).get("node_class") or {}
    return recs, nc


def _cell_stats(recs):
    el = [x[1] for x in recs]
    return dict(n=len(recs), ms=st.fmean(1000.0 * (x[1] - x[2]) / x[3] for x in recs), p50=pct(el, 50), max=max(el),
                iters=[x[3] for x in recs], nodes=sorted({x[6] for x in recs}), elapsed=el,
                ceil=sum(x[4] for x in recs), over=sum(x[5] for x in recs))


def _msd(xs):
    return st.fmean(xs), st.stdev(xs)


def _iters_str(it):
    vals = sorted(set(it))
    return f"{vals[0]} x {len(it)}" if len(vals) == 1 else f"{min(it)}..{max(it)} ({sum(v == BUDGET for v in it)}/" \
                                                            f"{len(it)} at {BUDGET})"


def timing_table(root):
    """The per-iteration timing section."""
    S: dict[str, dict] = {t: {} for t in CELLS}
    ncs: dict[str, set] = {t: set() for t in CELLS}
    for d in SEEDS:
        for t in CELLS:
            recs, nc = timing_rows(os.path.join(root, f"learned_repair/timing/{t}_s{d}.json"), t)
            S[t][d] = _cell_stats(recs)
            ncs[t].add(f"{nc.get('cpu_model')} / {', '.join(nc.get('gpu_names') or []) or 'no GPU'}")
    print("PER-ITERATION TIMING: ms/iter = mean over rows of 1000 x (elapsed - setup) / iterations_counted; latency = "
          "solve.elapsed_seconds per instance (instance build, encoding and the iterations), p50 / max over the rows")
    for t, (read, arm, cell) in CELLS.items():
        print(f"  {read} {t}: nralns equal-time --arm {arm} --cell {cell}")
    print(f"    read | {'cell':{_W}s} | run  | n  | ms/iter   | latency p50 s | latency max s | iterations    | node(s)")
    for t, (read, _arm, _cell) in CELLS.items():
        for d in SEEDS:
            s = S[t][d]
            print(f"    {read:4s} | {t:{_W}s} | s{d}  | {s['n']:2d} | {s['ms']:9.3f} | {s['p50']:13.3f} | "
                  f"{s['max']:13.3f} | {_iters_str(s['iters']):13s} | {', '.join(s['nodes'])}")
    print("  per cell over the six runs (sample SD):")
    for t, (read, _arm, _cell) in CELLS.items():
        ms = [S[t][d]["ms"] for d in SEEDS]
        m, sd = _msd(ms)
        el = [e for d in SEEDS for e in S[t][d]["elapsed"]]
        it = [k for d in SEEDS for k in S[t][d]["iters"]]
        print(f"    {read:4s} {t:{_W}s}: ms/iter six-run mean ± SD {m:.3f} ± {sd:.3f}; range [{min(ms):.3f},"
              f" {max(ms):.3f}]; wall-clock pooled over {len(el)} rows p50 {pct(el, 50):.3f} s / max "
              f"{max(el):.3f} s; iterations {_iters_str(it)}; node class {' | '.join(sorted(ncs[t]))}")
    cl = S["classical"]
    nc_ = sum(cl[d]["ceil"] for d in SEEDS)
    nall = sum(cl[d]["n"] for d in SEEDS)
    n2k = sum(sum(k == BUDGET for k in cl[d]["iters"]) for d in SEEDS)
    nov = sum(cl[d]["over"] for d in SEEDS)
    print(f"  classical rows: {n2k}/{nall} iterations_counted == {BUDGET}; {nc_}/{nall} iteration_ceiling_hit; grant "
          f"over_run on {nov}/{nall} (per run: "
          + "; ".join(f"s{d} ceiling {cl[d]['ceil']}/{cl[d]['n']}" for d in SEEDS) + ")")
    print("  ratios of ms/iter:")
    for read, a, b in RATIOS:
        rr = {d: S[a][d]["ms"] / S[b][d]["ms"] for d in SEEDS}
        m, sd = _msd(list(rr.values()))
        print(f"    {read} {a} / {b}: " + "  ".join(f"s{d} {rr[d]:.3f}" for d in SEEDS)
              + f"  | six-run mean ± SD {m:.3f} ± {sd:.3f}")


def inputs() -> list[str]:
    """The docs this subcommand reads, relative to the data root."""
    return ([f"equal_iterations/T100/solver_s{d}.json" for d in SEEDS] + ["equal_iterations/T100/classical.json"]
            + [f"learned_repair/{k}_s{d}.json" for d in SEEDS for k in ("solver", "classical_destroy")]
            + [f"learned_repair/timing/{t}_s{d}.json" for d in SEEDS for t in CELLS])


def run(root):
    require_inputs("learned-repair", root, inputs())

    def doc(rel, rows):
        return C.load_doc(os.path.join(root, rel), rows)
    ref = {d: doc(f"equal_iterations/T100/solver_s{d}.json", [N.SOLVER_DEPLOYED]) for d in SEEDS}
    cls = doc("equal_iterations/T100/classical.json", [PORTFOLIO, REGRET2])
    A, B2 = {}, {}
    for d in SEEDS:
        A[d] = doc(f"learned_repair/solver_s{d}.json", [N.SOLVER_LR])
        B2[d] = doc(f"learned_repair/classical_destroy_s{d}.json", [N.CD_LR])
        for x in (A[d], B2[d]):
            C.pair_check(x, cls)
        C.pair_check(A[d], ref[d])
    print("Learned vs classical repair on T^100 (320 instances x 6 reading seeds)")
    for B in (N.B_MAIN, 150, 500):
        print("")
        print(f"=== b{B}{'' if B == N.B_MAIN else ' (context)'} ===")
        per_i = {d: C.R(C.vec(A[d], N.SOLVER_LR, B), C.vec(ref[d], N.SOLVER_DEPLOYED, B)) for d in SEEDS}
        C.block(f"(i)-b{B} R(solver with learned repair, final solver) -- negative = learned repair cheaper",
                per_i)
        pool = C.vec(cls, PORTFOLIO, B)
        per_ii = {d: C.R(C.vec(B2[d], N.CD_LR, B), pool) for d in SEEDS}
        C.block(f"(ii)-b{B} R(classical destroy with learned repair, classical portfolio) -- negative = learned "
                "repair cheaper", per_ii)
        if B == N.B_MAIN:
            r2 = C.vec(cls, REGRET2, B)
            C.block(f"regret-2 context (i): R(solver with learned repair, regret-2; b{B})",
                    {d: C.R(C.vec(A[d], N.SOLVER_LR, B), r2) for d in SEEDS})
            C.block(f"regret-2 context (ii): R(classical destroy with learned repair, regret-2; b{B})",
                    {d: C.R(C.vec(B2[d], N.CD_LR, B), r2) for d in SEEDS})
    print("")
    timing_table(root)
    return 0


def add_parser(sp, common) -> None:
    p = sp.add_parser("learned-repair", parents=[common], help="learned vs classical repair: costs and per-iteration "
                      "time", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.set_defaults(run=lambda a: run(a.data_root))
