"""Removing the classical Shaw slot from the solver on T^100 (Section 5.2, Per-Head Role Tests).

Inputs under the data root, ``equal_iterations/T100/``:
  shaw_removal_s<d>.json  rows SOLVER+head_intdiv (Shaw slot removed) and, for some runs, SOLVER+head_uniform
  solver_s<d>.json        row SOLVER (the solver, same panel and readings)
  classical.json          row ckpt_epoch0+classical_regret2 (regret-2, the second normaliser)
with SOLVER = ckpt_epoch0+classical_slot_related and the deployed role temperatures (+rt0.4_14.4_1.0) on every learned
row. Per instance, the mean over the six readings; D = mean of the paired per-instance differences, SE = s/sqrt(I)
(I = 320), t = D/SE. Gap is 100 D over the solver's panel mean (the removal form of the role tests, as in ``table
roles``) and over regret-2's panel mean.
Control, per run with a uniform row: +head_uniform vs the solver at b2000 must be indistinguishable (|t| < 3 and
|Gap vs regret-2| <= 0.05 %); a failed control withholds the result (exit 2).
"""
from __future__ import annotations

import argparse
import math
import os
import statistics as st
import sys

from ..cli import Refusal
from .common import CKPT, DEPLOYED_RT, SEEDS, SOLVER, load_json

ROW_SOLVER = SOLVER + DEPLOYED_RT
ROW_UNI = f"{SOLVER}+head_uniform{DEPLOYED_RT}"
ROW_RM = f"{SOLVER}+head_intdiv{DEPLOYED_RT}"
ROW_REGRET2 = f"{CKPT}+classical_regret2"
PANEL = ("H_203_100", "385132b6421f4fb88cdf4d23b71758968402d0fb1ebabb15343688f16aaa3253")
SEEDS_READ = [9000, 9137, 9274, 9411, 9548, 9685]
REGRET2_REF = 16.073634
BUDGETS = (150, 500, 2000)
DIR = "equal_iterations/T100"


def load(data, rel):
    d = load_json(os.path.join(data, rel))
    pan = d.get("panel", {})
    assert (pan.get("id"), pan.get("content_sha256")) == PANEL, (rel, pan.get("id"))
    assert list(d.get("seeds", [])) == SEEDS_READ, (rel, d.get("seeds"))
    assert d["panel_size"] == 320, rel
    return d


def per_inst(doc, row, b):
    runs = doc["per_instance"][row][str(b)]                 # [reading][instance]
    assert len(runs) == 6 and {len(r) for r in runs} == {320}, (row, b)
    return [st.fmean(v) for v in zip(*runs)], runs


def paired(diffs):
    """stats.paired, except that identical cells (D = 0, SE = 0) give t = 0: the control rows are bit-identical."""
    n = len(diffs)
    m = st.fmean(diffs)
    se = st.stdev(diffs) / math.sqrt(n)
    return m, se, (m / se if se > 0 else math.copysign(math.inf, m) if m else 0.0)


def main(data):
    cls = load(data, f"{DIR}/classical.json")
    r2, _ = per_inst(cls, ROW_REGRET2, 2000)
    cbar_r2 = st.fmean(r2)
    print(f"C-bar regret-2 @ b2000 = {cbar_r2:.6f} (ref {REGRET2_REF}; match {abs(cbar_r2 - REGRET2_REF) < 5e-7})")
    ctrl, rem = {}, {b: {} for b in BUDGETS}
    for d in SEEDS:
        solver = load(data, f"{DIR}/solver_s{d}.json")
        ours_p = f"{DIR}/shaw_removal_s{d}.json"
        if not os.path.exists(os.path.join(data, ours_p)):
            print(f"s{d}: {ours_p} missing -- skipped")
            continue
        ours = load(data, ours_p)
        if ROW_UNI in ours["per_instance"]:
            a, ra = per_inst(ours, ROW_UNI, 2000)
            b, rb = per_inst(solver, ROW_SOLVER, 2000)
            m, se, t = paired([x - y for x, y in zip(a, b)])
            bit = sum(u == v for ru, rv in zip(ra, rb) for u, v in zip(ru, rv))
            gap = 100 * m / cbar_r2
            ok = abs(t) < 3 and abs(gap) <= 0.05
            ctrl[d] = ok
            print(f"control s{d}: +head_uniform − solver @b2000: D {m:+.5f} (SE {se:.5f}, t {t:+.2f}), Gap vs regret-2 "
                  f"{gap:+.4f} %; bitwise-equal cells {bit}/1920 -> {'PASS' if ok else 'FAIL'}")
        for bud in BUDGETS:
            a, _ = per_inst(ours, ROW_RM, bud)
            b, _ = per_inst(solver, ROW_SOLVER, bud)
            m, se, t = paired([x - y for x, y in zip(a, b)])
            cl = st.fmean(b)
            rem[bud][d] = dict(D=m, se=se, t=t, gap=100 * m / cl, gap_r2=100 * m / cbar_r2, cbar=cl)
    if not ctrl:
        raise Refusal("no control row read: refusing to report the removal effect")
    nfail = sum(not v for v in ctrl.values())
    print(f"control: {len(ctrl) - nfail}/{len(ctrl)} PASS ({sorted(ctrl)})")
    if nfail:
        print("control FAIL -> removal effect not reported; investigate the discrepancy")
        sys.exit(2)
    for bud in BUDGETS:
        R = rem[bud]
        if not R:
            continue
        print(f"\n=== Shaw slot removal @ b{bud}: C(solver without the Shaw slot, +head_intdiv) − C(solver); "
              f"positive = removing Shaw costs more ===")
        for d in sorted(R):
            r = R[d]
            print(f"  s{d}: D {r['D']:+.5f} (SE {r['se']:.5f}, t(319) {r['t']:+.2f}); Gap {r['gap']:+.4f} % of the "
                  f"solver, {r['gap_r2']:+.4f} % of regret-2 (solver mean cost {r['cbar']:.4f})")
        if len(R) > 1:
            for k, lab in (("gap", "Gap, % of the solver (role-test form)"), ("gap_r2", "Gap, % of regret-2")):
                g = [r[k] for r in R.values()]
                print(f"  {lab}: across-run mean ± SD {st.fmean(g):+.4f} ± {st.stdev(g):.4f} %; range "
                      f"[{min(g):+.4f}, {max(g):+.4f}] %")
            wk = min(R.items(), key=lambda kv: abs(kv[1]["t"]))
            print(f"  weakest t: s{wk[0]} {wk[1]['t']:+.2f}; n runs {len(R)}")
            if bud == 2000:
                ts = [r["t"] for r in R.values()]
                gs = [r["gap"] for r in R.values()]
                if len(R) == 6 and all(g > 0 and t >= 3 for g, t in zip(gs, ts)):
                    lab = "SHAW-CONTRIBUTES"
                elif len(R) == 6 and all(g < 0 and t <= -3 for g, t in zip(gs, ts)):
                    lab = "SHAW-HURTS"
                else:
                    lab = "MIXED"
                signs = " ".join(f"s{d}:{'+' if R[d]['D'] > 0 else '-'}{'*' if abs(R[d]['t']) >= 3 else ''}"
                                 for d in sorted(R))
                print(f"  sign at b2000 (reported only): {lab}{'' if len(R) == 6 else ' [INCOMPLETE: <6 runs]'}"
                      f"; per-run signs ({'*'} = |t| >= 3): {signs}")


def add_parser(sp, common) -> None:
    sp.add_parser("shaw-removal", parents=[common], help="effect of removing the classical Shaw slot on T^100",
                  description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                  ).set_defaults(run=lambda a: main(a.data_root) or 0)
