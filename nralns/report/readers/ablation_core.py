"""Paired comparisons of the ablation reads on the T^100 equal-iteration docs.

R(X, Y; b), per training run d: x_j = mean_r C_X,d(j, r, b) - mean_r C_Y(j, r, b), paired per instance over the
reading seeds; D_d = mean over the instances; SE_d = sd/sqrt(I) (sample sd); t_d = D_d / SE_d (df I - 1);
P_d = 100 D_d / C_Y (Y's panel mean). Reported per run, as the range over the six and the six-run mean +- SD.
Negative = X cheaper. DiD (difference in differences) of a role test: per instance (X_test - X_solver) -
(Y_test - Y_solver), the same D / SE / t, and P as % of Y's solver panel mean.
"""
from __future__ import annotations

import math
import os
import statistics as st

from ...cli import Refusal
from ..common import REGRET2, SEEDS, load_json
from . import ablation_names as N


class Doc:
    def __init__(self, path, meta, rows):
        self.name, self.meta, self.rows = os.path.basename(path), meta, rows


def load_doc(p, rows):
    """One evaluation doc (``nralns evaluate``). -> Doc with the per_instance blocks of `rows` (each must be present)."""
    d = load_json(p)
    pi = d.get("per_instance", {})
    absent = [r for r in rows if r not in pi]
    if absent:
        raise Refusal(f"{p}: rows {absent} absent (rows present: {list(pi)})")
    meta = {k: d.get(k) for k in ("panel", "panel_size", "seeds")}
    return Doc(p, meta, {r: pi[r] for r in rows})


def pair_check(x, y):
    m1, m2 = x.meta, y.meta
    if (m1["panel"]["content_sha256"], m1["seeds"], m1["panel_size"]) != \
            (m2["panel"]["content_sha256"], m2["seeds"], m2["panel_size"]):
        raise Refusal(f"{x.name} and {y.name} are not paired (panel / reading seeds / size)")


def vec(doc, row, b):
    """Per-instance reading-averaged cost of `row` at budget b."""
    return [st.fmean(col) for col in zip(*doc.rows[row][str(b)])]


def ft(t):
    return "undefined (SE 0)" if t is None else f"{t:+.2f}"


def _stats(diffs, yv):
    n = len(diffs)
    D = st.fmean(diffs)
    sd = st.stdev(diffs) if n > 1 else float("nan")
    SE = sd / math.sqrt(n)
    t = D / SE if SE > 0 else None
    Cy = st.fmean(yv)
    return dict(D=D, SE=SE, t=t, df=n - 1, P=100.0 * D / Cy, Cy=Cy, n=n)


def R(xv, yv):
    """R(X, Y; b) on two per-instance reading-averaged vectors (paired)."""
    if len(xv) != len(yv):
        raise Refusal(f"unpaired vectors {len(xv)} vs {len(yv)}")
    return _stats([a - b for a, b in zip(xv, yv)], yv)


def DID(xa, xb, ya, yb):
    """(X_test − X_solver) − (Y_test − Y_solver) per instance; P relative to Y_solver's panel mean."""
    if not (len(xa) == len(xb) == len(ya) == len(yb)):
        raise Refusal("unpaired DiD vectors")
    return _stats([(a - b) - (c - d) for a, b, c, d in zip(xa, xb, ya, yb)], yb)


def fr(r):
    return (f"D {r['D']:+.4f}  SE {r['SE']:.4f}  t({r['df']}) {ft(r['t'])}  P {r['P']:+.3f} % "
            f"(C̄_Y {r['Cy']:.4f})")


def fr_short(r):
    return f"D {r['D']:+.4f} SE {r['SE']:.4f} t {ft(r['t'])} P {r['P']:+.3f} %"


def agg_lines(per, ind="    "):
    """Range over the six runs (D, t, P) and the six-run mean ± sample SD (D, P); an undefined t is left out."""
    D = [per[d]["D"] for d in SEEDS]
    Pp = [per[d]["P"] for d in SEEDS]
    tt = [per[d]["t"] for d in SEEDS if per[d]["t"] is not None]
    tr = f"[{min(tt):+.2f}, {max(tt):+.2f}]" if tt else "n/a"
    return [f"{ind}range over {len(SEEDS)}/6: D [{min(D):+.4f}, {max(D):+.4f}]  t {tr}  "
            f"P [{min(Pp):+.3f} %, {max(Pp):+.3f} %]",
            f"{ind}six-run mean ± SD: D {st.fmean(D):+.4f} ± {st.stdev(D):.4f}  P {st.fmean(Pp):+.3f} ± "
            f"{st.stdev(Pp):.3f} %"]


def block(title, per, beside=None, main_label=None):
    """One result block: per-run values (with an optional 'beside' series of the final solver), the range over the
    six runs and the six-run mean ± SD."""
    print(f"  {title}")
    for d in SEEDS:
        if beside is not None:
            print(f"    s{d}: {main_label + ' ' if main_label else ''}{fr(per[d])}   ||  final solver: "
                  f"{fr_short(beside[d])}")
        else:
            print(f"    s{d}: {fr(per[d])}")
    for ln in agg_lines(per):
        print(ln)
    if beside is not None:
        for ln in agg_lines(beside, ind="    final solver beside: "):
            print(ln)


# role tests: swap = the head's slot given to a classical operator, removal = the head dropped from the portfolio
TEST_ROWS = {"swap_int": N.SWAP_INT, "swap_div": N.SWAP_DIV, "rem_int": N.REM_INT, "rem_div": N.REM_DIV}
TEST_TEXT = {"swap_int": "intensifier swap", "swap_div": "diversifier swap", "rem_int": "intensifier removal",
            "rem_div": "diversifier removal"}


def leg_vectors(d1, d2, B):
    """Per-instance vectors of the solver row and the four role-test rows at budget B; d1 holds the solver and the
    swaps, d2 the removals."""
    v = {"solver": vec(d1, N.SOLVER_DEPLOYED, B)}
    for test, row in TEST_ROWS.items():
        v[test] = vec(d1 if row in (N.SWAP_INT, N.SWAP_DIV) else d2, row, B)
    return v


def family_reads(name, X, ref, cls, B):
    """(a) R(solver_<name>, final solver); (b) R(solver_<name>, regret-2) with the final solver's value beside; (c) the
    four role tests on <name> with the final solver's beside, and their per-instance DiD. X, ref: {d: (solver + swaps
    doc, removals doc)} of the variant and of the final solver; cls: the classical doc."""
    for d, (d1, d2) in X.items():
        pair_check(d1, ref[d][0])
        pair_check(d2, ref[d][1])
    pair_check(ref[SEEDS[0]][0], cls)
    vx = {d: leg_vectors(d1, d2, B) for d, (d1, d2) in X.items()}
    vl = {d: leg_vectors(ref[d][0], ref[d][1], B) for d in SEEDS}
    r2 = vec(cls, REGRET2, B)
    block(f"(a) R(solver_{name}, final solver; b{B}) -- negative = {name} cheaper",
          {d: R(vx[d]["solver"], vl[d]["solver"]) for d in SEEDS})
    block(f"(b) R(solver_{name}, regret-2; b{B}) with the final solver's R(solver, regret-2) beside -- negative = "
          "cheaper than regret-2 (one regret-2 row shared by all six runs)",
          {d: R(vx[d]["solver"], r2) for d in SEEDS}, beside={d: R(vl[d]["solver"], r2) for d in SEEDS},
          main_label=name)
    for test, row in TEST_ROWS.items():
        block(f"(c) {test}: {TEST_TEXT[test]} on {name}, R({row}, solver; b{B}) -- positive = the head adds value; "
              "the final solver's beside", {d: R(vx[d][test], vx[d]["solver"]) for d in SEEDS},
              beside={d: R(vl[d][test], vl[d]["solver"]) for d in SEEDS}, main_label=name)
        block(f"(c) DiD {test}: ({TEST_TEXT[test]} - solver)_{name} - ({TEST_TEXT[test]} - solver)_final, per "
              f"instance; positive = the head adds more value in {name}; P = % of the final solver's panel mean",
              {d: DID(vx[d][test], vx[d]["solver"], vl[d][test], vl[d]["solver"]) for d in SEEDS})
