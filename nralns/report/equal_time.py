"""Equal-time gaps on XML100 (vs regret-2 and HGS) as means of per-instance % differences (Tables 10 and 11).

The paper reports the public benchmarks per instance (Section 4.2). This recomputes the XML100 rows of the time tables
from the cost rows of the full result docs, with the over-limit replacement (an instance whose timed reading exceeded T
is scored at the last logged mark reached by T), and prints the ratio-of-means P and its t beside each row.

It needs the per-iteration best-cost traces of the FULL (unslimmed) docs, which are not part of the shipped result
data, laid out like the data root under ``--full-docs`` (default: ``full_docs/`` under --data-root):
equal_iterations/XML100/solver_s<d>.json, equal_time/timing/XML100_s<d>.json, equal_time/regret2_XML100.json and
external/hgs/XML100_{s1e4,off}.json. Our solver's and regret-2's documents must carry --capacity-tolerance-q (the
XML100 protocol), every document the panel XML100_S756v2. ``table time`` / ``table hgs`` give the same numbers from the
slim docs of the data root.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st

from ..cli import Refusal
from .common import CAPQ, DEPLOYED_RT, SEEDS, SOLVER, XML100, require_capacity_tolerance, require_inputs

ROW = SOLVER + DEPLOYED_RT + CAPQ


def load(path, capq):
    """A full doc of the XML100 panel; ``capq``: run with --capacity-tolerance-q (refused otherwise)."""
    d = json.load(open(path))
    pid = (d.get("panel") or d["invocation"]["panel"])["id"]
    if pid != XML100:
        raise Refusal(f"{path}: panel {pid} != {XML100}")
    if capq:
        require_capacity_tolerance(path, d, True)
    return d


def ours(path, tt, T):
    """Reading-averaged cost of the solver row at b2000 -> (with the over-limit replacement, without, #over-limit)."""
    d = load(path, True)
    runs = d["per_instance"][ROW]["2000"]
    sl = d["selection_log"][ROW]
    e = [sl[f"seed{s}"]["2000"] for s in d["seeds"]]
    marks = e[0]["trace_marks"]
    assert all(x["trace_marks"] == marks for x in e)
    v = [st.fmean(r[j] for r in runs) for j in range(len(runs[0]))]
    v0 = list(v)
    by = {}
    nex = 0
    for r in load(tt, True)["rows"]:
        by.setdefault(int(r["instance_id"]), []).append(r["solve"])
    for j, rows in by.items():
        ex = [s["elapsed_seconds"] > T for s in rows]
        nex += sum(ex)
        if any(ex):
            km = min(max((int(k) for k, t in s["mark_elapsed"].items() if t <= T), default=0) for s in rows)
            i = marks.index(max(m for m in marks if m <= km))
            v[j] = st.fmean(x["best_trace"][j][i] for x in e)
    return v, v0, nex


def stat(o, x):
    """Ratio of panel means (P, tp) and the mean of per-instance % differences (m, se, t)."""
    d = [a - b for a, b in zip(o, x)]
    J = len(d)
    D = st.fmean(d)
    P = 100 * D / st.fmean(x)
    tp = D / (st.stdev(d) / math.sqrt(J))
    p = [100 * (a - b) / b for a, b in zip(o, x)]
    m = st.fmean(p)
    se = st.stdev(p) / math.sqrt(J)
    return dict(P=P, tp=tp, m=m, se=se, t=m / se)


def show(lab, rs):
    def f(k):
        return [r[k] for r in rs]
    print(f"{lab}: POOLED {st.fmean(f('P')):+.3f}±{st.stdev(f('P')):.3f} [{min(f('P')):+.3f},{max(f('P')):+.3f}] "
          f"t[{min(f('tp')):+.2f},{max(f('tp')):+.2f}]"
          f" | PER-INST {st.fmean(f('m')):+.4f}±{st.stdev(f('m')):.4f} [{min(f('m')):+.4f},{max(f('m')):+.4f}] "
          f"t[{min(f('t')):+.2f},{max(f('t')):+.2f}] maxSE {max(f('se')):.3f} |t|<2: {sum(abs(x) < 2 for x in f('t'))} "
          f"neg {sum(x < 0 for x in f('m'))}")
    print("   per-run pooled", [round(x, 3) for x in f("P")], "per-inst", [round(x, 3) for x in f("m")],
          "t", [round(x, 2) for x in f("t")])


def mean_by(rows, cost, n):
    by = {}
    for r in rows:
        by.setdefault(int(r["instance_id"]), []).append(cost(r))
    print("   comparator rows/instance", sorted({len(v) for v in by.values()}), "instances", len(by))
    return [st.fmean(by[j]) for j in range(n)]


def inputs() -> list[str]:
    """The full docs this subcommand reads, relative to --full-docs."""
    return ([f"equal_iterations/XML100/solver_s{d}.json" for d in SEEDS]
            + [f"equal_time/timing/XML100_s{d}.json" for d in SEEDS]
            + ["equal_time/regret2_XML100.json"] + [f"external/hgs/XML100_{arm}.json" for arm in ("s1e4", "off")])


def main(full):
    require_inputs("equal-time-per-instance", full, inputs())
    X = {d: ours(f"{full}/equal_iterations/XML100/solver_s{d}.json", f"{full}/equal_time/timing/XML100_s{d}.json", 24)
         for d in SEEDS}
    print("XML exceed", [X[d][2] for d in SEEDS])
    r2 = mean_by(load(f"{full}/equal_time/regret2_XML100.json", True)["rows"],
                 lambda r: float(r["rollout"]["terminal"]["best_cost"]), 756)
    show("XML100 vs regret-2 @T (756)", [stat(X[d][0], r2) for d in SEEDS])
    for arm in ("s1e4", "off"):
        h = mean_by(load(f"{full}/external/hgs/XML100_{arm}.json", False)["rows"],
                    lambda r: float(r["result"]["cost"]), 378)
        show(f"XML100[0:378] vs HGS {arm} @T", [stat(X[d][0][:378], h) for d in SEEDS])


def add_parser(sp, common) -> None:
    p = sp.add_parser("equal-time-per-instance", parents=[common], help="per-instance equal-time gaps on XML100",
                      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--full-docs", help="root of the unslimmed docs, in the data-root layout (default: "
                   "<data-root>/full_docs)")
    p.set_defaults(run=lambda a: main(a.full_docs or os.path.join(a.data_root, "full_docs")) or 0)
