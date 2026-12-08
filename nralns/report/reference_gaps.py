"""Gaps to the published reference solutions on the public benchmarks (Section 5.5).

X (n <= 500 = X_S1 + X_S2, 68 instances x 4 readings): official gap 100 (C_off - REF) / REF per instance, with C_off the
mean over readings of the integer-rounded (EUC_2D nint) recost of the dumped 2,000-iteration routes, and REF the proven
optimum or the best-known solution. Needs the route dumps of the X evaluation (``nralns evaluate --dump-best-routes``),
which are not part of the shipped result data: ``DIR/routes_{O2_s<d>,CLr,CLb}_{X_S1,X_S2}.jsonl`` for ours (training
run d), regret-2 and the classical portfolio (DIR default: ``equal_iterations/X/routes`` under --data-root). The
paper's values are in ``reads/reference_gaps.txt``.

XML100 (panel XML100_S756v2, 756 x 6, run with --capacity-tolerance-q): gap with BOTH solutions costed at unrounded
distances (G'), and the mixed variant G (our unrounded cost rescaled, against the integer-rounded optimum). Neither is
the official integer gap: the XML100 runs dumped no routes. Also the difference to regret-2 in each of the 19 generator
factor levels, per run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics as st

from ..cli import Refusal
from .common import CAPQ, CKPT, DEPLOYED_RT, SEEDS, XML100, load_json, require_capacity_tolerance, require_inputs

# Codes of the route-dump file names (O2_s<d>: our solver of training run d; CLr: regret-2;
# CLb: the classical portfolio) -> the evaluation cell each dump holds.
ROWS = {"L": "classical_slot_related", "CLr": "classical_regret2", "CLb": "classical_both"}
X_DUMPS = "equal_iterations/X/routes"       # default route-dump directory, relative to the data root


def x_dump_files() -> list[str]:
    """The route dumps x_gaps reads, relative to the dump directory."""
    return [f"routes_{stem}_{panel}.jsonl" for panel in ("X_S1", "X_S2")
            for stem in [f"O2_s{d}" for d in SEEDS] + ["CLr", "CLb"]]


def _xml_factors(name: str) -> tuple[str, ...]:
    """The four generator factor levels in an XML100 instance name, XML100_<depot><customers><demand><length>_<id>."""
    m = re.fullmatch(r"XML100_(\d)(\d)(\d)(\d)_\d+", name)
    if m is None:
        raise Refusal(f"not an XML100 instance name: {name!r}")
    return m.groups()


def row_name(label):
    return f"{CKPT}+{ROWS['L' if label.startswith('L_') else label]}{DEPLOYED_RT}"


def official(routes, cv):
    xy = cv["coords_original"]
    return sum(math.floor(math.dist(xy[a], xy[b]) + 0.5) for r in routes for a, b in zip([0, *r], [*r, 0]))


def check(routes, cv):
    assert sorted(c for r in routes for c in r) == list(range(1, len(cv["demands"]) + 1)), cv["name"]
    assert max(sum(cv["demands"][c - 1] for c in r) for r in routes) <= cv["Q"], cv["name"]


def x_gaps(root, dumps):
    labels = load_json(f"{root}/panels/X_reference_labels.json")["panels"]
    rows = {lab: [] for lab in [f"L_s{d}" for d in SEEDS] + ["CLr", "CLb"]}   # (gap, proven, panel, matched)
    for panel in ("X_S1", "X_S2"):
        doc = load_json(f"{root}/panels/{panel}.json")
        cvs = [it["cvrplib"] for it in doc["instances"]]
        for cv in cvs:
            check(cv["opt_routes"], cv)
            assert official(cv["opt_routes"], cv) == cv["OPT"], cv["name"]
        for lab, out in rows.items():
            stem = f"O2_{lab[2:]}" if lab.startswith("L_") else lab
            got = {}
            with open(f"{dumps}/routes_{stem}_{panel}.jsonl") as f:
                for x in map(json.loads, f):
                    if x["budget"] != 2000:
                        continue
                    assert x["row"] == row_name(lab) and x["panel"] == doc["content_sha256"]
                    key = (x["instance"], x["reading"])
                    assert key not in got
                    got[key] = x["routes"]
            assert set(got) == {(j, r) for j in range(len(cvs)) for r in range(4)}, (lab, panel)
            for j, cv in enumerate(cvs):
                cost = []
                for r in range(4):
                    check(got[j, r], cv)
                    cost.append(official(got[j, r], cv))
                proven = bool(labels[panel]["labels"][cv["name"]]["opt"])
                assert not proven or min(cost) >= cv["OPT"], cv["name"]
                out.append((100 * (st.fmean(cost) - cv["OPT"]) / cv["OPT"], proven, panel, min(cost) <= cv["OPT"]))
    print("X, n <= 500: official integer-rounded gap to the reference, 2,000 iterations (mean over instances, %)")
    groups = [("all 68 (optimum or best known)", lambda x: True), ("proven optima, n <= 500", lambda x: x[1]),
              ("proven optima, n <= 300 (X_S1)", lambda x: x[1] and x[2] == "X_S1"),
              ("proven optima, 300 < n <= 500 (X_S2)", lambda x: x[1] and x[2] == "X_S2")]
    for title, keep in groups:
        g = {lab: [x[0] for x in v if keep(x)] for lab, v in rows.items()}
        m = {lab: st.fmean(v) for lab, v in g.items()}
        ours = [m[f"L_s{d}"] for d in SEEDS]
        print(f"  {title}: J {len(g['CLr'])} | ours {st.fmean(ours):.3f} +- {st.stdev(ours):.3f} "
              f"[{min(ours):.3f}, {max(ours):.3f}] | regret-2 {m['CLr']:.3f} | classical portfolio {m['CLb']:.3f}")
        print("    per run: " + "  ".join(f"{d}: {v:.3f}" for d, v in zip(SEEDS, ours)))
    print(f"  instances at or below the reference, any row, any reading: {sum(x[3] for v in rows.values() for x in v)}")


def xml_gaps(root):
    doc = load_json(f"{root}/panels/{XML100}.json")
    if doc["panel"]["id"] != XML100:
        raise Refusal(f"{root}/panels/{XML100}.json: panel id {doc['panel']['id']} != {XML100}")
    cvs = [it["cvrplib"] for it in doc["instances"]]
    files = {f"L_s{d}": f"{root}/equal_iterations/XML100/solver_s{d}.json" for d in SEEDS}
    files |= {"CLr": f"{root}/equal_iterations/XML100/regret2.json",
              "CLb": f"{root}/equal_iterations/XML100/portfolio.json"}
    cost = {}
    for lab, path in files.items():
        d = load_json(path)
        if (d["panel"]["id"], d["panel"]["content_sha256"]) != (XML100, doc["content_sha256"]):
            raise Refusal(f"{path}: panel {d['panel']['id']} {d['panel']['content_sha256'][:12]} != {XML100} "
                          f"{doc['content_sha256'][:12]}")
        require_capacity_tolerance(path, d, True)
        cost[lab] = [st.fmean(c) for c in zip(*d["per_instance"][row_name(lab) + CAPQ]["2000"], strict=True)]
        assert len(cost[lab]) == len(cvs) == 756
    print("\nXML100, 756 instances, 2,000 iterations (mean over instances, %)")
    unr, mix = {}, {}
    for lab, c in cost.items():
        unr[lab] = st.fmean(100 * (x - cv["opt_float_cost"]) / cv["opt_float_cost"] for x, cv in zip(c, cvs))
        mix[lab] = st.fmean(100 * (cv["S"] * x - cv["OPT"]) / cv["OPT"] for x, cv in zip(c, cvs))
    for title, g in (("both solutions at unrounded distances (G')", unr), ("mixed: unrounded cost vs integer OPT (G)", mix)):
        ours = [g[f"L_s{d}"] for d in SEEDS]
        print(f"  {title}: ours {st.fmean(ours):.3f} +- {st.stdev(ours):.3f} [{min(ours):.3f}, {max(ours):.3f}] "
              f"| regret-2 {g['CLr']:.3f} | classical portfolio {g['CLb']:.3f}")
    dj = [100 * (cv["S"] * cv["opt_float_cost"] - cv["OPT"]) / cv["OPT"] for cv in cvs]
    print(f"  published optimum, unrounded vs rounded cost: mean {st.fmean(dj):+.4f}, min {min(dj):+.4f}, max {max(dj):+.4f}")
    # XML100_<depot><customers><demand><route length>_<id>
    codes = [_xml_factors(cv["name"]) for cv in cvs]
    worst, nlev = [], 0
    for k, name in enumerate(("depot", "customers", "demand", "route_length")):
        for lev in sorted({c[k] for c in codes}):
            idx = [j for j, c in enumerate(codes) if c[k] == lev]
            nlev += 1
            d = [st.fmean(100 * (cost[f"L_s{s}"][j] - cost["CLr"][j]) / cost["CLr"][j] for j in idx) for s in SEEDS]
            worst.append((st.fmean(d), max(d), f"{name}={lev}"))
    worst.sort(reverse=True)
    print(f"  vs regret-2 over {nlev} factor levels: largest single-run level mean {max(w[1] for w in worst):+.3f} "
          "(negative = ours cheaper in every level and run)")
    print("  smallest gains (run mean): " + "; ".join(f"{w[2]} {w[0]:+.3f}" for w in worst[:3]))


def add_parser(sp, common) -> None:
    p = sp.add_parser("reference-gaps", parents=[common], help="gaps to the published optima / best-known solutions",
                      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("benchmark", choices=("X", "XML100"),
                   help="X: official gaps on X (n <= 500) from the route dumps; XML100: unrounded-distance gaps")
    p.add_argument("--dumps", help=f"X: directory of the route dumps (default: <data-root>/{X_DUMPS})")
    p.set_defaults(run=run, parser=p)


def run(a) -> int:
    if a.benchmark == "X":
        dumps = a.dumps or os.path.join(a.data_root, X_DUMPS)
        if not a.dumps:
            require_inputs("reference-gaps X", dumps, x_dump_files())
        elif not os.path.isdir(dumps):
            a.parser.error(f"--dumps {dumps} is not a directory")
        x_gaps(a.data_root, dumps)
    else:
        xml_gaps(a.data_root)
    return 0
