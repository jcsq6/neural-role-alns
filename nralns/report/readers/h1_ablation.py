"""The H = 1 reward ablation (Section 5.3): both destroy heads retrained with
``--horizon-reward 1`` instead of 16, all else equal, assembled like the final solver and evaluated on T^100 at 2,000
iterations.

Per training run D / SE / t / P (% of the comparator's panel mean), the range over six and the six-run mean +- SD:
  (a) R(solver_H1, final solver) at the deployed role temperatures;
  (b) R(solver_H1, regret-2), the final solver's value beside;
  (c) the four role tests on the H = 1 solver (intensifier / diversifier swap and removal), the final solver's beside,
      and the difference in differences per test;
  (d) R(solver_H1, final solver) at the training role temperatures (diversifier 1.8).
(a), (b) and (d) are also the panels h1 / h1_training_temp of ``table`` and ``seeds``; (c) gives the paper's per-run
role-test t ranges.

Docs under --data-root: ``schemes/h1/{solver,removals,solver_training_temp}_s<d>.json`` (the H = 1 solver),
``schemes/h16/solver_training_temp_s<d>.json`` (the final solver at the training temperatures) and
``equal_iterations/T100/{solver_s<d>,removals_s<d>,classical}.json``.

With ``--training-runs NAME=DIR ...`` it also prints the reward density of head-training runs (the mean over the
run's update rows of stats.jsonl): the paper compares the diversifier's ``rH_nonzero_state_frac``, the share of
training states with a nonzero H-step reward, between the H = 1 and H = 16 runs. The training runs are not part of
the shipped result data; the paper's values are in ``reads/h1_reward_density.txt``.
"""
from __future__ import annotations

import argparse
import json
import os

from ..common import REGRET2, SEEDS, missing_doc
from . import ablation_core as C
from . import ablation_names as N

DENSITY = ("rH_varying_state_frac", "rH_nonzero_state_frac", "rH_pos_frac", "adv_abs_mean", "rH_newbest_frac",
           "accept_frac")


def density(rows):
    """Mean over the update rows of each density field (and every rH_nonzero_state_frac_d<depth> key found); rows
    without the field are skipped. -> ({field: mean | None}, number of update rows)."""
    steps = [r for r in rows if r.get("kind") == "step"]
    keys = list(DENSITY) + sorted({k for r in steps for k in r if k.startswith("rH_nonzero_state_frac_d")},
                                  key=lambda k: int(k.rsplit("_d", 1)[1]))
    res = {}
    for k in keys:
        v = [r[k] for r in steps if r.get(k) is not None]
        res[k] = sum(v) / len(v) if v else None
    return res, len(steps)


def density_block(runs):
    print("(e) reward density, mean over each training run's update rows:")
    for name, rd in runs:
        path = os.path.join(rd, "stats.jsonl")
        if not os.path.exists(path):
            raise missing_doc(path, "--training-runs")
        rows = [json.loads(x) for x in open(path).read().splitlines() if x.strip()]
        res, n = density(rows)
        print(f"  {name} ({n} update rows): " + "  ".join(f"{k} {'undef' if m is None else f'{m:+.4f}'}"
                                                      for k, m in res.items()))


def run(root, runs=()):
    def doc(rel, rows):
        return C.load_doc(os.path.join(root, rel), rows)
    ref = {d: (doc(f"equal_iterations/T100/solver_s{d}.json", [N.SOLVER_DEPLOYED, N.SWAP_INT, N.SWAP_DIV]),
               doc(f"equal_iterations/T100/removals_s{d}.json", [N.REM_INT, N.REM_DIV])) for d in SEEDS}
    cls = doc("equal_iterations/T100/classical.json", [REGRET2])
    X, base = {}, {}
    for d in SEEDS:
        X[d] = (doc(f"schemes/h1/solver_s{d}.json", [N.SOLVER_DEPLOYED, N.SWAP_INT, N.SWAP_DIV]),
                doc(f"schemes/h1/removals_s{d}.json", [N.REM_INT, N.REM_DIV]))
        base[d] = (doc(f"schemes/h1/solver_training_temp_s{d}.json", [N.SOLVER]),
                   doc(f"schemes/h16/solver_training_temp_s{d}.json", [N.SOLVER]))
        C.pair_check(*base[d])
    print("H = 1 reward ablation on T^100 (320 instances x 6 reading seeds), H = 1 solver vs the final (H = 16) solver")
    print("")
    print(f"=== (a)-(c) b{N.B_MAIN} ===")
    C.family_reads("H1", X, ref, cls, N.B_MAIN)
    print("")
    B = N.B_MAIN
    perd = {d: C.R(C.vec(base[d][0], N.SOLVER, B), C.vec(base[d][1], N.SOLVER, B)) for d in SEEDS}
    C.block(f"(d) R(solver_H1, final solver; b{B}) at the training role temperatures (diversifier 1.8) -- "
            "negative = H1 cheaper", perd)
    if runs:
        print("")
        density_block(runs)
    return 0


def add_parser(sp, common) -> None:
    p = sp.add_parser("h1-ablation", parents=[common], help="H = 1 reward ablation: cost contrasts, role tests, "
                      "reward density", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--training-runs", nargs="+", default=[], metavar="NAME=DIR",
                   help="head-training run directories whose reward density to print")

    def go(a):
        runs = []
        for item in a.training_runs:
            name, sep, rd = item.partition("=")
            if not sep:
                p.error(f"--training-runs takes NAME=DIR, got {item!r}")
            runs.append((name, rd))
        return run(a.data_root, runs)
    p.set_defaults(run=go)
