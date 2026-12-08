"""Pinned costs of the search: the classical cells on a seed-built panel.

The classical portfolio (``classical_both``) and regret-2 ALNS (``classical_regret2``)
use no learned weights, so their best-so-far costs are a function of the panel, the
rollout-stream seeds and the search code alone. The values below were recorded with this
tree and agree exactly with the code the paper's results were produced with. They pin
the layout of the random streams (which draw feeds which decision) and the simulated-
annealing schedule (read on the 2,000-iteration deploy clock at budgets 50 and 100).

Re-recording: a different torch build may round a float32 cost differently or change a
classical tie-break and so move a trajectory. If this test fails on an otherwise
unchanged tree, check the build first; the failure message prints the costs this
machine produced in the layout of ``RECORDED``, ready to paste.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from support import nralns, read_json, untrained_solver

PANEL = ("--panel-id", "PIN", "--role", "selection-coupled-development", "--panel-size", 3,
         "--n-customers", 20, "--seed", 7)
CELLS = ("--epochs", 0, "--cells", "classical_both", "classical_regret2", "--panel-size", 3, "--seeds", 2,
         "--jobs", 1, "--rollout-devices", "cpu", "--device", "cpu", "--no-job-cache")
BUDGETS = ("--budgets", 50, 100)

# row -> budget -> [rollout stream][instance] best-so-far cost
RECORDED = {
    "ckpt_epoch0+classical_both": {
        "50": [[5.336455345153809, 6.524258136749268, 5.03582763671875],
               [5.392994403839111, 6.676140308380127, 5.03582763671875]],
        "100": [[5.212625980377197, 6.2994256019592285, 5.035827159881592],
                [5.392994403839111, 6.29942512512207, 5.035827159881592]],
    },
    "ckpt_epoch0+classical_regret2": {
        "50": [[5.122787952423096, 6.299121856689453, 5.479299068450928],
               [5.106136322021484, 6.443621635437012, 5.9255051612854]],
        "100": [[5.122787952423096, 6.299121856689453, 5.479299068450928],
                [5.106136322021484, 6.304743766784668, 5.175642967224121]],
    },
}


def test_classical_cells_reproduce_the_recorded_costs(tmp_path: Path) -> None:
    panel = tmp_path / "panel.json"
    assert nralns("panel", "uniform", panel, *PANEL) == 0
    out = tmp_path / "eval.json"
    assert nralns("evaluate", untrained_solver(tmp_path / "solver"), *CELLS, *BUDGETS,
                  "--panel-path", panel, "--out", out) == 0
    got = read_json(out)["per_instance"]
    assert set(got) == set(RECORDED)
    for row, by_budget in RECORDED.items():
        assert set(got[row]) == set(by_budget)
        for budget, streams in by_budget.items():
            assert len(got[row][budget]) == len(streams)
            for stream, (costs, recorded) in enumerate(zip(got[row][budget], streams)):
                assert costs == pytest.approx(recorded, rel=1e-6), (
                    f"{row} @ {budget}, stream {stream}; this machine's costs:\n"
                    f"{json.dumps(got, indent=1)}")
