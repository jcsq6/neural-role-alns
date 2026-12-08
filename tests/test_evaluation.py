"""``nralns evaluate``: equal-iteration paired evaluation (Section 4.4).

Costs are checked against an independent reading of the panel file: every dumped best
solution is re-verified (each customer once, integer loads within Q) and re-costed, and
no best-so-far cost exceeds the instance's initial nearest-neighbour solution.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pipeline import EVALUATE, SOLVER_ROW
from support import (
    assert_feasible,
    nearest_neighbour,
    nralns,
    panel_instances,
    read_json,
    read_jsonl,
    solution_cost,
)

ROWS = (SOLVER_ROW, "ckpt_epoch0+classical_both")
BUDGETS = ("10", "20")


def per_instance(doc: dict, row: str, budget: str) -> list[list[float]]:
    """``[reading][instance]`` best-so-far costs of one row at one budget."""
    return doc["per_instance"][row][budget]


def test_document_layout(evaluation: Path) -> None:
    doc = read_json(evaluation)
    assert doc["budgets"] == [10, 20] and doc["seeds"] == [9000, 9137]
    assert set(doc["per_instance"]) == set(doc["summary"]) == set(ROWS)
    for row in ROWS:
        for budget in BUDGETS:
            costs = per_instance(doc, row, budget)
            assert len(costs) == 2 and all(len(r) == 2 for r in costs)
            mean = sum(c for r in costs for c in r) / 4
            assert doc["summary"][row][budget]["mean"] == pytest.approx(mean, rel=1e-12)


def test_evaluation_is_deterministic(evaluation: Path, solver_dir: Path, panel: Path,
                                     tmp_path: Path) -> None:
    out = tmp_path / "again.json"
    assert nralns("evaluate", solver_dir, *EVALUATE, "--panel-path", panel,
                  "--no-job-cache", "--out", out) == 0
    first, again = read_json(evaluation), read_json(out)
    assert again["per_instance"] == first["per_instance"]
    assert again["selection_log"] == first["selection_log"]


def test_best_cost_never_exceeds_the_initial_solution(evaluation: Path, panel: Path) -> None:
    doc = read_json(evaluation)
    initial = [solution_cost(inst, nearest_neighbour(inst)) for inst in panel_instances(panel)]
    for row in ROWS:
        at10, at20 = (per_instance(doc, row, b) for b in BUDGETS)
        for reading in range(2):
            for i, init in enumerate(initial):
                assert at20[reading][i] <= at10[reading][i] <= init * (1 + 1e-6), (row, reading, i)


def test_dumped_best_routes_are_feasible_and_costed(evaluation: Path, panel: Path) -> None:
    doc = read_json(evaluation)
    instances = panel_instances(panel)
    records = read_jsonl(evaluation.with_suffix(".routes.jsonl"))
    # one record per (row, budget, instance, reading)
    assert len(records) == len(ROWS) * len(BUDGETS) * 2 * 2
    for rec in records:
        inst = instances[rec["instance"]]
        assert_feasible(inst, rec["routes"])
        assert solution_cost(inst, rec["routes"]) == pytest.approx(rec["cost"], rel=1e-5)
        cost = per_instance(doc, rec["row"], str(rec["budget"]))[rec["reading"]][rec["instance"]]
        assert rec["cost"] == cost


def test_job_cache_reuses_finished_jobs(evaluation: Path, solver_dir: Path, panel: Path,
                                        capfd: pytest.CaptureFixture[str]) -> None:
    """A rerun of the same command reuses every finished (row, stream) job, and one with
    a job missing (an interrupted run) runs only that job; both write the document an
    uninterrupted run writes."""
    first = evaluation.read_bytes()
    cache = next(evaluation.with_name(evaluation.name + ".jobs").iterdir())
    jobs = sorted(p for p in cache.glob("*.json") if p.name != "manifest.json")
    assert len(jobs) == len(ROWS) * 2

    def rerun() -> str:
        capfd.readouterr()
        assert nralns("evaluate", solver_dir, *EVALUATE, "--panel-path", panel,
                      "--dump-best-routes", evaluation.with_suffix(".routes.jsonl"),
                      "--out", evaluation) == 0
        return capfd.readouterr().out

    assert "4 completed jobs reused; 0 remain" in rerun()
    assert evaluation.read_bytes() == first
    jobs[0].unlink()
    assert "3 completed jobs reused; 1 remain" in rerun()
    assert evaluation.read_bytes() == first
