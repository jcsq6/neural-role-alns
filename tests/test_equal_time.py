"""``nralns equal-time``: timed rollouts of the solver and the time-capped classical arm
(Section 5.6).

Equal-time rollouts draw every random number from component-keyed streams (panel,
instance, reading, iteration, component), so a row does not depend on the worker that
ran it or the order of the rollouts. They are the solver's algorithm but not bitwise
the ``evaluate`` rollouts, whose cells share one generator per stream.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from support import (
    assert_refused,
    nearest_neighbour,
    nralns,
    panel_instances,
    read_json,
    solution_cost,
)

from nralns.evaluation.execution import measure_execution_pin, pin_process_threads

BUDGET = 6
LEARNED = ("--arm", "learned", "--label", "solver", "--cell", "LDxCR", "--epoch", 0,
           "--budget", BUDGET, "--marks", 3, "--reading-seeds", 0, 1, "--device", "cpu")
CLASSICAL = ("--arm", "classical", "--label", "regret2", "--cell", "LDxCR", "--epoch", 0,
             "--budget", 10, "--classical-max-iterations", 10,
             "--classical-anneal", "iteration-budget", "--classical-repair-pool", "regret2",
             "--reading-seeds", 0, "--rollout-devices", "cpu")


def rows_by_rollout(doc: dict) -> dict[tuple[int, int], dict]:
    return {(r["instance_id"], r["reading_seed"]): r for r in doc["rows"]}


@pytest.fixture(scope="module")
def learned(work: Path, solver_dir: Path, panel: Path) -> Path:
    out = work / "equal_time" / "learned.json"
    assert nralns("equal-time", *LEARNED, "--run-dir", solver_dir, "--panel-path", panel,
                  "--rollout-devices", "cpu", "--out", out) == 0
    return out


def test_learned_rows_run_the_budget(learned: Path, panel: Path) -> None:
    doc = read_json(learned)
    assert doc["execution_complete"] is True
    rows = rows_by_rollout(doc)
    assert sorted(rows) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    initial = [solution_cost(inst, nearest_neighbour(inst)) for inst in panel_instances(panel)]
    for (instance, _), row in rows.items():
        rollout = row["rollout"]
        assert row["solve"]["iterations_counted"] == rollout["trajectory_length"] == BUDGET
        assert sorted(rollout["reads"], key=int) == ["3", str(BUDGET)]
        best3, best6 = (rollout["reads"][m]["best_cost"] for m in ("3", str(BUDGET)))
        assert rollout["terminal"]["best_cost"] == best6 <= best3
        # the improvement trace starts at the initial solution
        assert row["improvement_trace"][0][1] == pytest.approx(initial[instance], rel=1e-6)
        assert best3 <= row["improvement_trace"][0][1]
    grants = read_json(learned.with_name("learned_grants.json"))
    assert sorted(r["instance_id"] for r in grants["rows"]) == [0, 1]


def test_learned_rows_do_not_depend_on_workers_or_order(
        learned: Path, solver_dir: Path, panel: Path, tmp_path: Path) -> None:
    out = tmp_path / "two_workers.json"
    assert nralns("equal-time", *LEARNED, "--run-dir", solver_dir, "--panel-path", panel,
                  "--rollout-devices", "cpu", "cpu", "--dispatch-seed", 1, "--out", out) == 0
    one, two = rows_by_rollout(read_json(learned)), rows_by_rollout(read_json(out))
    assert sorted(one) == sorted(two)
    for key in one:
        assert one[key]["rollout"] == two[key]["rollout"], key


def limit_record(panel: Path, path: Path, *, cpu_model: str | None = None) -> Path:
    """A limit record that grants 600 s per instance of ``panel``, measured on this
    machine's configuration (one worker) or, with ``cpu_model``, on another CPU."""
    pin_process_threads()                    # as the equal-time command does
    pin = copy.deepcopy(measure_execution_pin(1))
    if cpu_model is not None:
        pin["node_class"]["cpu_model"] = cpu_model
    record = {
        "kind": "equal_time_limit_record_v1",
        "entry": "test",
        "execution_pin": pin,
        "keys": {"T10": {"status": "final", "T_seconds": 600.0,
                         "serves": [read_json(panel)["content_sha256"]]}},
    }
    path.write_text(json.dumps(record, indent=2))
    return path


def classical(solver_dir: Path, panel: Path, record: Path, out: Path, *extra: str) -> int:
    return nralns("equal-time", *CLASSICAL, "--run-dir", solver_dir, "--panel-path", panel,
                  "--limit-record", record, "--limit-key", "T10", "--out", out, *extra)


def test_limit_record_of_this_machine_is_accepted(solver_dir: Path, panel: Path,
                                                  tmp_path: Path) -> None:
    record = limit_record(panel, tmp_path / "here.json")
    assert classical(solver_dir, panel, record, tmp_path / "here_out.json") == 0
    doc = read_json(tmp_path / "here_out.json")
    for row in doc["rows"]:
        # the 600 s limit is never reached: the iteration ceiling stops the rollout
        assert row["solve"]["iteration_ceiling_hit"] is True
        assert row["solve"]["iterations_counted"] == 10


def test_limit_record_of_another_machine_is_refused(
        solver_dir: Path, panel: Path, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    record = limit_record(panel, tmp_path / "elsewhere.json", cpu_model="Another CPU")
    out = tmp_path / "elsewhere_out.json"
    capsys.readouterr()
    assert classical(solver_dir, panel, record, out) == 2
    assert_refused(capsys, "nralns equal-time", "node_class.cpu_model: limit record 'Another CPU'")
    assert not out.exists()

    assert classical(solver_dir, panel, record, out, "--allow-pin-mismatch") == 0
    compared = read_json(out)["invocation"]["pin_comparison"]
    assert compared["node_class.cpu_model"]["record"] == "Another CPU"
    assert compared["node_class.cpu_model"]["match"] is False
    assert all(field["match"] for name, field in compared.items()
               if name != "node_class.cpu_model")


def test_hgs_refuses_a_limit_record_of_another_cpu(
        panel: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    # The CPU-model check comes before PyVRP is used, so PyVRP need not be installed.
    monkeypatch.setenv("OMP_NUM_THREADS", "1")       # the command sets it for its workers
    monkeypatch.setattr("nralns.references.hgs._import_pyvrp", lambda: (None, None))
    record = limit_record(panel, tmp_path / "elsewhere.json", cpu_model="Another CPU")
    out = tmp_path / "hgs.json"
    capsys.readouterr()
    assert nralns("hgs", "--panel-path", panel, "--limit-record", record, "--limit-key", "T10",
                  "--seeds", 0, "--scale", 1000, "--out", out) == 2
    assert_refused(capsys, "nralns hgs", "Another CPU")
    assert not out.exists()


# ---------------------------------------------------------------------------
# Slim copies (``nralns report slim``): the compact form is chosen by the document's kind
# ---------------------------------------------------------------------------
def slim(doc: Path, root: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Slim ``doc`` (copied under a name with no hint of its kind) into ``root/slim``."""
    monkeypatch.chdir(root)
    (root / "doc.json").write_bytes(doc.read_bytes())
    assert nralns("report", "slim", "--out", "slim", "doc.json") == 0
    return read_json(root / "slim" / "doc.json")


def test_slim_equal_time_document(learned: Path, tmp_path: Path,
                                  monkeypatch: pytest.MonkeyPatch) -> None:
    doc, slimmed = read_json(learned), slim(learned, tmp_path, monkeypatch)
    assert slimmed["_slim"]["parse"] == "et" and slimmed["kind"] == doc["kind"]
    assert slimmed["columns"][:3] == ["instance", "reading", "best_cost"]
    assert sorted((r[0], r[1], r[2]) for r in slimmed["rows"]) == sorted(
        (r["instance_id"], r["reading_seed"], r["rollout"]["terminal"]["best_cost"])
        for r in doc["rows"])


def test_slim_hgs_document(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    row = {"instance_id": 0, "seed": 0, "time_limit_seconds": 17.0,
           "limit_source": {"record_sha256": "0" * 64},
           "model": {"distance_scale": 1000, "build_seconds": 0.1},
           "execution": {"warmup": {"solves": 1}}, "result": {"cost": 15.5},
           "solve": {"num_iterations": 100, "wall_seconds": 17.0, "pyvrp_runtime_seconds": 16.9}}
    doc = {"kind": "hgs_reference_v1", "complete": True, "execution_complete": True,
           "invocation_sha256": "1" * 64,
           "invocation": {"panel": {"id": "TINY", "content_sha256": "2" * 64, "selected_size": 1},
                          "seeds": [0], "time_limits": {"rule": "constant-record", "limit_source": {}},
                          "pyvrp": {"version": "0.12.2"}},
           "rows": [row]}
    path = tmp_path / "hgs.json"
    path.write_text(json.dumps(doc))
    slimmed = slim(path, tmp_path, monkeypatch)
    assert slimmed["_slim"]["parse"] == "hgs"
    assert slimmed["rows"] == [[0, 0, 15.5, 100, 0.1, 17.0, 16.9]]
