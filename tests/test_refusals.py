"""Refusals: a command that refuses a request (a wrong run directory, a tampered panel, a
missing input, an existing output) exits with status 2 and one message on stderr, without
a traceback; any other exception is a defect and keeps its traceback.

The equal-time and HGS hardware-pin refusals are in :mod:`test_equal_time`, the assembly's
refusal of a donor from another backbone in :mod:`test_training`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pipeline import EVALUATE, HEAD, ROLE
from support import assert_refused, nralns, read_json

ROOT = Path(__file__).resolve().parent.parent


def evaluate(run_dir: Path, panel: Path, out: Path, *extra: object) -> int:
    return nralns("evaluate", run_dir, *EVALUATE, "--panel-path", panel, "--no-job-cache",
                  "--out", out, *extra)


def test_evaluate_refuses_a_pretraining_run(pretrain_run: Path, panel: Path, tmp_path: Path,
                                            capsys: pytest.CaptureFixture[str]) -> None:
    assert evaluate(pretrain_run, panel, tmp_path / "eval.json") == 2
    assert_refused(capsys, "nralns evaluate", "is not a solver run")
    assert not (tmp_path / "eval.json").exists()


def test_evaluate_refuses_a_missing_checkpoint(solver_dir: Path, panel: Path, tmp_path: Path,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    assert evaluate(solver_dir, panel, tmp_path / "eval.json", "--epochs", 7) == 2
    assert_refused(capsys, "nralns evaluate", "no checkpoint for epoch 7")


def test_evaluate_refuses_a_tampered_panel(solver_dir: Path, panel: Path, tmp_path: Path,
                                           capsys: pytest.CaptureFixture[str]) -> None:
    doc = read_json(panel)
    doc["instances"][0]["demand"][0] += 1e-6
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(doc))
    assert evaluate(solver_dir, tampered, tmp_path / "eval.json") == 2
    assert_refused(capsys, "nralns evaluate", "digest mismatch")


def test_assemble_check_refuses_a_directory_without_assembly(
        pretrain_run: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert nralns("assemble-check", pretrain_run, "--device", "cpu") == 2
    assert_refused(capsys, "nralns assemble-check", "portfolio_manifest.json")


def test_train_head_refuses_a_missing_parent(tmp_path: Path,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "missing.pt"
    assert nralns("train-head", *ROLE["intensifier"], *HEAD, "--updates", 1, "--init-from", missing,
                  "-o", tmp_path / "head") == 2
    assert_refused(capsys, "nralns train-head", f"checkpoint {missing} does not exist")


def test_select_head_refuses_a_run_without_probe_rows(
        pretrain_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "selected"
    assert nralns("select-head", "--run-dir", pretrain_run, "--out-dir", out) == 2
    assert_refused(capsys, "nralns select-head", "no checkpoint selected: no probe rows")
    assert read_json(out / "selection.json")["handoff"] is False
    assert not (out / "ckpt_selected.pt").exists()


def test_report_refuses_missing_inputs(tmp_path: Path,
                                       capsys: pytest.CaptureFixture[str]) -> None:
    assert nralns("report", "learned-repair", "--data-root", tmp_path) == 2
    assert_refused(capsys, "nralns report", "not found")


def test_a_refusal_exits_2_without_a_traceback(tmp_path: Path) -> None:
    proc = subprocess.run([sys.executable, "-m", "nralns", "report", "table", "headline",
                           "--data-root", str(tmp_path)],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 2, proc.stderr
    assert proc.stderr.startswith("nralns report: error: missing result doc"), proc.stderr
    assert "Traceback" not in proc.stderr


def test_a_defect_keeps_its_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(argv):
        raise RuntimeError("a defect")

    monkeypatch.setattr("nralns.report.cli.main", broken)
    with pytest.raises(RuntimeError, match="a defect"):
        nralns("report", "list")
