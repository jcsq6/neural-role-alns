"""The XML100 report reads only documents of panel XML100_S756v2 run with --capacity-tolerance-q.

A synthetic data root holds the XML100 evaluation documents (our solver of the six training runs, regret-2) of a
three-instance panel in the form ``nralns evaluate --capacity-tolerance-q`` writes them: rows suffixed ``+capq``, the
``capacity_tolerance_q`` record. ``report seeds XML100 vs_r2`` reads them; a document of another panel or without the
flag is refused in one line.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from support import assert_refused, nralns

from nralns.report.common import CAPQ, DEPLOYED_RT, REGRET2, SEEDS, SOLVER, XML100

CAPS = [13, 125, 7]


def eval_doc(row: str, costs: list[list[float]], *, panel: str = XML100, capq: bool = True) -> dict:
    doc = {"panel": {"id": panel, "content_sha256": "c" * 64, "selected_size": 3}, "panel_size": 3,
           "seeds": [0, 1], "per_instance": {row + (CAPQ if capq else ""): {"2000": costs}}}
    if capq:
        doc["capacity_tolerance_q"] = {"rule": "...", "slack": "0.5 / Q_j", "capacities": CAPS,
                                       "capacity_sources": {"cvrplib": 3, "default_capacity": 0}}
        doc["capacity_tolerance_q_row_suffix"] = CAPQ
    return doc


def data_root(tmp_path: Path, panel: str = XML100, capq: bool = True) -> Path:
    """The documents of the six runs and regret-2; run 41's solver document has ``panel`` / ``capq``."""
    root = tmp_path / "results"
    d = root / "equal_iterations" / "XML100"
    d.mkdir(parents=True)
    for s in SEEDS:
        costs = [[10.0, 20.0, 30.0 + s / 100], [10.2, 19.8, 30.0]]
        first = s == SEEDS[0]
        doc = eval_doc(SOLVER + DEPLOYED_RT, costs, panel=panel if first else XML100, capq=capq or not first)
        (d / f"solver_s{s}.json").write_text(json.dumps(doc))
    regret2 = eval_doc(REGRET2 + DEPLOYED_RT, [[10.5, 20.4, 30.6], [10.3, 20.2, 30.4]])
    (d / "regret2.json").write_text(json.dumps(regret2))
    return root


def test_reads_the_xml100_panel_with_the_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert nralns("report", "seeds", "XML100", "vs_r2", "--data-root", data_root(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "s41:" in out and "s46:" in out


@pytest.mark.parametrize(("kw", "message"), [
    ({"capq": False}, "not run with --capacity-tolerance-q"),
    ({"panel": "XML100_OTHER"}, f"panel XML100_OTHER != expected {XML100}"),
])
def test_refuses_another_panel_or_no_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str], kw: dict,
                                          message: str) -> None:
    assert nralns("report", "seeds", "XML100", "vs_r2", "--data-root",
                  data_root(tmp_path, kw.get("panel", XML100), kw.get("capq", True))) == 2
    assert_refused(capsys, "nralns report", message)


def test_refuses_a_document_run_with_the_initial_construction_slack(tmp_path: Path,
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    """``--capacity-tolerance-q-initial`` changes every row's start solutions and keeps the row names."""
    root = data_root(tmp_path)
    path = root / "equal_iterations" / "XML100" / "regret2.json"
    doc = json.loads(path.read_text())
    doc["capacity_tolerance_q_initial"] = {"rule": "...", "slack": "0.5 / Q_j", "capacities": CAPS}
    path.write_text(json.dumps(doc))
    assert nralns("report", "seeds", "XML100", "vs_r2", "--data-root", root) == 2
    assert_refused(capsys, "nralns report", "--capacity-tolerance-q-initial")
