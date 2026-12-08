"""``nralns panel``: a uniform panel file is a pure function of its seed, the loader
verifies its content digest, and the CVRPLIB import's parser, XML100 selection rule,
archive pins and capacity rules behave as documented."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pipeline import PANEL
from support import assert_refused, nralns, panel_instances, read_json

from nralns.cli import Refusal
from nralns.panels.cvrplib import (
    XML100_PANEL_ID,
    XML100_SOLUTIONS,
    Refused,
    loader_instance,
    normalize,
    parse_sol_text,
    reach,
    select_xml100,
)
from nralns.panels.format import PanelIntegrityError, load_panel


def build(path: Path, seed: int) -> Path:
    assert nralns("panel", "uniform", path, *PANEL, "--seed", seed) == 0
    return path


def test_same_seed_same_bytes_other_seed_other_instances(tmp_path: Path) -> None:
    a, b, c = (build(tmp_path / f"{name}.json", seed)
               for name, seed in (("a", 5), ("b", 5), ("c", 6)))
    assert a.read_bytes() == b.read_bytes()
    assert read_json(a)["content_sha256"] != read_json(c)["content_sha256"]
    assert read_json(a)["instances"] != read_json(c)["instances"]


def test_round_trip_through_the_loader(panel: Path) -> None:
    doc = read_json(panel)
    loaded = load_panel(panel, device="cpu")
    assert loaded.content_sha256 == doc["content_sha256"]
    assert loaded.reference()["content_sha256"] == doc["content_sha256"]
    assert (loaded.panel_id, loaded.role, loaded.size) == (
        "TINY", "selection-coupled-development", 2)
    # Uniform instances: unit-square coordinates, integer demands 1..9 over Q(10) = 20.
    for inst, raw, stored in zip(loaded.instances, doc["instances"], panel_instances(panel)):
        assert inst.coords.tolist() == raw["coords"] and inst.depot.tolist() == raw["depot"]
        assert inst.demand.tolist() == raw["demand"]
        assert stored.capacity == 20 and all(1 <= q <= 9 for q in stored.demand)
        assert all(0.0 <= x <= 1.0 for xy in raw["coords"] for x in xy)
        # distances are derived at load time
        assert inst.distance.shape == (11, 11)
        assert inst.distance[0, 3].item() == pytest.approx(stored.dist(0, 3), rel=1e-6)


def test_tampered_panel_is_refused(panel: Path, tmp_path: Path) -> None:
    doc = read_json(panel)
    doc["instances"][1]["coords"][0][0] += 1e-6
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(doc, indent=2))
    with pytest.raises(PanelIntegrityError, match="digest mismatch"):
        load_panel(tampered, device="cpu")


def test_solution_time_line_is_ignored() -> None:
    plain = "Route #1: 1 2\nRoute #2: 3\nCost 42\n"
    assert parse_sol_text(plain + "Time 12.5\n", "t") == parse_sol_text(plain, "t")
    for bad in ("Time 1\nTime 2\n", "Time -1\n", "Time x\n"):
        with pytest.raises(Refused):
            parse_sol_text(plain + bad, "t")


def test_xml100_selection_rule() -> None:
    names = [f"XML100_{g}_{i:02d}" for g in ("1111", "1112") for i in range(1, 6)]
    every = set(names)
    assert select_xml100(names, every) == [
        "XML100_1111_01", "XML100_1112_01", "XML100_1111_02", "XML100_1112_02"]
    # a pick whose published solution fails the check is refused
    with pytest.raises(Refusal, match="XML100_1112_01"):
        select_xml100(names, every - {"XML100_1112_01"})
    # a failing instance that is not a pick does not matter
    assert select_xml100(names, every - {"XML100_1112_03"})[1] == "XML100_1112_01"


def test_xml100_refuses_an_unpinned_solutions_archive(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    archive = tmp_path / "solutions.7z"
    archive.write_bytes(b"not a pinned archive")
    out = tmp_path / "panel.json"
    assert nralns("panel", "xml100", out, "--instances-7z", tmp_path / "instances.7z",
                  "--solutions-7z", archive) == 2
    assert_refused(capsys, "nralns panel xml100", f"!= pinned {XML100_SOLUTIONS[1]}")
    assert XML100_PANEL_ID == "XML100_S756v2"
    assert not out.exists()


def test_capacity_rules_on_an_exactly_full_route() -> None:
    """Thirteen unit demands under Q = 13 fill one route exactly. Float32 ratio sums
    exceed 1, so the classical rule (and the learned decoder's float64 rule) cannot
    rebuild the route; the capacity tolerance 0.5/Q can."""
    inst: dict[str, Any] = dict(name="full", Q=13, n=13, demand=[1] * 13,
                                coords=[[0, 0]] + [[i, i % 3] for i in range(1, 14)])
    nz = normalize(inst)
    native = loader_instance(dict(depot=nz["depot"], coords=nz["coords"], demand=nz["demand"]))
    routes = [list(range(1, 14))]
    assert reach(native, routes, inst["demand"], 13) == dict(
        full=1, cl_any=0, cl_all=0, cl_last=0, lr_any=0, lr_all=0, lr_last=0)
    rules = reach(native, routes, inst["demand"], 13, tolerance=True)
    assert (rules["cl_any"], rules["tol_any"], rules["tol_all"], rules["lr_any"]) == (0, 1, 1, 0)
