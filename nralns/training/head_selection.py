"""Checkpoint selection for a one-step-reward intensifier run (the warm start of Section 5.3).

The rule: a probe depth is *valid* iff the first probe row's classical control
separates worst from random removal, ``|t(g_worst - g_rand)| >= 3`` (two-sided); the
run is usable only if at least two depths are valid and depth 0 is among them. The
selected checkpoint is the ``ckpt_update<u>.pt`` whose probe row has the largest
held-out gain ``g_int`` averaged over the valid depths (ties keep the earlier probe).

    nralns select-head --run-dir runs/heads/one_step_s41 --out-dir runs/heads/selected_s41

writes ``selection.json`` (the rule's inputs and outputs) to the output directory and copies
the selected checkpoint to ``ckpt_selected.pt`` beside it (exit code 2 and no copy when no checkpoint can
be selected).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any, cast

from ..cli import Refusal
from ..evaluation.checkpoint import checkpoints_dir
from .heads import _mean

VALIDITY_T = 3.0        # a depth is valid iff |t(g_worst - g_rand)| >= VALIDITY_T
MIN_VALID_STRATA = 2    # fewer valid depths -> the held-out probe is invalid
REQUIRED_STRATUM = 0    # depth 0 must be valid
SELECTION_RULE = (
    "argmax over probes of g_int averaged over the valid depths (a depth is valid iff "
    f"|t(g_worst - g_rand)| >= {VALIDITY_T:g}; at least {MIN_VALID_STRATA} valid depths, "
    f"depth {REQUIRED_STRATUM} among them; ties keep the earlier probe)")


def _f(x: Any) -> float | None:
    """A finite float or None."""
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _probe_rows(run_dir: Path) -> dict[int, dict[str, Any]]:
    """The ``kind == "probe"`` rows of ``stats.jsonl`` by update (the last row per update)."""
    rows: dict[int, dict[str, Any]] = {}
    stats = run_dir / "stats.jsonl"
    if not stats.exists():
        return rows
    for line in stats.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("kind") == "probe" and isinstance(rec.get("update"), int):
            rows[int(rec["update"])] = rec
    return rows


def _probe_depths(run_dir: Path, rows: dict[int, dict[str, Any]]) -> list[int]:
    """The run's probe depths: from ``config.json``, else from the probe-row keys."""
    config = run_dir / "config.json"
    stage_config = (json.loads(config.read_text()).get("stage_config") or {}
                    if config.exists() else {})
    depths = stage_config.get("probe_depths")
    if isinstance(depths, list) and depths:
        return sorted({int(d) for d in depths})
    return sorted({int(m.group(1)) for row in rows.values() for key in row
                   if (m := re.fullmatch(r"probe_d(\d+)_n", key))})


def validity(rows: dict[int, dict[str, Any]], depths: list[int]) -> dict[str, Any]:
    """Per-depth validity of the held-out probe, read from the first probe row.

    The classical controls (worst and random removal) do not depend on the policy, so
    every probe row carries the same values.
    """
    first = rows[min(rows)]
    strata: dict[str, Any] = {}
    for d in depths:
        pre = f"probe_d{d}_"
        t_ctrl = _f(first.get(pre + "t_worst_vs_rand"))
        strata[f"d{d}"] = {
            "depth": d, "n": first.get(pre + "n"),
            "g_worst": _f(first.get(pre + "g_worst_mean")),
            "g_rand": _f(first.get(pre + "g_rand_mean")),
            "t_worst_vs_rand": t_ctrl,
            "valid": t_ctrl is not None and abs(t_ctrl) >= VALIDITY_T,
        }
    valid = [d for d in depths if strata[f"d{d}"]["valid"]]
    ok = len(valid) >= MIN_VALID_STRATA and REQUIRED_STRATUM in valid
    return {"strata": strata, "valid_strata": valid,
            "required_stratum_valid": REQUIRED_STRATUM in valid,
            "status": "VALID" if ok else "INVALID"}


def selection_stat(row: dict[str, Any], depths: list[int]) -> float | None:
    """Mean of the row's held-out ``g_int`` over ``depths`` (None if one is missing)."""
    vals = [_f(row.get(f"probe_d{d}_g_int_mean")) for d in depths]
    if not vals or any(v is None for v in vals):
        return None
    return _mean([v for v in vals if v is not None])


def select_single_run(run_dir: str | Path) -> dict[str, Any]:
    """The selection record of one head-training run (JSON-safe).

    ``handoff`` is false, with a ``refusal`` reason, when the run has no probe rows,
    when the held-out probe is invalid (fewer than two valid depths, or depth 0 not
    valid), or when the selected ``ckpt_update<u>.pt`` is missing.
    """
    path = Path(run_dir)
    rows = _probe_rows(path)
    record: dict[str, Any] = {
        "run_dir": str(path.resolve()), "selection_rule": SELECTION_RULE,
        "selection_basis": None, "selected_update": None, "selected_stat": None,
        # ``instrument`` (the probe-validity block) and ``handoff`` are the recorded key
        # names of the released selection files.
        "selected_ckpt": None, "instrument": None,
        "analysis": {"probe_updates": sorted(rows)},
    }
    if not rows:
        return {**record, "handoff": False, "refusal": f"no probe rows in {path}"}
    depths = _probe_depths(path, rows)
    check = validity(rows, depths)
    valid = check["valid_strata"]
    # With no valid depth the statistic is still traced over all depths (descriptive).
    basis = valid if valid else depths
    stats = {u: selection_stat(row, basis) for u, row in sorted(rows.items())}
    best: int | None = None
    best_stat = -math.inf
    for u, v in stats.items():                    # ties keep the earlier probe
        if v is not None and v > best_stat:
            best, best_stat = u, v
    record.update(
        instrument=check,
        selection_basis=(f"valid strata {valid}" if valid else
                         "all strata (no valid stratum; descriptive only)"),
        analysis={"probe_updates": sorted(rows),
                  "selection_trace": [{"update": u, "stat": v} for u, v in stats.items()]})
    refusal: str | None = None
    if best is not None:
        ckpt = checkpoints_dir(path) / f"ckpt_update{best}.pt"
        record.update(selected_update=best, selected_stat=stats[best],
                      selected_ckpt=str(ckpt.resolve()))
    if check["status"] != "VALID":
        refusal = (f"held-out probe invalid: valid depths {valid} under the two-sided "
                   f"|t(g_worst - g_rand)| >= {VALIDITY_T:g} rule (needs >= "
                   f"{MIN_VALID_STRATA}, depth {REQUIRED_STRATUM} among them); no "
                   "checkpoint selected")
    elif best is None:
        refusal = "no probe row carries every valid stratum's g_int mean"
    elif not Path(cast(str, record["selected_ckpt"])).exists():
        refusal = f"selected checkpoint {record['selected_ckpt']} does not exist"
    return {**record, "handoff": refusal is None, "refusal": refusal}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="nralns select-head",
        description=(
            "Select the checkpoint of a one-step-reward intensifier run on its held-out probes (the "
            "intensifier warm start of Section 5.3, Table 7). The selected probe checkpoint "
            "(ckpt_update<u>.pt) has the largest held-out gain averaged over the valid probe depths; "
            "a depth is valid when its classical control separates worst from random removal "
            "(|t| >= 3), and at least two valid depths, depth 0 among them, are required. Exits with "
            "status 2 and copies nothing when no checkpoint can be selected."))
    ap.add_argument("--run-dir", required=True, type=Path, help="the head-training run (nralns train-head without --horizon-reward) to select from")
    ap.add_argument("--out-dir", required=True, type=Path,
                    help="receives selection.json (the rule's inputs and outputs) and "
                         "ckpt_selected.pt (a copy of the selected checkpoint)")
    args = ap.parse_args(argv)
    rec = select_single_run(args.run_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "selection.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    if not rec["handoff"]:
        raise Refusal(f"no checkpoint selected: {rec['refusal']}")
    shutil.copyfile(rec["selected_ckpt"], args.out_dir / "ckpt_selected.pt")
    print(json.dumps({"selected_update": rec["selected_update"],
                      "selected_stat": rec["selected_stat"],
                      "selection_basis": rec["selection_basis"]}, sort_keys=True))
    return 0
