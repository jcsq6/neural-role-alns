"""Equal-time sensitivity check on T^100 (Section 5.6, the second protocol): the classical solver gets our measured time
on each instance and is annealed by iteration count.

For each training run: the learned pass is ``nralns equal-time --arm learned --grant-out GRANTS`` (2,000 iterations,
several reading seeds); its grant table holds G_j, the reading-mean elapsed solve time of instance j. The classical pass
is ``nralns equal-time --arm classical --grant-table GRANTS --classical-anneal iteration-budget
--classical-max-iterations 0 --budget 2000`` on the same panel and reading seeds: every reading of instance j runs for
G_j seconds, annealing over 2,000 iterations.

    EQ = mean_j [L_bar_j - C_bar_j(G_j)]

with L_bar_j, C_bar_j the reading means of the terminal best costs; SE = sd(d_j)/sqrt(n), t with n - 1 df, the
two-sided 95% CI, and the number of instances on which the learned solver is cheaper. Negative = learned cheaper.

    nralns report anytime --pair ours_s41.json regret2_s41.json --pair ours_s42.json regret2_s42.json

Without ``--pair`` it reads the six training runs' passes from the data root: ``equal_time/sensitivity/ours_s<d>.json``
(learned), ``regret2_s<d>.json`` (classical) and the grant tables ``grants_s<d>.json``; these are not part of the
shipped result data. A pass must be complete and cover the panel x reading-seed grid; the classical pass must have
consumed exactly the learned pass's grant table, which is read from the path the learned pass recorded or, if that path
does not exist, found by its sha256 among the ``grants_*.json`` beside the learned pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics as st
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..cli import Refusal
from .common import SEEDS, require_inputs
from .stats import t_ppf

ARTIFACT_KIND = "equal_time_eval_v1"
GRANT_KIND = "equal_time_grant_table_v1"


class Invalid(ValueError):
    """A pass that cannot be read (identity, provenance or completeness)."""


def require(cond: bool, message: str) -> None:
    if not cond:
        raise Invalid(message)


def digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def paired(diffs: list[float]) -> dict[str, Any]:
    """Instance-clustered paired statistic (SE = sd/sqrt(n), t with n-1 df, two-sided 95% CI with t_{0.975,n-1})."""
    n = len(diffs)
    if n < 2:
        raise Invalid(f"paired statistic needs >= 2 instances, got {n}")
    mean = math.fsum(diffs) / n
    sd = st.stdev(diffs)
    se = sd / math.sqrt(n)
    df = n - 1
    t = mean / se if se > 0 else math.copysign(math.inf, mean if mean else 1.0)
    t975 = t_ppf(0.975, df)
    return {
        "n": n, "mean": mean, "sd": sd, "se": se, "df": df, "t": t,
        "ci95": [mean - t975 * se, mean + t975 * se],
        "negative_count": sum(1 for d in diffs if d < 0.0),
    }


@dataclass
class Pass:
    path: Path
    arm: str
    panel_size: int
    readings: tuple[int, ...]
    problems: list[str] = field(default_factory=list)
    doc: dict[str, Any] = field(default_factory=dict)
    rows: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    grant_sha: str | None = None
    grants: dict[int, float] = field(default_factory=dict)

    def cost_by_instance(self) -> dict[int, float]:
        by: dict[int, list[float]] = {}
        for (j, _r), row in self.rows.items():
            by.setdefault(j, []).append(float(row["rollout"]["terminal"]["best_cost"]))
        return {j: math.fsum(v) / len(v) for j, v in sorted(by.items())}


def load_pass(path: Path, arm: str, *, panel: dict[str, Any], readings: tuple[int, ...], budget: int,
              grant_source: Pass | None = None) -> Pass:
    """Load one pass; identity violations raise, completeness problems are collected in ``problems``."""
    p = Pass(path=path, arm=arm, panel_size=int(panel["selected_size"]), readings=readings)
    doc = json.loads(path.read_text())
    require(isinstance(doc, dict) and doc.get("kind") == ARTIFACT_KIND, f"{path} is not an {ARTIFACT_KIND} artifact")
    inv = doc.get("invocation")
    require(isinstance(inv, dict) and doc.get("invocation_sha256") == digest(inv),
            f"{path}: invocation digest absent or mismatched")
    assert isinstance(inv, dict)
    require(doc.get("arm") == arm and inv.get("arm") == arm, f"{path}: arm {doc.get('arm')!r} != {arm!r}")
    pan = inv.get("panel") or {}
    require({k: pan.get(k) for k in ("id", "selected_size", "content_sha256")} ==
            {k: panel.get(k) for k in ("id", "selected_size", "content_sha256")},
            f"{path}: panel {pan.get('id')}[0:{pan.get('selected_size')}] differs from the learned pass's")
    require(inv.get("reading_seeds") == list(readings),
            f"{path}: reading seeds {inv.get('reading_seeds')!r} != {list(readings)}")
    require(int(inv.get("budget", -1)) == budget, f"{path}: budget {inv.get('budget')!r} != {budget}")
    if arm == "classical":
        require(inv.get("classical_anneal") == "iteration-budget",
                f"{path}: classical anneal {inv.get('classical_anneal')!r} is not the iteration-budget anneal")
        require(int(inv.get("classical_max_iterations", -1)) == 0,
                f"{path}: classical_max_iterations must be 0 (no ceiling: the grant ends the run)")
    p.doc = doc

    if doc.get("complete") is not True or doc.get("execution_complete") is not True:
        p.problems.append("artifact is not complete/execution_complete")
    rows = doc.get("rows")
    rows = rows if isinstance(rows, list) else []
    expected = {(j, r) for j in range(p.panel_size) for r in readings}
    if len(rows) != len(expected):
        p.problems.append(f"{len(rows)} rows, expected {len(expected)} ({p.panel_size} x {len(readings)})")
    for row in rows:
        key = (int(row.get("instance_id", -1)), int(row.get("reading_seed", -1)))
        if key in p.rows:
            p.problems.append(f"duplicate row {key}")
            continue
        if key not in expected:
            p.problems.append(f"row {key} outside the panel x readings grid")
            continue
        if not math.isfinite(float(row["rollout"]["terminal"]["best_cost"])):
            p.problems.append(f"row {key} has a non-finite terminal cost")
        p.rows[key] = row
    missing = expected - set(p.rows)
    if missing:
        p.problems.append(f"{len(missing)} (instance, reading) rows missing, e.g. {sorted(missing)[:3]}")
    if arm == "learned":
        _check_grant_table(p, doc)
    elif grant_source is not None:
        _check_grant_consumption(p, inv, grant_source)
    return p


def _check_grant_table(p: Pass, doc: dict[str, Any]) -> None:
    """The learned pass's grant table: exported by this pass, one row per instance, G_j = reading-mean elapsed."""
    ref = doc.get("grant_table")
    if not isinstance(ref, dict) or not isinstance(ref.get("path"), str):
        p.problems.append("no exported grant table recorded (--grant-out)")
        return
    gpath = Path(ref["path"])          # as given to --grant-out (a relative path is relative to the cwd)
    if ref.get("rows") != p.panel_size:
        p.problems.append(f"artifact records a {ref.get('rows')}-row grant export, expected {p.panel_size}")
    if not gpath.exists():             # moved with the results: the table beside the pass with the recorded bytes
        gpath = next((q for q in sorted(p.path.parent.glob("grants_*.json")) if file_sha256(q) == ref.get("sha256")),
                     gpath)
    if not gpath.exists():
        p.problems.append(f"grant table {gpath} absent")
        return
    sha = file_sha256(gpath)
    require(sha == ref.get("sha256"), f"{p.path}: grant table {gpath} bytes differ from the recorded sha256")
    grant = json.loads(gpath.read_text())
    require(grant.get("kind") == GRANT_KIND, f"{p.path}: {gpath} is not a grant table")
    require(grant.get("source_artifact_invocation_sha256") == doc["invocation_sha256"],
            f"{p.path}: grant table was not exported by this artifact")
    grows = grant.get("rows") or []
    ids = [int(row["instance_id"]) for row in grows]
    if len(grows) != p.panel_size or sorted(ids) != list(range(p.panel_size)):
        p.problems.append(f"grant table has {len(grows)} rows / not one per instance (expected {p.panel_size})")
        return
    p.grant_sha = sha
    for row in grows:
        j = int(row["instance_id"])
        p.grants[j] = float(row["grant_seconds"])
        elapsed = [float(p.rows[(j, r)]["solve"]["elapsed_seconds"]) for r in p.readings if (j, r) in p.rows]
        if len(elapsed) == len(p.readings):
            mean = sum(elapsed) / len(elapsed)    # equal_time._grant_rows' arithmetic
            require(abs(mean - p.grants[j]) <= 1e-9 * max(1.0, abs(mean)),
                    f"{p.path}: instance {j} grant {p.grants[j]} != reading-mean elapsed {mean}")


def _check_grant_consumption(p: Pass, inv: dict[str, Any], src: Pass) -> None:
    source = (inv.get("grant_source") or {}).get("source") or {}
    if src.grant_sha is None:
        p.problems.append(f"the learned pass {src.path} has no verified grant table")
        return
    require(source.get("sha256") == src.grant_sha, f"{p.path}: consumed grant table is not {src.path}'s exported table")
    for (j, r), row in p.rows.items():
        require(float(row["grant_seconds"]) == src.grants[j],
                f"{p.path}: row {(j, r)} grant {row['grant_seconds']} != the learned pass's G_j {src.grants[j]}")


def eq_read(learned: Pass, classical: Pass) -> dict[str, Any]:
    lc, cc = learned.cost_by_instance(), classical.cost_by_instance()
    require(set(lc) == set(cc), f"{learned.path}/{classical.path}: instance sets differ")
    stat = paired([lc[j] - cc[j] for j in sorted(lc)])
    stat["classical_iterations"] = {
        "median": st.median(int(r["solve"]["iterations_counted"]) for r in classical.rows.values()),
        "min": min(int(r["solve"]["iterations_counted"]) for r in classical.rows.values()),
        "max": max(int(r["solve"]["iterations_counted"]) for r in classical.rows.values())}
    return stat


def read_pair(learned_path: Path, classical_path: Path) -> dict[str, Any]:
    inv = json.loads(learned_path.read_text()).get("invocation") or {}
    panel, readings, budget = inv.get("panel") or {}, tuple(inv.get("reading_seeds") or ()), int(inv.get("budget", -1))
    learned = load_pass(learned_path, "learned", panel=panel, readings=readings, budget=budget)
    classical = load_pass(classical_path, "classical", panel=panel, readings=readings, budget=budget,
                          grant_source=learned)
    for p in (learned, classical):
        require(not p.problems, f"{p.path} is incomplete: " + "; ".join(p.problems))
    pool = (classical.doc["invocation"].get("classical_repair_pool") or {}).get("pool")
    return dict(panel=panel, readings=readings, budget=budget, pool=pool, eq=eq_read(learned, classical))


SENSITIVITY = "equal_time/sensitivity"


def inputs() -> list[str]:
    """The default passes, relative to the data root."""
    return [f"{SENSITIVITY}/{k}_s{d}.json" for d in SEEDS for k in ("ours", "regret2", "grants")]


def run(a) -> int:
    pairs = a.pair
    if not pairs:
        require_inputs("anytime", a.data_root, inputs())
        pairs = [(os.path.join(a.data_root, f"{SENSITIVITY}/ours_s{d}.json"),
                  os.path.join(a.data_root, f"{SENSITIVITY}/regret2_s{d}.json")) for d in SEEDS]
    for lp, cp in pairs:
        try:
            r = read_pair(Path(lp), Path(cp))
        except Invalid as exc:
            raise Refusal(f"anytime: {exc}") from None
        s, it = r["eq"], r["eq"]["classical_iterations"]
        print(f"{Path(lp).name} vs {Path(cp).name} ({r['panel'].get('id')}[0:{s['n']}] x {len(r['readings'])} "
              f"readings, budget {r['budget']}, classical pool {r['pool']}):")
        print(f"  EQ {s['mean']:+.6f} (SE {s['se']:.6f}, t({s['df']}) {s['t']:+.3f}, 95% CI [{s['ci95'][0]:+.6f}, "
              f"{s['ci95'][1]:+.6f}]; learned cheaper on {s['negative_count']}/{s['n']} instances); classical "
              f"iterations within the grant median {it['median']} [{it['min']}, {it['max']}]")
    return 0


def add_parser(sp, common) -> None:
    p = sp.add_parser("anytime", parents=[common], help="equal-time sensitivity check: classical at our per-instance "
                      "time, annealed by iterations", description=__doc__,
                      formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pair", nargs=2, action="append", metavar=("LEARNED", "CLASSICAL"),
                   help="the learned pass and the classical pass run on its grant table (one pair per training run; "
                        "default: the six runs' passes under --data-root)")
    p.set_defaults(run=run)
