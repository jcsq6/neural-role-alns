"""Paper tables, per-run statistics and convergence curves, recomputed from the per-instance costs of the result docs.

Every number comes from ``per_instance`` (the cost of each instance x reading) with the paper's statistic (Section 4.2,
Eqs. (18)-(20)): readings averaged within the instance, the paired per-instance difference D_i, its mean, SE and t,
computed separately in each of the six training runs, then summarized across runs (mean +- sample SD of Gap, the
largest within-run SE, the weakest t).

    nralns report list                         # panels, contrasts, columns, presets
    nralns report table headline               # a preset, as a LaTeX table environment
    nralns report table headline -f md         # ... as markdown
    nralns report table --panels T100 / V1 V2 --contrasts vs_r2 vs_pool --cols gap se t
    nralns report seeds T100 vs_r2             # per-training-run rows
    nralns report seeds int_warm_start abl_vs_dep    # a Table 7 scheme against the final scheme, per run
    nralns report curve T100 --milestones 0.5 0.8 0.9 0.95
    nralns report curve T100 --plot convergence_t100.pdf    # Figure 2; needs matplotlib

Curves read the ``trace`` of the slim docs (best-so-far cost per instance at iterations 0, 100, 150, 200, 300, ...,
2000, reading-averaged; ``slim --traces``). They are snapshots of ONE 2,000-iteration run whose annealing schedule
spans all 2,000 iterations: an early mark is not what a run annealed to that budget would reach.

Equal-time panels (``*_T``) compare at the common limit T(n) of ``equal_time/time_limits.json``: the classical cost is
its run stopped at T; ours is the 2,000-iteration row, except that if any timing reading of an instance exceeds T, its
cost becomes the reading-averaged best-so-far cost at the last logged mark every timing reading had reached by T.
External references at T (HGS, NLNS) use the same solver costs, paired by instance only: their seeds are not ours.
XML378_T is the XML100 prefix HGS ran on; on ALTRB_T only the 1,300 timed instances can be replaced.

``/`` in --panels starts a new row group (a \\midrule). Presets are defaults: every flag overrides them.

Row names of the eval docs are a data format (``<checkpoint>+<cell>[+head_<subset>][+rt<role temperatures>]``):

    ckpt_epoch0+classical_slot_related+rt0.4_14.4_1.0   our solver (intensifier, diversifier, classical Shaw slot) at
                                                         the deployed role temperatures; without +rt...: the training
                                                         role temperatures (diversifier 1.8)
    ckpt_epoch0+classical_slot_int_rel[+rt...]           intensifier swap (its slot given to the classical operator)
    ckpt_epoch0+classical_slot_div_rel[+rt...]           diversifier swap
    ckpt_epoch0+classical_slot_related+head_divrel[...]  intensifier removal (diversifier + Shaw slot remain)
    ckpt_epoch0+classical_slot_related+head_intrel[...]  diversifier removal
    ckpt_epoch0+classical_slot_related+head_intdiv[...]  Shaw slot removal (``shaw-removal``)
    ckpt_epoch0+classical_slot_related_lr+rt...          our solver with learned repair (``learned-repair``)
    ckpt_epoch0+classical_destroy+rt...                  classical destroy with learned repair (``learned-repair``)
    ckpt_epoch0+classical_both                           classical portfolio (cheapest / regret-2 repair draw)
    ckpt_epoch0+classical_regret2                        regret-2 (the strongest classical solver)
"""
from __future__ import annotations

import argparse
import functools
import glob
import hashlib
import json
import math
import os
import statistics as st
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, cast

from ..cli import Refusal
from .common import (
    CAPQ,
    CKPT,
    DEFAULT_DATA_ROOT,
    DEPLOYED_RT,
    PORTFOLIO,
    REGRET2,
    SEEDS,
    SOLVER,
    XML100,
    load_json,
    missing_doc,
    require_capacity_tolerance,
)
from .stats import paired

ROOT = DEFAULT_DATA_ROOT                  # result-data root; set from --data-root by main()

# ======================================================================================================================
# panels: where each role's rows live (paths relative to the data root; {d} = training-run seed)
# ======================================================================================================================
Source = list[tuple[str, str]]            # [(doc path, row)], concatenated over instances (multi-panel populations)


@dataclass
class Panel:
    key: str
    tex: str
    md: str
    n: str
    ids: tuple[str, ...]                  # expected panel id(s), one per concatenated part
    roles: dict[str, Callable[[int], Source]]
    kind: str = "pooled"                  # "pooled": Gap = 100 D/C_base; "pct": mean of per-instance % differences
    note: str = ""                        # printed by `list`: the panel and where the paper reports it
    limit: str = ""                       # equal-time panels: key of T(n) in T_RECORD ("" = equal iterations)
    timed: tuple[str, ...] = ()           # equal-time panels: panel id(s) of our timing docs (see et_timing)
    select: Callable[[], list[int]] | None = None   # equal-time panels: compared instances, in order (None = all)
    capq: bool = False                    # our solver's and the classical docs run with --capacity-tolerance-q


def _one(path: str, row: str) -> Callable[[int], Source]:
    return lambda d: [(path.format(d=d), row)]


def _std(key, tex, md, n, pid, learned_a, learned_b, classical, *, note=""):
    """The solver doc (solver + swaps), the removals doc and one classical doc."""
    return Panel(key, tex, md, n, (pid,), dict(
        solver=_one(learned_a, SOLVER + DEPLOYED_RT),
        swap_int=_one(learned_a, f"{CKPT}+classical_slot_int_rel{DEPLOYED_RT}"),
        swap_div=_one(learned_a, f"{CKPT}+classical_slot_div_rel{DEPLOYED_RT}"),
        rem_int=_one(learned_b, f"{SOLVER}+head_divrel{DEPLOYED_RT}"),
        rem_div=_one(learned_b, f"{SOLVER}+head_intrel{DEPLOYED_RT}"),
        portfolio=_one(classical, PORTFOLIO), regret2=_one(classical, REGRET2)), note=note)


EQ = "equal_iterations"


def _eq(panel: str) -> tuple[str, str, str]:
    """(solver doc, removals doc, classical doc) of an equal-iteration panel directory."""
    return f"{EQ}/{panel}/solver_s{{d}}.json", f"{EQ}/{panel}/removals_s{{d}}.json", f"{EQ}/{panel}/classical.json"


PANELS: dict[str, Panel] = {}
for _p in [
    _std("T100", "$T^{100}$", "T^100", "100", "H_203_100", *_eq("T100"), note="320 x 6 streams, test panel (Tables 5, 6, 8; Figure 2)"),
    _std("V2", "$V_2$", "V_2", "100", "H_6", *_eq("V2"), note="320 x 6, scheme selection (Tables 5, 6)"),
    _std("T50", "$T^{50}$", "T^50", "50", "H_203_50", *_eq("T50"), note="320 x 6, size transfer (Tables 6, 8)"),
    _std("T200", "$T^{200}$", "T^200", "200", "H_203_200", *_eq("T200"), note="320 x 6, size transfer, zero-shot (Tables 6, 8)"),
]:
    PANELS[_p.key] = _p

# V_1 (panel id M_1), deployed temperatures: solver / int-swap / int-removal from the deployed-temperature docs; the
# div-swap and div-removal cells from the training-temperature docs (the diversifier is replaced or removed there, so its
# temperature is inert).
_V1 = f"{EQ}/V1"
PANELS["V1"] = Panel("V1", "$V_1$", "V_1", "100", ("M_1",), dict(
    solver=_one(f"{_V1}/solver_s{{d}}.json", SOLVER + DEPLOYED_RT),
    swap_int=_one(f"{_V1}/solver_s{{d}}.json", f"{CKPT}+classical_slot_int_rel{DEPLOYED_RT}"),
    rem_int=_one(f"{_V1}/removals_s{{d}}.json", f"{SOLVER}+head_divrel{DEPLOYED_RT}"),
    swap_div=_one(f"{_V1}/solver_training_temp_s{{d}}.json", f"{CKPT}+classical_slot_div_rel"),
    rem_div=_one(f"{_V1}/removals_training_temp_s{{d}}.json", f"{SOLVER}+head_intrel"),
    portfolio=_one(f"{_V1}/classical.json", PORTFOLIO + DEPLOYED_RT),
    regret2=_one(f"{_V1}/classical.json", REGRET2 + DEPLOYED_RT)),
    note="320 x 6, scheme screening and diversifier temperature (Tables 5, 6)")
PANELS["T500"] = Panel("T500", "$T^{500}$", "T^500", "500", ("H_203_500",), dict(
    solver=_one(f"{EQ}/T500/solver_s{{d}}.json", SOLVER + DEPLOYED_RT),
    regret2=_one(f"{EQ}/T500/regret2.json", REGRET2), portfolio=_one(f"{EQ}/T500/portfolio.json", PORTFOLIO)),
    note="400 x 3, size transfer, zero-shot (Table 8)")
PANELS["XML100"] = Panel("XML100", "XML100", "XML100", "100", (XML100,), dict(
    solver=_one(f"{EQ}/XML100/solver_s{{d}}.json", SOLVER + DEPLOYED_RT + CAPQ),
    regret2=_one(f"{EQ}/XML100/regret2.json", REGRET2 + DEPLOYED_RT + CAPQ),
    portfolio=_one(f"{EQ}/XML100/portfolio.json", PORTFOLIO + DEPLOYED_RT + CAPQ)),
    kind="pct", capq=True, note="756 x 6, public benchmark, zero-shot (Table 9); --capacity-tolerance-q")


def _x(parts: tuple[str, ...]):
    def solver(d):
        return [(f"{EQ}/X/solver_s{d}_{p}.json", SOLVER + DEPLOYED_RT) for p in parts]

    def cl(name, row):
        return lambda d: [(f"{EQ}/X/{name}_{p}.json", row + DEPLOYED_RT) for p in parts]

    return dict(solver=solver, regret2=cl("regret2", REGRET2), portfolio=cl("portfolio", PORTFOLIO))


# T^100 training-scheme ablation (Table 7): one row per scheme (deployed temperatures, same panel / readings / classical
# row). `solver_ref` is the final scheme's solver on the same panel, the comparator of the abl_vs_dep contrast.
_T100_SOLVER, _, _T100_CLASSICAL = _eq("T100")
_FINAL_SOLVER = _one(_T100_SOLVER, SOLVER + DEPLOYED_RT)
for _p in [
    _std("final", "$H=16$", "Final scheme", "100", "H_203_100", *_eq("T100"),
         note="= T100, the final scheme: reference row of Table 7"),
    _std("int_warm_start", "int.\\ warm start", "Intensifier warm start", "100", "H_203_100",
         "schemes/warm_start/solver_s{d}.json", "schemes/warm_start/removals_s{d}.json", _T100_CLASSICAL,
         note="T^100, one-step-reward intensifier warm start (Table 7)"),
    _std("h1", "$H=1$", "H=1 reward", "100", "H_203_100",
         "schemes/h1/solver_s{d}.json", "schemes/h1/removals_s{d}.json", _T100_CLASSICAL,
         note="T^100, one-step reward H = 1, deployed role temperatures (Table 7)"),
]:
    if _p.key != "final":                 # the reference row has no abl_vs_dep cell ("---")
        _p.roles["solver_ref"] = _FINAL_SOLVER
    PANELS[_p.key] = _p
# H = 1 at the training temperature (diversifier 1.8): both solvers without role temperatures; the final scheme's
# row is its regeneration at the training temperature.
PANELS["h1_training_temp"] = Panel("h1_training_temp", "One-step reward ($H=1$), training temp.",
                                   "H=1 reward, training temperatures", "100", ("H_203_100",), dict(
    solver=_one("schemes/h1/solver_training_temp_s{d}.json", SOLVER),
    solver_ref=_one("schemes/h16/solver_training_temp_s{d}.json", SOLVER)),
    note="T^100, H = 1 against the final scheme at the training role temperatures (Section 5.3)")

PANELS["X"] = Panel("X", "X ($n\\le500$)", "X (n<=500)", "100--490", ("X_S1", "X_S2"), _x(("X_S1", "X_S2")),
                    kind="pct", note="68 x 4, public benchmark, zero-shot (Table 9)")
PANELS["Xbig"] = Panel("Xbig", "X ($n>500$)", "X (n>500)", "501--1000", ("X_S3a", "X_S3b"), _x(("X_S3a", "X_S3b")),
                       kind="pct", note="32 x 4, extrapolation (Table 9)")

# equal time at T (the time limits, our timing readings, the classical runs at T)
T_RECORD = "equal_time/time_limits.json"
ET_POOL = {"regret2": "regret2", "portfolio": "mix"}        # classical role -> repair pool of its doc
EXTERNAL = ("hgs", "hgs_alt", "nlns")             # roles with their own seeds: paired with ours by instance only
HGS_ARM = {"s1e6": (1_000_000, False), "s1e4": (10_000, False), "off": (1, True)}   # (distance scale, official metric)
# panel id of a timing doc -> its name in equal_time/timing/
TIMING_NAME = {"H_203_100": "T100", "H_203_200": "T200", XML100: "XML100", "ALTR100_S300": "nlns_S300",
               "ALTR100_R1000": "nlns_R1000"}


def _hgs(key: str, headline: str, other: str) -> dict[str, Callable[[int], Source]]:
    """The reported HGS arm (uniform panels: the one with the lower mean cost; XML100: s1e4) and the other one."""
    return {r: _one(f"external/hgs/{key}_{arm}.json", arm) for r, arm in (("hgs", headline), ("hgs_alt", other))}


for _k, _tex, _md, _n, _pid, _lim, _dir, _kind, _note in [
    ("T100_T", "$T^{100}$", "T^100", "100", "H_203_100", "n100", "T100", "pooled",
     "T^100 at T(100): regret-2, classical portfolio, HGS (Tables 10, 11)"),
    ("T200_T", "$T^{200}$", "T^200", "200", "H_203_200", "n200", "T200", "pooled",
     "T^200 at T(200): regret-2, HGS (Tables 10, 11)"),
    ("XML100_T", "XML100", "XML100", "100", XML100, "XML100", "XML100", "pct",
     "XML100 at its T: regret-2 (Table 10); --capacity-tolerance-q"),
]:
    _capq = _k == "XML100_T"
    _roles = dict(solver=_one(f"{EQ}/{_dir}/solver_s{{d}}.json", SOLVER + DEPLOYED_RT + (CAPQ if _capq else "")),
                  regret2=_one(f"equal_time/regret2_{_dir}.json", "T"))
    if _k == "T100_T":
        _roles["portfolio"] = _one("equal_time/portfolio_T100.json", "T")
    if _k != "XML100_T":                  # HGS ran on the first 378 XML100 instances only: see XML378_T
        _roles |= _hgs(_dir, "s1e6", "s1e4")
    PANELS[_k] = Panel(_k, _tex, f"{_md} at T", _n, (_pid,), _roles, kind=_kind, limit=_lim, timed=(_pid,),
                       capq=_capq, note=_note)
PANELS["XML378_T"] = replace(
    PANELS["XML100_T"], key="XML378_T", md="XML100[0:378] at T", select=lambda: list(range(378)),
    roles=PANELS["XML100_T"].roles | _hgs("XML100", "s1e4", "off"),
    note="XML100 at its T, the 378 instances HGS ran on (one per generator group): HGS (Table 11); our solver with "
         "--capacity-tolerance-q")


# NLNS at T. The 10,000-instance 100-customer test set is evaluated in 32 parts (instance id = position in the
# concatenation); S300 and R1000 are its timed subsets (panel file parent_index -> instance id).
@functools.cache
def panel_file(pid: str) -> dict:
    with open(os.path.join(ROOT, f"panels/{pid}.json")) as fh:
        return json.load(fh)


@functools.cache
def altr_report() -> list[dict]:
    with open(os.path.join(ROOT, "panels/nlns_test_set_shards.json")) as fh:
        return json.load(fh)["altr_shards"]


def parent_ids(pid: str) -> list[int]:
    return [int(it["parent_index"]) for it in panel_file(pid)["instances"]]


ALTR = tuple(f"ALTR100_10K_p{i:02d}" for i in range(32))
N_ALTR = 10_000
for _k, _tex, _mode, _timed, _sel, _note in [
    ("ALTRB_T", "Batch search", "batch", ("ALTR100_S300", "ALTR100_R1000"), None,
     "NLNS set, 10,000 instances, NLNS batch search at the set limit (Section 5.8)"),
    ("ALTRS_T", "Single-instance search", "single", ("ALTR100_S300",), lambda: parent_ids("ALTR100_S300"),
     "300 instances of the NLNS set at T(100), NLNS single-instance search (Section 5.8)"),
]:
    PANELS[_k] = Panel(_k, _tex, f"NLNS set ({_mode}) at T", "100", ALTR, dict(
        solver=lambda d: [(f"{EQ}/nlns_test_set/solver_s{d}_part{q:02d}.json", SOLVER + DEPLOYED_RT)
                          for q in range(len(ALTR))],
        nlns=_one(f"external/nlns/{_mode}", _mode)),
        limit="n100", timed=_timed, select=_sel, note=_note)

# ======================================================================================================================
# contrasts: a - b, normalized by the panel mean of `norm` (pooled) or per instance (pct). Negative favours `a` for the
# solver comparisons; role effects are written so that positive = the learned head lowers cost, and are normalized by
# the full solver (their own baseline, Eq. (20) with C_base = the full portfolio).
# ======================================================================================================================
@dataclass
class Contrast:
    key: str
    a: str
    b: str
    norm: str
    tex: str
    md: str
    group: str = ""                       # LaTeX: optional spanning header above `tex` (consecutive equal groups merge)
    optional: bool = False                # a panel without the cells renders "---" instead of failing


CONTRASTS = {c.key: c for c in [
    Contrast("vs_r2", "solver", "regret2", "regret2", "vs.\\ regret-2", "vs regret-2"),
    Contrast("vs_pool", "solver", "portfolio", "portfolio", "vs.\\ classical portfolio", "vs portfolio"),
    Contrast("vs_hgs", "solver", "hgs", "hgs", "vs.\\ HGS", "vs HGS"),
    Contrast("vs_hgs_alt", "solver", "hgs_alt", "hgs_alt", "vs.\\ HGS (other arm)", "vs HGS (other distance arm)"),
    Contrast("vs_nlns", "solver", "nlns", "nlns", "vs.\\ NLNS", "vs NLNS"),
    Contrast("pool_vs_r2", "portfolio", "regret2", "regret2", "portfolio vs.\\ regret-2", "portfolio vs regret-2"),
    Contrast("swap_int", "swap_int", "solver", "solver", "Swap", "int swap", "Intensifier"),
    Contrast("rem_int", "rem_int", "solver", "solver", "Removal", "int removal", "Intensifier"),
    Contrast("swap_div", "swap_div", "solver", "solver", "Swap", "div swap", "Diversifier"),
    Contrast("rem_div", "rem_div", "solver", "solver", "Removal", "div removal", "Diversifier"),
    # scheme ablation (rows = schemes): cost against the final scheme and against regret-2, under one header
    Contrast("abl_vs_dep", "solver", "solver_ref", "solver_ref", "$H=16$", "vs final", "Cost vs", optional=True),
    Contrast("abl_vs_r2", "solver", "regret2", "regret2", "regret-2", "vs regret-2", "Cost vs"),
]}

# ======================================================================================================================
# data access + identity checks
# ======================================================================================================================
_DOCS: dict[str, dict] = {}


class DataError(Refusal):
    """Missing or inconsistent result data."""


def doc(path: str) -> dict:
    if path not in _DOCS:
        p = os.path.join(ROOT, path)
        if not os.path.exists(p):
            raise DataError(str(missing_doc(p)))
        _DOCS[path] = load_json(p)
    return _DOCS[path]


def costs(src: Source, budget: int, ids: tuple[str, ...], capq: bool = False) -> tuple[list[float], list[tuple]]:
    """Reading-averaged per-instance cost, concatenated over the source parts; plus each part's pairing identity.
    ``capq``: the docs must have been run with --capacity-tolerance-q (else without it)."""
    out: list[float] = []
    ident = []
    for (path, row), pid in zip(src, ids, strict=True):
        dd = doc(path)
        pan = dd.get("panel", {})
        if pan.get("id") != pid:
            raise DataError(f"{path}: panel {pan.get('id')} != expected {pid}")
        require_capacity_tolerance(path, dd, capq)
        pi = dd["per_instance"]
        if row not in pi:
            raise DataError(f"{path}: no row {row!r} (has {sorted(pi)})")
        if str(budget) not in pi[row]:
            raise DataError(f"{path}: row {row!r} has no budget {budget} (has {sorted(pi[row], key=int)})")
        runs = pi[row][str(budget)]                       # [reading][instance]
        if len({len(r) for r in runs}) != 1 or len(runs[0]) != dd["panel_size"]:
            raise DataError(f"{path}: ragged per_instance for {row!r} @ {budget}")
        out += [st.fmean(v) for v in zip(*runs)]
        ident.append((pan.get("content_sha256"), tuple(dd.get("seeds", ()))))
    return out, ident


def limit_T(key: str) -> tuple[float, set[str]]:
    """T(n) in seconds for a T_RECORD key, and the sha256 of every limit record shipped beside it
    (equal_time/time_limits*.json) that gives the key the same final T. A classical or HGS doc pins the record its run
    read by sha256; a run whose record lists other panels as served by the key (the same T) pins its own file."""
    with open(os.path.join(ROOT, T_RECORD), "rb") as fh:
        k = json.loads(fh.read())["keys"][key]
    if k["status"] != "final":
        raise DataError(f"{T_RECORD}: key {key} is {k['status']!r}, not final")
    T, shas = float(k["T_seconds"]), set()
    for path in sorted(glob.glob(os.path.join(ROOT, os.path.dirname(T_RECORD), "time_limits*.json"))):
        with open(path, "rb") as fh:
            raw = fh.read()
        kk = json.loads(raw).get("keys", {}).get(key) or {}
        if kk.get("status") == "final" and float(kk.get("T_seconds", -1)) == T:
            shas.add(hashlib.sha256(raw).hexdigest())
    return T, shas


def et_rows(path: str, pid: str, arm: str, want: dict, capq: bool) -> tuple[dict, dict[int, list[dict]]]:
    """Identity-checked rows of a slim equal-time doc -> (doc, {instance: [row dict per reading]})."""
    dd = doc(path)
    inv = dd["invocation"]
    got = dict(arm=dd["arm"], complete=dd["complete"] and dd["execution_complete"], panel=inv["panel"]["id"],
               **{k: inv.get(k) for k in want})
    exp = dict(arm=arm, complete=True, panel=pid, **want)
    if got != exp:
        raise DataError(f"{path}: identity {got} != {exp}")
    require_capacity_tolerance(path, dd, capq)
    by: dict[int, list[dict]] = {}
    for r in dd["rows"]:
        row = dict(zip(dd["columns"], r, strict=True))
        by.setdefault(int(row["instance"]), []).append(row)
    seeds = sorted(inv["reading_seeds"])
    if (sorted(by) != list(range(inv["panel"]["selected_size"]))
            or any(sorted(r["reading"] for r in v) != seeds for v in by.values())):
        raise DataError(f"{path}: rows are not the full instance x reading grid")
    return dd, by


def et_timing(panel: Panel, d: int) -> list[tuple[str, dict, dict[int, list[dict]]]]:
    """Our timing docs of training run d: [(timing panel id, doc, {instance index in the solver row: rows})]. A timing
    panel that is not the evaluation panel is a subset of it, mapped through its parent_index."""
    out, seen = [], set()
    for pid in panel.timed:
        dd, by = et_rows(f"equal_time/timing/{TIMING_NAME.get(pid, pid)}_s{d}.json", pid, "learned",
                         dict(budget=2000, role_temps=[0.4, 14.4, 1.0], classical_slots=[2]), panel.capq)
        if pid not in panel.ids:
            ids = parent_ids(pid)
            if len(ids) != len(by):
                raise DataError(f"timing panel {pid}: {len(by)} timed instances != {len(ids)} in the panel file")
            by = {ids[j]: rows for j, rows in by.items()}
        if seen & set(by):
            raise DataError(f"{panel.key}: instances timed twice: {sorted(seen & set(by))[:5]}")
        seen |= set(by)
        out.append((pid, dd, by))
    return out


def et_classical(panel: Panel, role: str, d: int) -> tuple[dict, dict[int, list[dict]]]:
    T, shas = limit_T(panel.limit)
    ((path, _),) = panel.roles[role](d)
    dd, by = et_rows(path, panel.ids[0], "classical",
                     dict(classical_anneal="elapsed-fraction", pool=ET_POOL[role]), panel.capq)
    ls = dd["invocation"]["limit_source"] or {}
    if ls.get("record_sha256") not in shas or (ls.get("key"), ls.get("T_seconds")) != (panel.limit, T):
        raise DataError(f"{path}: limit_source {ls} is not a shipped limit record ({T_RECORD}) with key {panel.limit} "
                        f"T {T}")
    return dd, by


def et_digest(panel: Panel, parts: list[str]) -> str:
    """Content digest of the evaluation panel; for the sharded set, each shard is checked and the parent's returned."""
    if panel.ids != ALTR:
        (digest,) = parts
        return digest
    rep = altr_report()
    if [(r["id"], r["content_sha256"]) for r in rep] != list(zip(ALTR, parts, strict=True)):
        raise DataError(f"{panel.key}: shard ids / digests differ from panels/nlns_test_set_shards.json")
    (parent,) = {r["parent_content_sha256"] for r in rep}
    return parent


@dataclass
class External:
    cost: list[float]                     # run-averaged cost of each compared instance, in the panel's order
    digest: str
    time: float | None = None             # median time per instance; None: no per-instance time (NLNS batch)
    its: float | None = None              # median iterations (HGS)
    batch_s: list[float] = field(default_factory=list)      # NLNS batch: total time of each run
    batch_its: list[float] = field(default_factory=list)    # NLNS batch: iterations of each run, mean over processes


def ext_hgs(panel: Panel, path: str, arm: str) -> External:
    T, shas = limit_T(panel.limit)
    dd = doc(path)
    inv, u, tl = dd["invocation"], dd["uniform"], dd["invocation"]["time_limits"]
    ls = tl["limit_source"]
    scale, official = HGS_ARM[arm]
    got = dict(complete=dd["complete"] and dd["execution_complete"], panel=inv["panel"]["id"], seeds=inv["seeds"],
               rule=tl["rule"], limit=(ls["record_sha256"] in shas, ls["key"], ls["T_seconds"]),
               rows=(u["record_sha256"] == ls["record_sha256"], u["time_limit_seconds"]), warmup=u["warmup_solves"],
               arm=(u["distance_scale"], u["distance"] == "official"), pyvrp=inv["pyvrp"])
    exp = dict(complete=True, panel=panel.ids[0], seeds=[0, 1, 2, 3], rule="constant-record",
               limit=(True, panel.limit, T), rows=(True, T), warmup=1, arm=(scale, official), pyvrp="0.12.2")
    if got != exp:
        raise DataError(f"{path}: identity {got} != {exp}")
    rows = [dict(zip(dd["columns"], r, strict=True)) for r in dd["rows"]]
    n = inv["panel"]["selected_size"]
    if sorted((r["instance"], r["seed"]) for r in rows) != [(j, k) for j in range(n) for k in range(4)]:
        raise DataError(f"{path}: rows are not the full instance x seed grid")
    by: dict[int, list[float]] = {}
    for r in rows:
        by.setdefault(r["instance"], []).append(r["cost"])
    return External([st.fmean(by[j]) for j in range(n)], inv["panel"]["content_sha256"],
                    st.median(r["wall"] for r in rows), st.median(r["iterations"] for r in rows))


def _read_lines(path: str) -> list[str]:
    p = os.path.join(ROOT, path)
    if not os.path.exists(p):
        raise DataError(str(missing_doc(p)))
    with open(p) as fh:
        return [ln for ln in fh.read().splitlines() if ln.strip()]


def nlns_batch_limit(T: float) -> int:
    """The set-level limit (s): N_ALTR instances at T each over our 14 parallel rollouts."""
    return math.ceil(N_ALTR * T / 14)


def ext_nlns(panel: Panel, path: str, mode: str) -> External:
    """Three NLNS runs, run-averaged per instance. Batch: results.txt (instance id, cost). Single: the timing log (its
    final_cost is the results.txt cost), without the warm-up solves. All runs are used (none was start-up-affected)."""
    T, _ = limit_T(panel.limit)
    runs: list[dict[int, float]] = []
    if mode == "batch":
        secs, its = [], []
        for r in (1, 2, 3):
            recs = [json.loads(x) for x in _read_lines(f"{path}/timing_run{r}.jsonl")]
            (tot,) = [x for x in recs if x["kind"] == "batch_total"]
            if (tot["lns_timelimit"], tot["nb_instances"]) != (nlns_batch_limit(T), N_ALTR):
                raise DataError(f"{path} run {r}: limit / instances {tot} != {nlns_batch_limit(T)} / {N_ALTR}")
            secs.append(tot["total_runtime_s"])
            its.append(st.fmean(x["nb_iterations"] for x in recs if x["kind"] == "batch_process"))
            rows = [x.split(",") for x in _read_lines(f"{path}/results_run{r}.txt")]
            runs.append({int(i): float(c) for i, c in rows})
            if len(rows) != N_ALTR or sorted(runs[-1]) != list(range(N_ALTR)):
                raise DataError(f"{path} run {r}: results ids are not 0..{N_ALTR - 1} exactly once")
        return External([st.fmean(x[j] for x in runs) for j in range(N_ALTR)], altr_report()[0]["parent_content_sha256"],
                        batch_s=secs, batch_its=its)
    # single: five chunk files of 60 instances, in S300 order
    n, digest = 300, altr_report()[0]["parent_content_sha256"]
    pos = {f"altr100_s196_n300_c{k}.pkl": 60 * k for k in range(5)}
    dur: list[float] = []
    for r in (1, 2, 3):
        recs = [x for x in map(json.loads, _read_lines(f"{path}/timing_run{r}.jsonl"))
                if x["kind"] == "single" and x["warmup"] is False]
        flags = {(x["lns_timelimit"], x["lns_reheating_nb"], x["lns_nb_cpus"], x["warm_timer"], x["worker_burnin"])
                 for x in recs}
        if flags != {(T, 5, 10, True, True)}:
            raise DataError(f"{path}/timing_run{r}: flags {flags}")
        idx = [pos[os.path.basename(x["instance_path"])] + x["pkl_instance_id"] for x in recs]
        if sorted(idx) != list(range(n)):
            raise DataError(f"{path}/timing_run{r}: records do not cover the {n} instances exactly once")
        runs.append({j: float(x["final_cost"]) for j, x in zip(idx, recs)})
        dur += [x["duration_s"] for x in recs]
    return External([st.fmean(x[j] for x in runs) for j in range(n)], digest, st.median(dur))


@functools.cache
def external(panel_key: str, role: str) -> External:
    panel = PANELS[panel_key]
    ((path, arm),) = panel.roles[role](SEEDS[0])          # shared by the six training runs
    return (ext_nlns if role == "nlns" else ext_hgs)(panel, path, arm)


def et_solver(panel: Panel, d: int) -> tuple[list[float], tuple]:
    """Our reading-averaged cost at T for every instance of the evaluation panel, with the over-limit replacement."""
    T, _ = limit_T(panel.limit)
    src = panel.roles["solver"](d)
    v, ident = costs(src, 2000, panel.ids, panel.capq)
    (seeds,) = {s for _, s in ident}
    digest = et_digest(panel, [x for x, _ in ident])
    where = [(path, row, j) for path, row in src for j in range(doc(path)["panel_size"])]
    # ``attempt``: the recorded key naming the evaluated run directory.
    (attempt,) = {doc(path)["attempt"] for path, _ in src}
    for pid, tt, by in et_timing(panel, d):
        inv = tt["invocation"]
        whole = pid in panel.ids
        want = digest if whole else panel_file(pid)["content_sha256"]
        if (inv["attempt"], inv["panel"]["content_sha256"]) != (attempt, want) or (whole and len(by) != len(v)):
            raise DataError(f"{src[0][0]}: timing doc is for another run or panel ({inv['attempt']}, {inv['panel']})")
        for j, rows in by.items():
            if all(r["elapsed"] <= T for r in rows):
                continue
            done = min(max((m for m, e in zip(tt["marks"], r["mark_elapsed"]) if e <= T), default=0) for r in rows)
            path, row, i = where[j]
            ev = doc(path)
            if "trace" not in ev:
                raise DataError(f"{path}: no trace (slim with --traces); instance {i} exceeds T")
            tr = ev["trace"][row]
            k = max((k for k, m in enumerate(tr["marks"]) if 0 < m <= done), default=None)
            if k is None:
                raise DataError(f"{path}: instance {i} reached no logged mark by T")
            v[j] = tr["cost"][i][k]
    return v, (digest, len(seeds))


def et_costs(panel: Panel, role: str, d: int, budget: int) -> tuple[list[float], list[tuple]]:
    """Reading-averaged cost at T of each compared instance. Streams differ between the arms, so pairing identity =
    panel digest and number of readings (None for an external solver: its runs are not our readings)."""
    if budget != 2000:
        raise DataError(f"{panel.key}: equal-time panels use our 2,000-iteration row (budget {budget} requested)")
    if role in EXTERNAL:
        x = external(panel.key, role)
        return x.cost, [(x.digest, None)]
    if role == "solver":
        v, ident = et_solver(panel, d)
    else:
        dd, by = et_classical(panel, role, d)
        v = [st.fmean(r["best_cost"] for r in by[j]) for j in range(len(by))]
        ident = (dd["invocation"]["panel"]["content_sha256"], len(dd["invocation"]["reading_seeds"]))
    return ([v[j] for j in panel.select()] if panel.select else v), [ident]


def same_pairing(*idents: list[tuple]) -> bool:
    """Same panel digest (and readings, where a role has them) in every part."""
    return len({len(x) for x in idents}) == 1 and all(
        len({p[0] for p in part}) == 1 and len({p[1] for p in part if p[1] is not None}) == 1 for part in zip(*idents))


def et_info(panel: Panel, comparator: str) -> dict:
    """Limit, realized times and iteration counts over the compared instances' rollouts (ours: all six runs, timed
    instances only)."""
    T, _ = limit_T(panel.limit)
    keep = set(panel.select()) if panel.select else None
    ours = [r["elapsed"] for d in SEEDS for _, _, by in et_timing(panel, d)
            for j, rows in by.items() if keep is None or j in keep for r in rows]
    out = dict(T=T, ours_time=st.median(ours), over=sum(e > T for e in ours), n_ours=len(ours))
    if comparator in EXTERNAL:
        x = external(panel.key, comparator)
        return out | dict(cl_time=x.time, cl_its=x.its)
    cl = [r for j, rows in et_classical(panel, comparator, SEEDS[0])[1].items() if keep is None or j in keep
          for r in rows]
    return out | dict(cl_time=st.median(r["elapsed"] for r in cl), cl_its=st.median(r["iterations"] for r in cl))


def role_costs(panel: Panel, role: str, d: int, budget: int) -> tuple[list[float], list[tuple]]:
    if panel.limit:
        return et_costs(panel, role, d, budget)
    return costs(panel.roles[role](d), budget, panel.ids, panel.capq)


# ======================================================================================================================
# statistics
# ======================================================================================================================
@dataclass
class Stat:
    mean: float           # D-bar (cost units; for pct panels, the mean per-instance % difference)
    se: float             # SE of the mean (cost units / %)
    t: float
    n: int
    norm: float           # panel mean of the normalizer (pooled kind); nan for pct
    gap: float            # % (pooled: 100 D-bar / C-bar_norm; pct: = mean)
    gap_se: float


def stat(panel: Panel, c: Contrast, d: int, budget: int) -> Stat:
    for r in (c.a, c.b, c.norm):
        if r not in panel.roles:
            raise DataError(f"panel {panel.key} has no {r!r} cell (needed by contrast {c.key})")
    (a, ia), (b, ib), (z, iz) = (role_costs(panel, r, d, budget) for r in (c.a, c.b, c.norm))
    if not same_pairing(ia, ib, iz) or not len(a) == len(b) == len(z):
        raise DataError(f"{panel.key} {c.key} s{d}: unpaired docs (panel digest / reading seeds differ): {ia} {ib} {iz}")
    if panel.kind == "pct":
        diffs = [100.0 * (x - y) / w for x, y, w in zip(a, b, z)]
        m, se, t = paired(diffs)
        return Stat(m, se, t, len(diffs), math.nan, m, se)
    m, se, t = paired([x - y for x, y in zip(a, b)])
    zb = st.fmean(z)
    return Stat(m, se, t, len(a), zb, 100.0 * m / zb, 100.0 * se / zb)


@dataclass
class Agg:
    per: dict[int, Stat]
    info: dict = field(default_factory=dict)      # equal-time panels: et_info
    gap: float = field(init=False)
    gap_sd: float = field(init=False)
    cost: float = field(init=False)
    cost_sd: float = field(init=False)

    def __post_init__(self):
        g = [s.gap for s in self.per.values()]
        m = [s.mean for s in self.per.values()]
        self.gap, self.gap_sd = st.fmean(g), (st.stdev(g) if len(g) > 1 else math.nan)
        self.cost, self.cost_sd = st.fmean(m), (st.stdev(m) if len(m) > 1 else math.nan)

    @property
    def weakest(self) -> Stat:        # the run whose t is closest to zero
        return min(self.per.values(), key=lambda s: abs(s.t))


def aggregate(panel, c, budget) -> Agg:
    return Agg({d: stat(panel, c, d, budget) for d in SEEDS},
               et_info(panel, c.b) if panel.limit else {})


def _info(key: str, fmt: str):
    return lambda a, p, dp, tex: "--" if a.info.get(key) is None else format(a.info[key], fmt)


# ======================================================================================================================
# columns: name -> (tex header, md header, cell formatter); dp = decimals for % / cost units
# ======================================================================================================================
def _pm(x, sd, dp, tex):
    return f"${x:+.{dp}f} \\pm {sd:.{dp}f}$" if tex else f"{x:+.{dp}f} ± {sd:.{dp}f}"


def _rng(lo, hi, dp, tex):
    lo, hi = sorted((lo, hi), key=abs)
    return f"${lo:+.{dp}f}$ to ${hi:+.{dp}f}$" if tex else f"{lo:+.{dp}f} to {hi:+.{dp}f}"


def _num(x, dp, tex, sign=True):
    s = f"{x:+.{dp}f}" if sign else f"{x:.{dp}f}"
    return f"${s}$" if tex else s


COLUMNS: dict[str, tuple[str, str, Callable[[Agg, Panel, int, bool], str]]] = {
    "gap": ("Gap (\\%)", "Gap %", lambda a, p, dp, tex: _pm(a.gap, a.gap_sd, dp, tex)),
    "gaprange": ("Gap range (\\%)", "Gap range %",
                 lambda a, p, dp, tex: _rng(min(s.gap for s in a.per.values()), max(s.gap for s in a.per.values()), dp, tex)),
    "cost": ("$\\overline D$", "D-bar", lambda a, p, dp, tex: _pm(a.cost, a.cost_sd, dp + 1, tex)),
    "costrange": ("$\\overline D$ range", "D-bar range",
                  lambda a, p, dp, tex: _rng(min(s.mean for s in a.per.values()), max(s.mean for s in a.per.values()), dp + 1, tex)),
    "se": ("max SE (\\%)", "max SE %", lambda a, p, dp, tex: _num(max(s.gap_se for s in a.per.values()), dp, tex, False)),
    "secost": ("max SE", "max SE", lambda a, p, dp, tex: _num(max(s.se for s in a.per.values()), dp + 1, tex, False)),
    "t": ("$t$ (weakest)", "t (weakest)", lambda a, p, dp, tex: _num(a.weakest.t, 1, tex)),
    "sig": ("$|t|\\ge3$", "|t|>=3",
            lambda a, p, dp, tex: f"{sum(abs(s.t) >= 3 and (s.mean > 0) == (a.cost > 0) for s in a.per.values())}/{len(a.per)}"),
    "base": ("$\\overline C_{\\mathrm{base}}$", "C-bar base",
             lambda a, p, dp, tex: "--" if p.kind == "pct" else _num(st.fmean(s.norm for s in a.per.values()), 2, tex, False)),
    "inst": ("$I$", "I", lambda a, p, dp, tex: str(next(iter(a.per.values())).n)),
    # equal-time panels only
    "limit": ("$T$ (s)", "T (s)", _info("T", "g")),
    "ourtime": ("Ours (s)", "ours, median s", _info("ours_time", ".1f")),
    "cltime": ("Classical (s)", "classical, median s", _info("cl_time", ".1f")),
    "clits": ("Classical it.", "classical, median iterations", _info("cl_its", ",.0f")),
    "exttime": ("Comparator (s)", "comparator, median s", _info("cl_time", ".1f")),
    "hgsits": ("HGS it.", "HGS, median iterations", _info("cl_its", ",.0f")),
    "over": ("Over limit", "our rollouts over T",
             lambda a, p, dp, tex: f"{a.info['over']}/{a.info['n_ours']}" if a.info else "--"),
}
SHORT_TEX = {"gap": "Gap", "se": "SE", "t": "$t$", "gaprange": "Range", "costrange": "Range"}  # compact headers

PRESETS: dict[str, dict[str, Any]] = {
    "headline": dict(panels=["T100", "/", "V1", "V2"], contrasts=["vs_r2", "vs_pool"], cols=["gap", "se", "t"],
                     budgets=[2000], label="tab:headline", show_n=False,
                     caption="Solver against classical ALNS at 2,000 iterations. Gap: mean $\\pm$ SD over six training "
                             "runs (negative favors the solver). Max SE: largest within-run standard error. $t$: weakest "
                             "within-run statistic. $V_1$ and $V_2$ were used for scheme selection."),
    "roles": dict(panels=["T100", "/", "V1", "V2", "/", "T50", "T200"],
                  contrasts=["swap_int", "rem_int", "swap_div", "rem_div"], cols=["gap", "t"], budgets=[2000],
                  label="tab:roles", show_n=False, compact=True,
                  caption="Per-head role tests at 2,000 iterations. Gap: \\% of the full solver's panel mean, mean "
                          "$\\pm$ SD over six training runs. Positive means the head lowers cost. $t$: weakest "
                          "within-run statistic. $V_1$ and $V_2$ were used for scheme and temperature selection "
                          "(Table~\\ref{tab:panels}); the $T$ panels are held out."),
    "sizes": dict(panels=["T50", "T100", "T200", "T500"], contrasts=["vs_r2", "vs_pool"], cols=["gap", "se", "t"],
                  budgets=[2000], label="tab:sizes",
                  caption="Solver against classical ALNS across instance sizes at 2,000 iterations. The heads were "
                          "trained at $n=100$; $T^{200}$ and $T^{500}$ are zero-shot. Columns as in "
                          "Table~\\ref{tab:headline}."),
    "benchmarks": dict(panels=["XML100", "X", "/", "Xbig"], contrasts=["vs_r2"], cols=["gap", "se", "t", "inst"],
                       budgets=[2000], label="tab:benchmarks",
                       caption="Public benchmarks, at 2,000 iterations. Gap: mean of per-instance percentage "
                               "differences from regret-2, mean $\\pm$ SD over six training runs (negative favors the "
                               "solver). Max SE: largest within-run standard error. $t$: weakest within-run "
                               "statistic. $I$: number of instances. The $n>500$ row is extrapolation."),
    "time": dict(panels=["T100_T", "T200_T", "/", "XML100_T"], contrasts=["vs_r2"],
                 cols=["limit", "gap", "se", "t", "ourtime", "clits"], budgets=[2000], label="tab:time", show_n=False,
                 caption="Solver against regret-2 at the common time limits $T$ of Section~\\ref{sec:setup:budgets}. "
                         "Gap: mean $\\pm$ SD over six training runs (negative favors the solver), in \\% of the "
                         "regret-2 panel mean on $T^{100}$ and $T^{200}$ and as the mean of per-instance percentage "
                         "differences on XML100. Max SE: largest within-run standard error. $t$: weakest within-run "
                         "statistic. Ours: median time of our 2{,}000 iterations. Classical it.: median iterations "
                         "regret-2 completes within $T$. The six comparisons on a panel share one regret-2 run."),
    "hgs": dict(panels=["T100_T", "T200_T", "/", "XML378_T"], contrasts=["vs_hgs"],
                cols=["limit", "gap", "se", "t", "ourtime", "hgsits"], budgets=[2000], label="tab:hgs", show_n=False,
                caption="Solver against HGS at the common time limits $T$ of "
                        "Section~\\ref{sec:setup:budgets}. Gap: mean $\\pm$ SD over six training runs (positive favors "
                        "HGS), in \\% of the HGS panel mean on $T^{100}$ and $T^{200}$ and as the mean of per-instance "
                        "percentage differences on XML100 (378 instances). Max SE: largest within-run standard error. "
                        "$t$: weakest within-run statistic. Ours: median time of our 2{,}000 iterations. HGS it.: median "
                        "HGS iterations within $T$. HGS uses four seeds per instance, shared by the six comparisons on a "
                        "panel."),
    "nlns": dict(panels=["ALTRB_T", "ALTRS_T"], contrasts=["vs_nlns"], cols=["inst", "limit", "gap", "se", "t"],
                 budgets=[2000], show_n=False, row_header="NLNS mode",
                 caption="Solver against NLNS on its 100-customer test set at the common time limit $T$ of "
                         "Section~\\ref{sec:setup:budgets}. Gap: \\% of the NLNS panel mean, mean $\\pm$ SD over six "
                         "training runs (positive favors NLNS). Max SE: largest within-run standard error. $t$: weakest "
                         "within-run statistic. $I$: number of instances. Batch search has one limit for the whole set, "
                         "$10{,}000\\,T/14=12{,}143$\\,s. The six comparisons in a row share three NLNS runs."),
    "schemes": dict(panels=["final", "h1", "int_warm_start"],
                    contrasts=["abl_vs_dep", "abl_vs_r2", "swap_int", "rem_int", "swap_div", "rem_div"],
                    cols=["gap"], budgets=[2000], show_n=False, row_header="Scheme", col_header=False, compact=True,
                    label="tab:schemes",
                    caption="Training-scheme ablations on $T^{100}$, mean $\\pm$ SD over the six training runs. $H=16$: "
                            "the final scheme, both heads trained from a fresh start on the 16-step reward. "
                            "\\textbf{int.\\ warm start:} the intensifier is first pretrained on the one-step repair "
                            "reward, then trained for 2{,}000 updates on the 16-step reward. $H=1$: both heads trained "
                            "on the acceptance-aware 16-step reward truncated to one step instead. Costs are in \\% of "
                            "the comparator's panel mean. Role tests are given in \\% of that scheme's own panel mean "
                            "(positive = the head adds value). The $H=1$ row is evaluated at the temperatures of the "
                            "$H=16$ row."),
}


# ======================================================================================================================
# rendering
# ======================================================================================================================
def build(panels, contrasts, cols, budgets):
    groups, cur = [], []
    for k in panels:
        if k == "/":
            groups.append(cur)
            cur = []
        elif k not in PANELS:
            raise DataError(f"unknown panel {k!r} (have {', '.join(PANELS)})")
        else:
            cur.append(PANELS[k])
    groups.append(cur)
    groups = [g for g in groups if g]
    heads = [(CONTRASTS[c], b) for c in contrasts for b in budgets]
    for c in contrasts:
        if c not in CONTRASTS:
            raise DataError(f"unknown contrast {c!r} (have {', '.join(CONTRASTS)})")
    for c in cols:
        if c not in COLUMNS:
            raise DataError(f"unknown column {c!r} (have {', '.join(COLUMNS)})")
    cells = {(p.key, c.key, b): (None if c.optional and any(r not in p.roles for r in (c.a, c.b, c.norm))
                                 else aggregate(p, c, b))
             for g in groups for p in g for c, b in heads}
    return groups, heads, cells


def _cell(cells, p, c, b, k, dp, tex) -> str:
    a = cells[(p.key, c.key, b)]
    return ("---" if tex else "—") if a is None else COLUMNS[k][2](a, p, dp, tex)


def _head_label(c, b, budgets, tex):
    name = c.tex if tex else c.md
    return f"{name}, {b:,} it." if len(budgets) > 1 else name


def render_latex(groups, heads, cells, cols, budgets, dp, env, caption, label, show_n=True, compact=False,
                 row_header="Panel", col_header=True):
    """compact: short column headers (SHORT_TEX) and \\tabcolsep 4pt, for tables near the text width.
    col_header=False (one column per contrast only): the contrast names are the last header row, with no row of
    column names under them."""
    ncol, lead = len(cols), 2 if show_n else 1
    col_header = col_header or ncol > 1
    first = f"{row_header} & " + ("$n$ & " if show_n else "")
    lines = []
    spec = "@{}l" + ("l" if show_n else "") + ("c" * ncol * len(heads)) + "@{}"
    lines.append(f"\\begin{{tabular}}{{{spec}}}")
    lines.append("\\toprule")
    if any(c.group for c, _ in heads):     # spanning group row: runs of consecutive heads with the same group
        runs: list[tuple[str, int]] = []
        for c, _ in heads:
            if runs and runs[-1][0] == c.group:
                runs[-1] = (c.group, runs[-1][1] + 1)
            else:
                runs.append((c.group, 1))
        cells_, rules_, at = [], [], lead + 1
        for g, k in runs:
            cells_.append(f"\\multicolumn{{{k * ncol}}}{{c}}{{{g}}}" if g else " & ".join([""] * (k * ncol)))
            if g:
                rules_.append(f"\\cmidrule(lr){{{at}-{at + k * ncol - 1}}}")
            at += k * ncol
        lines.append(" & " * lead + " & ".join(cells_) + " \\\\")
        lines.append(" ".join(rules_))
    if not col_header:
        top = " & ".join(_head_label(c, b, budgets, True) for c, b in heads)
        lines.append(f"{first}{top} \\\\")
    else:
        if len(heads) > 1 or ncol > 1:
            top = " & ".join(f"\\multicolumn{{{ncol}}}{{c}}{{{_head_label(c, b, budgets, True)}}}" for c, b in heads)
            lines.append(" & " * lead + f"{top} \\\\")
            rules = " ".join(f"\\cmidrule(lr){{{lead + 1 + i * ncol}-{lead + (i + 1) * ncol}}}"
                             for i in range(len(heads)))
            lines.append(rules)
        sub = " & ".join((SHORT_TEX.get(k) if compact else None) or COLUMNS[k][0] for _ in heads for k in cols)
        lines.append(f"{first}{sub} \\\\")
    lines.append("\\midrule")
    for gi, g in enumerate(groups):
        if gi:
            lines.append("\\midrule")
        for p in g:
            vals = [_cell(cells, p, c, b, k, dp, True) for c, b in heads for k in cols]
            lines.append(f"{p.tex} & " + (f"{p.n} & " if show_n else "") + " & ".join(vals) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if not env:
        return "\n".join(lines)
    body = "\n".join("  " + ln for ln in lines)
    sep = "  \\setlength{\\tabcolsep}{4pt}\n" if compact else ""
    head = (f"\\caption{{{caption}}}" if caption else "") + (f"\\label{{{label}}}" if label else "")
    head = f"  {head}\n" if head else ""
    return f"\\begin{{table}}[t]\n  \\centering\n{head}  \\small\n{sep}{body}\n\\end{{table}}"


def render_md(groups, heads, cells, cols, budgets, dp, show_n=True, row_header="Panel"):
    hdr = [row_header] + (["n"] if show_n else []) + [f"{_head_label(c, b, budgets, False)}: {COLUMNS[k][1]}" for c, b in heads for k in cols]
    out = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for gi, g in enumerate(groups):
        if gi:
            out.append("| " + " | ".join("" for _ in hdr) + " |")
        for p in g:
            vals = [_cell(cells, p, c, b, k, dp, False) for c, b in heads for k in cols]
            out.append("| " + " | ".join([p.md] + ([p.n] if show_n else []) + vals) + " |")
    return "\n".join(out)


def render_csv(groups, heads, cells):
    out = ["panel,contrast,budget,seed,mean,se,t,n,norm,gap,gap_se"]
    for g in groups:
        for p in g:
            for c, b in heads:
                if cells[(p.key, c.key, b)] is None:
                    continue
                for d, s in cells[(p.key, c.key, b)].per.items():
                    out.append(f"{p.key},{c.key},{b},{d},{s.mean:.6f},{s.se:.6f},{s.t:.4f},{s.n},{s.norm:.6f},"
                               f"{s.gap:.6f},{s.gap_se:.6f}")
    return "\n".join(out)


# ======================================================================================================================
# convergence curves: best-so-far cost at the logged iterations (the slim docs' traces)
# ======================================================================================================================
ROLE_LABEL = {"solver": "Ours", "regret2": "Regret-2 ALNS", "portfolio": "Classical portfolio"}
METRICS = {
    "cost": "mean best cost",
    "impr": "improvement over the starting solution (% of its cost)",
    "frac": "fraction of the run's own 2,000-iteration improvement achieved",
    "gap": "Gap to the reference role at the same iteration (%)",
}


def trace_costs(src: Source, ids: tuple[str, ...], capq: bool = False) -> tuple[list[int], list[list[float | None]]]:
    marks: list[int] | None = None
    rows: list[list[float | None]] = []
    for (path, row), pid in zip(src, ids, strict=True):
        dd = doc(path)
        if dd.get("panel", {}).get("id") != pid:
            raise DataError(f"{path}: panel {dd.get('panel', {}).get('id')} != expected {pid}")
        require_capacity_tolerance(path, dd, capq)
        if "trace" not in dd or row not in dd["trace"]:
            raise DataError(f"{path}: no trace for {row!r} (slim with --traces)")
        t = dd["trace"][row]
        if marks is not None and t["marks"] != marks:
            raise DataError(f"{path}: trace marks differ from the other parts")
        marks = t["marks"]
        rows += t["cost"]
    assert marks is not None
    return marks, rows


@dataclass
class Curve:
    marks: list[int]
    per: dict[int, list[list[float | None]]]   # run -> [instance][mark]
    shared: bool                              # one source for every run (a classical baseline)
    filled_start: str = ""                    # role whose start costs filled a missing mark 0


def load_curves(panel: Panel, roles: list[str]) -> dict[str, Curve]:
    out: dict[str, Curve] = {}
    for r in roles:
        if r not in panel.roles:
            raise DataError(f"panel {panel.key} has no {r!r} cell")
        srcs = {d: panel.roles[r](d) for d in SEEDS}
        per, marks = {}, None
        for d in SEEDS:
            m, c = trace_costs(srcs[d], panel.ids, panel.capq)
            if marks is not None and m != marks:
                raise DataError(f"{panel.key} {r}: marks differ across runs")
            marks, per[d] = m, c
        assert marks is not None
        out[r] = Curve(marks, per, len({tuple(map(tuple, s)) for s in srcs.values()}) == 1)
    # a missing start cost (a log without per-unit gains) is filled from a role that has it: every rollout on a panel starts from
    # the same initial solution per (instance, reading) -- checked by `curve --check` where both roles carry it
    for r, cv in out.items():
        if any(row[0] is None for rows in cv.per.values() for row in rows):
            donor = next((k for k, o in out.items() if k != r and o.marks == cv.marks
                          and all(row[0] is not None for rows in o.per.values() for row in rows)), None)
            if donor is None:
                continue
            for d, rows in cv.per.items():
                src = out[donor].per[d]
                for i, row in enumerate(rows):
                    row[0] = src[i][0]
            cv.filled_start = donor
    return out


def _mean_at(rows: list[list[float | None]], k: int) -> float | None:
    v = [x for row in rows if (x := row[k]) is not None]
    return st.fmean(v) if len(v) == len(rows) else None


def series(panel: Panel, cv: Curve, metric: str, ref: Curve | None) -> dict[int, list[float | None]]:
    """run -> metric value at each mark."""
    out = {}
    for d, rows in cv.per.items():
        m = [_mean_at(rows, k) for k in range(len(cv.marks))]
        c0, cK = m[0], m[-1]
        if metric == "cost":
            out[d] = m
        elif metric == "impr":
            out[d] = [None if (x is None or c0 is None) else 100 * (c0 - x) / c0 for x in m]
        elif metric == "frac":
            out[d] = [None if (x is None or c0 is None or cK is None) else (c0 - x) / (c0 - cK) for x in m]
        elif metric == "gap":
            assert ref is not None
            rr = ref.per[d]
            vals = []
            for k in range(len(cv.marks)):
                if panel.kind == "pct":
                    pairs = [(a[k], b[k]) for a, b in zip(rows, rr)]
                    known = [(a, b) for a, b in pairs if a is not None and b is not None]
                    vals.append(st.fmean(100 * (a - b) / b for a, b in known) if len(known) == len(pairs) else None)
                else:
                    a, b = m[k], _mean_at(rr, k)
                    vals.append(None if a is None or b is None else 100 * (a - b) / b)
            out[d] = vals
        else:
            raise DataError(f"unknown metric {metric!r}")
    return out


def summarize(vals: dict[int, list[float | None]]) -> list[tuple[float, float, float, float] | None]:
    """per mark: (mean, sd, min, max) across runs."""
    out = []
    for k in range(len(next(iter(vals.values())))):
        v = [y for x in vals.values() if (y := x[k]) is not None]
        if len(v) != len(vals):
            out.append(None)
            continue
        out.append((st.fmean(v), st.stdev(v) if len(v) > 1 else 0.0, min(v), max(v)))
    return out


def milestone(marks: list[int], frac: list[float | None], q: float) -> float | None:
    """First iteration at which the fraction of own improvement reaches q (linear between logged marks)."""
    for k in range(1, len(marks)):
        a, b = frac[k - 1], frac[k]
        if a is None or b is None:
            continue
        if b >= q:
            return marks[k - 1] + (marks[k] - marks[k - 1]) * ((q - a) / (b - a) if b > a else 1.0)
    return None


def curve_cmd(a) -> int:
    panel = PANELS[a.panel]
    roles = a.roles
    ref_role = a.ref if a.ref else "regret2"
    need = roles + ([ref_role] if a.metric == "gap" or "gap" in (a.plot_metrics or []) else [])
    cvs = load_curves(panel, list(dict.fromkeys(need)))
    marks = next(iter(cvs.values())).marks
    for r, cv in cvs.items():
        if cv.filled_start:
            print(f"note: {r} start costs (iteration 0) taken from {cv.filled_start} (shared initial solutions)",
                  file=sys.stderr)

    if a.check:   # shared start: iteration-0 cost per (instance, run) equal across roles that log it
        base = None
        for r, cv in cvs.items():
            if cv.filled_start:
                continue
            if any(row[0] is None for rows in cv.per.values() for row in rows):
                print(f"start-cost check {r}: no iteration-0 cost logged (a log without per-unit gains)")
                continue
            if base is None:
                base = (r, cv)
                continue
            worst = max(abs(cast(float, x[0]) - cast(float, y[0]))      # both logged: checked above
                        for d in SEEDS for x, y in zip(cv.per[d], base[1].per[d]))
            print(f"start-cost check {r} vs {base[0]}: max |diff| {worst:.2e}")
        return 0

    if a.milestones:
        print(f"{panel.md}: first iteration reaching a fraction of the run's own 2,000-iteration improvement "
              f"(linear between logged marks {marks[:5]}...; '<={marks[1]}' = before the first logged mark; "
              f"mean over runs [min, max])")
        for r in roles:
            fr = series(panel, cvs[r], "frac", None)
            for q in a.milestones:
                its = [x for d in SEEDS if (x := milestone(marks, fr[d], q)) is not None]
                if len(its) != len(SEEDS):
                    print(f"  {ROLE_LABEL.get(r, r):22} {q:.0%}: n/a (no start cost)")
                    continue
                note = " (one classical run)" if cvs[r].shared else ""
                first = marks[1]   # nothing is logged between the start and the first mark
                fmt = lambda x: f"<={first}" if x <= first else f"{x:.0f}"  # noqa: E731
                print(f"  {ROLE_LABEL.get(r, r):22} {q:4.0%}: {fmt(st.fmean(its)):>6}  [{fmt(min(its))}, "
                      f"{fmt(max(its))}]{note}")
        return 0

    if a.plot:
        return plot_curves(a, panel, cvs, roles, ref_role, marks)

    ref = cvs.get(ref_role)
    cols = {r: summarize(series(panel, cvs[r], a.metric, ref)) for r in roles if not (a.metric == "gap" and r == ref_role)}
    dp = 4 if a.metric in ("cost", "frac") else 2
    if a.format == "csv":
        print("iteration," + ",".join(f"{r}_mean,{r}_sd,{r}_min,{r}_max" for r in cols))
        for k, it in enumerate(marks):
            print(f"{it}," + ",".join(",".join("" if c[k] is None else f"{x:.6f}" for x in (c[k] or (0, 0, 0, 0)))
                                     if c[k] is not None else ",,," for c in cols.values()))
        return 0
    title = METRICS[a.metric] + (f" vs {ROLE_LABEL.get(ref_role, ref_role)}" if a.metric == "gap" else "")
    print(f"{panel.md}: {title}; mean ± SD across the six training runs" +
          ("; classical baselines are one run (SD 0)" if any(cvs[r].shared for r in cols) else ""))
    hdr = ["iteration"] + [ROLE_LABEL.get(r, r) for r in cols]
    print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    for k, it in enumerate(marks):
        cells = []
        for r, c in cols.items():
            x = c[k]
            cells.append("--" if x is None else (f"{x[0]:+.{dp}f}" if cvs[r].shared else f"{x[0]:+.{dp}f} ± {x[1]:.{dp}f}"))
        print(f"| {it} | " + " | ".join(cells) + " |")
    return 0


def plot_curves(a, panel, cvs, roles, ref_role, marks) -> int:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise DataError("--plot needs matplotlib")
    mets = a.plot_metrics or ["cost", "frac"]
    colors = {"solver": "#1f5fa8", "regret2": "#c0392b", "portfolio": "#7f8c8d"}
    fig, axes = plt.subplots(1, len(mets), figsize=(3.3 * len(mets), 2.7), squeeze=False)
    for ax, met in zip(axes[0], mets):
        ref = cvs.get(ref_role)
        for r in roles:
            if met == "gap" and r == ref_role:
                continue
            s = summarize(series(panel, cvs[r], met, ref))
            # (iteration, summary) at the logged marks; nothing is logged in (0, first mark)
            pts = [(marks[k], x) for k, x in enumerate(s) if x is not None and marks[k] > 0]
            xs = [m for m, _ in pts]
            c = colors.get(r)
            ax.plot(xs, [x[0] for _, x in pts], color=c, lw=1.4, label=ROLE_LABEL.get(r, r), marker="o", ms=2.2)
            if not cvs[r].shared:
                ax.fill_between(xs, [x[2] for _, x in pts], [x[3] for _, x in pts], color=c, alpha=0.2, lw=0)
        ax.set_xlabel("ALNS iteration")
        ax.set_ylabel({"cost": "Mean best cost", "impr": "Improvement over start (%)",
                       "frac": "Share of final improvement",
                       "gap": f"Gap vs {ROLE_LABEL.get(ref_role, ref_role)} (%)"}[met])
        if met == "cost" and a.ylim:
            ax.set_ylim(*a.ylim)
        if met == "gap":
            ax.axhline(0, color="k", lw=0.6)
        ax.grid(alpha=0.3, lw=0.5)
        ax.set_xlim(0, marks[-1])
    seen: dict[str, Any] = {}
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    fig.legend(list(seen.values()), list(seen), loc="upper center", ncol=len(seen), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.plot) or ".", exist_ok=True)
    fig.savefig(a.plot, bbox_inches="tight")
    print(f"wrote {a.plot}", file=sys.stderr)
    return 0


# ======================================================================================================================
# CLI (subcommands of `nralns report`)
# ======================================================================================================================
def add_parsers(sp, common) -> None:
    """Register list / table / seeds / curve on the subparser group ``sp``."""
    sp.add_parser("list", parents=[common], help="panels, contrasts, columns, presets", description=(
        "List what `table`, `seeds` and `curve` know: every panel key with its instance size, Gap form (pooled: % of "
        "the comparator's panel mean; pct: mean of per-instance % differences), its cells and the paper element it "
        "appears in; every contrast as a - b with the role whose panel mean normalizes it; the table columns; and the "
        "presets of the paper's tables.")).set_defaults(run=list_cmd)
    t = sp.add_parser("table", parents=[common], help="render a table (a preset and/or explicit selections)",
                      description=(
                          "Render a table from the per-instance costs of the result data (Section 4.2: readings "
                          "averaged per instance, paired differences within each training run, then mean +- SD over "
                          "the six runs, the largest within-run SE and the weakest within-run t). The presets are "
                          "the paper's Tables 5 (headline), 6 (roles), 7 (schemes), 8 (sizes), 9 (benchmarks), 10 "
                          "(time) and 11 (hgs), and nlns, the NLNS comparison of Section 5.8. --panels, --contrasts, "
                          "--cols and --budgets override a preset or select other cells; `nralns report list` names "
                          "the keys."))
    t.add_argument("preset", nargs="?", choices=sorted(PRESETS), help="a paper table (optional with --panels and "
                   "--contrasts)")
    t.add_argument("--panels", nargs="+", help="panel keys (rows); '/' starts a new row group")
    t.add_argument("--contrasts", nargs="+", help="contrast keys (column groups), e.g. vs_r2 vs_pool")
    t.add_argument("--cols", nargs="+", help="columns per contrast, e.g. gap se t (default: the preset's, else gap "
                   "se t)")
    t.add_argument("--budgets", nargs="+", type=int, help="iteration budgets read (default: the preset's, else 2000)")
    t.add_argument("-f", "--format", choices=("latex", "md", "csv"), default="latex",
                   help="LaTeX table, markdown, or CSV with one line per training run (default: %(default)s)")
    t.add_argument("--no-env", action="store_true", help="LaTeX: tabular only, no table environment")
    t.add_argument("--n", dest="show_n", action=argparse.BooleanOptionalAction, default=None,
                   help="include the panel-size column (preset default; on otherwise)")
    t.add_argument("--dp", type=int, default=2, help="decimals for %% columns (cost columns get one more; default: "
                   "%(default)s)")
    t.add_argument("--caption", help="LaTeX caption (default: the preset's)")
    t.add_argument("--label", help="LaTeX label (default: the preset's)")
    t.add_argument("-o", "--out", help="write here instead of stdout")
    t.set_defaults(run=table_cmd, parser=t)
    s = sp.add_parser("seeds", parents=[common], help="per-training-run values of one panel x contrast",
                      description=(
                          "The per-training-run values behind one table cell: for each of the six runs the mean "
                          "paired difference D-bar (cost units), its SE and t, and Gap with its SE (%); then Gap and "
                          "D-bar as mean +- SD over the runs and the weakest t."))
    s.add_argument("panel", choices=sorted(PANELS), metavar="PANEL",
                   help="panel key (`nralns report list`), e.g. T100 or XML100_T")
    s.add_argument("contrast", choices=sorted(CONTRASTS), metavar="CONTRAST",
                   help="contrast key (`nralns report list`), e.g. vs_r2, vs_pool, swap_int")
    s.add_argument("--budget", type=int, default=2000, help="iteration budget read (default: %(default)s)")
    s.set_defaults(run=seeds_cmd)
    cu = sp.add_parser("curve", parents=[common], help="convergence: best-so-far cost over iterations",
                       description=(
                           "Convergence on an equal-iteration panel (Figure 2 and its numbers in Section 5.1): a "
                           "metric of the reading-averaged best-so-far cost at the logged iterations 0, 100, 150, "
                           "200, 300, ..., 2,000, as mean +- SD over the six training runs, for each role. The marks "
                           "are snapshots of one 2,000-iteration run whose annealing schedule spans all 2,000 "
                           "iterations, not runs annealed to each budget. --milestones gives the iteration at which "
                           "each role first reaches a fraction of its own improvement; --plot draws the figure."))
    cu.add_argument("panel", choices=sorted(k for k, p in PANELS.items() if not p.limit), metavar="PANEL",
                    help="panel key (`nralns report list`; equal-iteration panels only), e.g. T100")
    cu.add_argument("--roles", nargs="+", default=["solver", "regret2", "portfolio"],
                    help="cells of the panel to show (default: solver regret2 portfolio)")
    cu.add_argument("--metric", choices=sorted(METRICS), default="frac",
                    help="table metric: cost = mean best cost, impr = improvement over the starting solution (%%), "
                         "frac = fraction of the run's own 2,000-iteration improvement, gap = Gap to the --ref role "
                         "(%%) (default %(default)s)")
    cu.add_argument("--ref", help="reference role for the gap metric (default regret2)")
    cu.add_argument("-f", "--format", choices=("md", "csv"), default="md",
                    help="markdown table or CSV (default: %(default)s)")
    cu.add_argument("--milestones", nargs="+", type=float, metavar="Q",
                    help="iteration at which each role first reaches fraction Q of its own improvement")
    cu.add_argument("--plot", help="write a figure (pdf/png; needs matplotlib)")
    cu.add_argument("--plot-metrics", nargs="+", choices=sorted(METRICS), help="one subplot each (default cost frac)")
    cu.add_argument("--ylim", nargs=2, type=float, metavar=("LOW", "HIGH"), help="y-axis limits of the figure")
    cu.add_argument("--check", action="store_true", help="check the iteration-0 cost is shared across roles")
    cu.set_defaults(run=curve_cmd)


def set_root(path: str) -> None:
    """Read the result data under ``path`` (documents read under another root are forgotten)."""
    global ROOT
    if path != ROOT:
        _DOCS.clear()
        for f in (panel_file, altr_report, external):
            f.cache_clear()
    ROOT = path


def list_cmd(a) -> int:
    print("panels:")
    for p in PANELS.values():
        print(f"  {p.key:16} n={p.n:9} {p.kind:6} cells {', '.join(p.roles)}  -- {p.note}")
    print("contrasts (a - b, % of the panel mean of norm):")
    for c in CONTRASTS.values():
        print(f"  {c.key:10} {c.a} - {c.b}  (norm {c.norm})")
    print("columns:", ", ".join(COLUMNS))
    print("presets:")
    for k, v in PRESETS.items():
        print(f"  {k:10} panels {' '.join(v['panels'])} | contrasts {' '.join(v['contrasts'])} | cols "
              f"{' '.join(v['cols'])} | budgets {' '.join(map(str, v['budgets']))}")
    return 0


def seeds_cmd(a) -> int:
    p, c = PANELS[a.panel], CONTRASTS[a.contrast]
    g = aggregate(p, c, a.budget)
    print(f"{p.md} {c.md} @ {a.budget}  (D-bar in cost units; Gap/SE in %; SE standard)")
    for d, x in g.per.items():
        print(f"  s{d}: D-bar {x.mean:+.4f}  SE {x.se:.4f}  t {x.t:+7.2f}  Gap {x.gap:+.3f}%  SE {x.gap_se:.3f}%"
              + ("" if p.kind == "pct" else f"  C-bar_{c.norm} {x.norm:.4f}"))
    print(f"  runs: Gap {g.gap:+.3f} ± {g.gap_sd:.3f}%  D-bar {g.cost:+.4f} ± {g.cost_sd:.4f}  weakest t "
          f"{g.weakest.t:+.2f}")
    return 0


def table_cmd(a) -> int:
    pre = PRESETS.get(a.preset, {}) if a.preset else {}
    panels = a.panels or pre.get("panels")
    contrasts = a.contrasts or pre.get("contrasts")
    cols = a.cols or pre.get("cols") or ["gap", "se", "t"]
    budgets = a.budgets or pre.get("budgets") or [2000]
    if not panels or not contrasts:
        a.parser.error("give a preset or both --panels and --contrasts")
    show_n = a.show_n if a.show_n is not None else pre.get("show_n", True)
    groups, heads, cells = build(panels, contrasts, cols, budgets)
    row_header = pre.get("row_header", "Panel")
    if a.format == "latex":
        txt = render_latex(groups, heads, cells, cols, budgets, a.dp, not a.no_env,
                           a.caption or pre.get("caption", ""), a.label or pre.get("label", ""),
                           show_n, pre.get("compact", False), row_header, pre.get("col_header", True))
    elif a.format == "md":
        txt = render_md(groups, heads, cells, cols, budgets, a.dp, show_n, row_header)
    else:
        txt = render_csv(groups, heads, cells)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
        print(f"wrote {a.out}", file=sys.stderr)
    else:
        print(txt)
    return 0
