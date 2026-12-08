"""Slim copies of result docs: every top-level field the reporting reads, without the per-iteration selection logs.

An eval doc is 100-530 MB, almost all of it ``selection_log`` (the last top-level key); the per-instance costs the tables
read are well under 1 MB. An eval doc is read only up to ``"selection_log"`` (falling back to a full parse when the key
order differs), ``selection`` / ``selection_log`` are dropped, and the rest -- identity fields, ``summary``,
``per_instance`` -- is written to OUT/<same relative path>. A slim copy newer than its source is kept (rerun-safe).
Equal-time docs (``kind`` equal_time_eval_v1) have their own compact form: the identity fields plus one row per
(instance, reading), see slim_et. HGS docs (``kind`` hgs_reference_v1) get one row per (instance, seed), see slim_hgs.
Non-JSON files (the NLNS outputs) are small and copied verbatim.
--traces DOC ... additionally keeps, for those docs, the reading-averaged best-so-far cost of every instance at each
logged iteration (0, 100, 150, 200, 300, ..., 2000) of the solver and classical rows (TRACE_ROWS); this needs a full
parse. The convergence figure and the equal-time over-limit replacement read these traces.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

from .common import CAPQ, CKPT, DEPLOYED_RT

DROP = ("selection", "selection_log")
# Rows whose traces are kept: the solver's and the classical baselines' (not the swap / removal rows), also when run
# with --capacity-tolerance-q (row suffix +capq).
TRACE_ROWS = {f"{CKPT}+{c}{t}{q}" for c in ("classical_slot_related", "classical_both", "classical_regret2")
              for t in ("", DEPLOYED_RT) for q in ("", CAPQ)}


def reduce_trace(doc: dict) -> dict:
    """selection_log -> {row: {marks: [0, m1, ...], cost: [instance][mark]}}, reading-averaged best-so-far cost.

    Mark 0 is the starting solution: final best + the summed gains of every new-best move. Cross-checked against
    per_instance at every recorded budget (max abs diff stored as trace_check)."""
    out, worst = {}, 0.0
    for row, by_seed in doc.get("selection_log", {}).items():
        if row not in TRACE_ROWS or row not in doc["per_instance"]:
            continue
        per_read, marks = [], None
        for sk in (f"seed{x}" for x in doc["seeds"]):
            e = by_seed[sk][str(max(int(b) for b in by_seed[sk]))]
            m = list(e["trace_marks"])
            if marks is not None and m != marks:
                raise ValueError(f"{row}: trace marks differ across readings")
            marks = m
            bt = e["best_trace"]
            gains = e.get("new_best_gain_by_unit")   # absent without --window-unit-stats: no mark-0 cost
            c0 = [t[-1] + sum(g) for t, g in zip(bt, gains)] if gains else [None] * len(bt)
            per_read.append([[c] + list(t) for c, t in zip(c0, bt)])
        assert marks is not None
        n_i, n_r = len(per_read[0]), len(per_read)
        def avg(i, k):
            v = [per_read[r][i][k] for r in range(n_r)]
            return None if any(x is None for x in v) else sum(v) / n_r
        cost = [[avg(i, k) for k in range(len(marks) + 1)] for i in range(n_i)]
        for b, runs in doc["per_instance"][row].items():
            if int(b) in marks:
                k = marks.index(int(b)) + 1
                for r in range(n_r):
                    worst = max(worst, max(abs(per_read[r][i][k] - runs[r][i]) for i in range(n_i)))
        out[row] = dict(marks=[0] + marks, cost=[[None if x is None else round(x, 5) for x in c] for c in cost])
    return dict(rows=out, trace_check=worst)


MARK = b'\n  "selection_log": '
CHUNK = 1 << 20
LIMIT = 256 << 20


def read_head(path: str) -> dict | None:
    """Parse the doc up to its top-level "selection_log" key; None if the key is not where expected."""
    buf = b""
    with open(path, "rb") as fh:
        while len(buf) < LIMIT:
            blk = fh.read(CHUNK)
            if not blk:
                return None
            buf += blk
            i = buf.find(MARK, max(0, len(buf) - len(blk) - len(MARK)))
            if i >= 0:
                head = buf[:i].rstrip()
                if head.endswith(b","):
                    head = head[:-1]
                try:
                    return json.loads(head + b"\n}")
                except json.JSONDecodeError:
                    return None
    return None


ET_KIND = "equal_time_eval_v1"     # the ``kind`` of an equal-time doc (``nralns equal-time``)
HGS_KIND = "hgs_reference_v1"      # the ``kind`` of an HGS doc (``nralns hgs``)
ET_INV = ("arm", "label", "cell", "budget", "reading_seeds", "dispatch_seed", "fanout_width", "fresh_instance",
          "time_trace", "classical_slots", "role_temps", "classical_anneal", "classical_max_iterations", "limit_source")
ET_ROW = ["instance", "reading", "best_cost", "iterations", "elapsed", "ceiling_hit", "over_run", "mark_elapsed"]


def slim_et(doc: dict) -> dict:
    """equal_time doc -> identity fields + ET_ROW rows. Values are copied unrounded: elapsed and mark_elapsed (the solve
    clock at each of ``marks``; learned arm only) are compared with T. A doc run with --capacity-tolerance-q keeps the
    invocation's ``capacity_tolerance_q`` record and each row's entry, as a last column of that name."""
    inv = doc["invocation"]
    out = {k: doc[k] for k in ("kind", "arm", "complete", "execution_complete", "invocation_sha256")}
    # ``attempt`` is the recorded key naming the run directory (released docs carry it).
    out["invocation"] = {k: inv.get(k) for k in ET_INV} | dict(
        panel={k: inv["panel"][k] for k in ("id", "content_sha256", "selected_size")},
        pool=(inv.get("classical_repair_pool") or {}).get("pool"),
        attempt=(inv.get("job") or {}).get("attempt"),
        checkpoint_sha256=((inv.get("job") or {}).get("checkpoint") or {}).get("sha256"))
    marks = sorted(int(k) for k in doc["rows"][0]["solve"].get("mark_elapsed") or {})
    capq = inv.get("capacity_tolerance_q")
    if capq is not None:
        out["invocation"]["capacity_tolerance_q"] = capq
    if any((r.get("capacity_tolerance_q") is None) == (capq is not None) for r in doc["rows"]):
        raise ValueError("rows and invocation disagree on capacity_tolerance_q")
    rows = []
    for r in doc["rows"]:
        s = r["solve"]
        me = s.get("mark_elapsed") or {}
        if sorted(int(k) for k in me) != marks:
            raise ValueError(f"row ({r['instance_id']}, {r['reading_seed']}): mark_elapsed keys differ from row 0")
        rows.append([r["instance_id"], r["reading_seed"], r["rollout"]["terminal"]["best_cost"], s["iterations_counted"],
                     s["elapsed_seconds"], s.get("iteration_ceiling_hit"), s.get("over_run"),
                     [me[str(m)] for m in marks]] + ([] if capq is None else [r["capacity_tolerance_q"]]))
    return out | dict(marks=marks, columns=ET_ROW + ([] if capq is None else ["capacity_tolerance_q"]), rows=rows)


HGS_ROW = ["instance", "seed", "cost", "iterations", "build", "wall", "pyvrp_runtime"]


def slim_hgs(doc: dict) -> dict:
    """HGS reference doc (``nralns hgs``) -> identity fields + HGS_ROW rows (values unrounded). The per-row limit, distance arm and
    warm-up must be the same in every row; they are kept once, under ``uniform``."""
    inv = doc["invocation"]
    out = {k: doc[k] for k in ("kind", "complete", "execution_complete", "invocation_sha256")}
    out["invocation"] = dict(panel={k: inv["panel"][k] for k in ("id", "content_sha256", "selected_size")},
                             seeds=inv["seeds"], time_limits={k: inv["time_limits"][k] for k in ("rule", "limit_source")},
                             pyvrp=inv["pyvrp"]["version"])
    uniform = {json.dumps(dict(time_limit_seconds=r["time_limit_seconds"],
                               record_sha256=r["limit_source"]["record_sha256"],
                               distance_scale=r["model"]["distance_scale"], distance=r["model"].get("distance"),
                               warmup_solves=r["execution"]["warmup"]["solves"]), sort_keys=True) for r in doc["rows"]}
    if len(uniform) != 1:
        raise ValueError(f"rows differ in limit / distance arm / warm-up: {sorted(uniform)}")
    rows = [[r["instance_id"], r["seed"], r["result"]["cost"], r["solve"]["num_iterations"], r["model"]["build_seconds"],
             r["solve"]["wall_seconds"], r["solve"]["pyvrp_runtime_seconds"]] for r in doc["rows"]]
    return out | dict(uniform=json.loads(uniform.pop()), columns=HGS_ROW, rows=rows)


def _has_trace(dst: str) -> bool:
    with open(dst) as fh:
        return "trace" in json.load(fh)


def slim(path: str, out_root: str, trace: bool = False) -> tuple[str, str]:
    dst = os.path.join(out_root, path)
    if (os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(path)
            and (not trace or _has_trace(dst))):
        return dst, "kept"
    if not path.endswith(".json"):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(path, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
        return dst, "copy"
    # An eval doc ends in "selection_log"; an equal-time or HGS doc has none, so it is parsed in full and
    # reduced by its kind.
    doc = None if trace else read_head(path)
    how = "head"
    if doc is None or "per_instance" not in doc:
        with open(path) as fh:
            doc = json.load(fh)
        how = "full"
    if doc.get("kind") == ET_KIND:
        doc, how = slim_et(doc), "et"
    elif doc.get("kind") == HGS_KIND:
        doc, how = slim_hgs(doc), "hgs"
    if trace:
        tr = reduce_trace(doc)
        doc["trace"] = tr["rows"]
        how = f"trace(check {tr['trace_check']:.1e})"
    for k in DROP:
        doc.pop(k, None)
    doc["_slim"] = dict(source=path, source_bytes=os.path.getsize(path), source_mtime=os.path.getmtime(path),
                        parse=how)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    os.replace(tmp, dst)
    return dst, how


def add_parser(sp) -> None:
    p = sp.add_parser("slim", help="write slim copies of result docs (the form the data root holds)",
                      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("docs", nargs="+", help="result docs (relative paths are kept under --out)")
    p.add_argument("--out", required=True, help="output root (slim docs land at OUT/<relative path>)")
    p.add_argument("--traces", nargs="*", default=[], metavar="DOC",
                   help="docs whose best-cost traces are kept (full parse: slow)")
    p.set_defaults(run=run)


def run(a) -> int:
    paths = sorted(set(a.docs))
    want = set(a.traces)
    counts: dict[str, int] = {}
    for p in paths:
        dst, how = slim(p, a.out, p in want)
        counts[how.split("(")[0]] = counts.get(how.split("(")[0], 0) + 1
        print(f"{how:4} {os.path.getsize(dst) / 1e6:7.2f} MB  {p}", flush=True)
    print(f"done: {len(paths)} docs {counts}")
    return 0
