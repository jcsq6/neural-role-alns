"""Time limit T(n) for the equal-time comparisons, derived from calibration runs on this machine.

T = the maximum time any trained solver takes to complete its 2,000 iterations on any instance of a calibration
panel, rounded up to the next whole second (Section 4.3). The inputs are the learned-arm ``nralns equal-time``
documents of a calibration panel (C^100, C^200 or C^XML), one per trained solver, run with ``--fresh-instance`` (and the
deployed flags of the timed solver: ``--cell LDxCR --role-temps 0.4 14.4 1.0``) at the fan-out width and thread layout
the comparisons will use. A row's time is its ``solve.elapsed_seconds``.

    nralns report time-limits limits.json --key n100 \\
        --calibration cal_n100_s41.json cal_n100_s42.json cal_n100_s43.json \\
        cal_n100_s44.json cal_n100_s45.json cal_n100_s46.json --serves panels/H_203_100.json

Without ``--calibration`` it reads ``equal_time/calibration/<key>_s<d>.json`` of the six training runs under
--data-root (not part of the shipped result data; the paper's record is ``equal_time/time_limits.json``).

It writes (or adds the key to) an ``equal_time_limit_record_v1`` record: per key ``T_seconds``, ``status`` (final),
``serves`` (the content_sha256 of every panel the limit applies to), the calibration panel and the latency
distribution (pooled, per trained solver, per node). ``nralns equal-time --limit-record limits.json --limit-key n100``
reads it; it refuses a record whose ``execution_pin`` (node class, fan-out width, thread pins) differs from its own.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os

from ...cli import Refusal
from ..common import SEEDS, require_inputs
from ..stats import pct

KIND_REC = "equal_time_limit_record_v1"
KIND_ET = "equal_time_eval_v1"
PIN_KEYS = ("node_class", "fanout_width", "thread_pins")
RULE = ("T = ceil(max per-instance latency over every calibration row, each a 2,000-iteration run of one trained "
        "solver on the calibration panel)")


def dist(xs):
    p99, mx = pct(xs, 99), max(xs)
    return dict(n=len(xs), p50=pct(xs, 50), p95=pct(xs, 95), p99=p99, p999=pct(xs, 99.9), max=mx,
                max_over_p99=mx / p99 if p99 > 0 else float("nan"))


def fdist(d, u="s"):
    return (f"p50 {d['p50']:.3f}{u} p95 {d['p95']:.3f}{u} p99 {d['p99']:.3f}{u} max {d['max']:.3f}{u} "
            f"(max/p99 {d['max_over_p99']:.3f}; n {d['n']})")


def load_calibration(path):
    """One calibration doc. -> (panel {id, size, readings, content_sha256}, execution pin, [(elapsed, node)],
    sha256)."""
    raw = open(path, "rb").read()
    doc = json.loads(raw)
    name = os.path.basename(path)
    inv = doc.get("invocation") or {}
    bad = []
    if doc.get("kind") != KIND_ET or doc.get("arm") != "learned":
        bad.append(f"not a learned-arm {KIND_ET} document (kind {doc.get('kind')!r}, arm {doc.get('arm')!r})")
    if doc.get("complete") is not True or doc.get("execution_complete") is not True:
        bad.append("the run is not complete")
    if inv.get("fresh_instance") is not True:
        bad.append("not run with --fresh-instance (instances must be rebuilt inside the clock)")
    pan = inv.get("panel") or {}
    readings = list(inv.get("reading_seeds") or [])
    rows = doc.get("rows") or []
    grid = {(int(r["instance_id"]), int(r["reading_seed"])) for r in rows}
    if len(rows) != pan.get("selected_size", -1) * len(readings) or \
            grid != {(j, r) for j in range(pan.get("selected_size", 0)) for r in readings}:
        bad.append(f"{len(rows)} rows do not cover the panel x reading-seed grid exactly once")
    nodes = {r["execution"]["node_id"]["node"] for r in rows}
    if len(nodes) != 1:
        bad.append(f"rows span {len(nodes)} nodes {sorted(nodes)}")
    if any(r["solve"].get("iterations_counted") != inv.get("budget") for r in rows):
        bad.append(f"a row did not complete the {inv.get('budget')}-iteration budget")
    if bad:
        raise Refusal(f"{name}: " + "; ".join(bad))
    panel = dict(id=pan.get("id"), size=pan.get("selected_size"), readings=readings,
                 content_sha256=pan.get("content_sha256"))
    lat = [(float(r["solve"]["elapsed_seconds"]), r["execution"]["node_id"]["node"]) for r in rows]
    return panel, inv["execution_pin"], lat, hashlib.sha256(raw).hexdigest()


def key_entry(docs, serves):
    """The record entry of one key. docs: {label: path} (one per trained solver); serves: panel files."""
    panel, pins, lat, shas = None, [], {}, {}
    for label, path in docs.items():
        p, pin, lat[label], shas[os.path.basename(path)] = load_calibration(path)
        if panel is not None and p != panel:
            raise Refusal(f"{path}: calibration panel {p} differs from {panel}")
        panel = p
        pins.append(pin)
    ref = {k: pins[0].get(k) for k in PIN_KEYS}
    if any({k: p.get(k) for k in PIN_KEYS} != ref for p in pins):
        raise Refusal("the calibration docs' execution pins differ (node class / fan-out width / thread pins)")
    xs = [e for v in lat.values() for e, _n in v]
    per_node: dict[str, list[float]] = {}
    for v in lat.values():
        for e, n in v:
            per_node.setdefault(n, []).append(e)
    entry = dict(T_seconds=math.ceil(max(xs)), status="final", calibration_panel=panel, calibration_docs=shas,
                 N=len(xs), pooled=dist(xs), per_run={k: dist([e for e, _n in v]) for k, v in lat.items()},
                 per_node={n: dict(n=len(v), p50=pct(v, 50), max=max(v)) for n, v in sorted(per_node.items())},
                 serves=[json.load(open(p))["content_sha256"] for p in serves])
    return entry, pins[0]


def write_record(path, key, entry, pin):
    """Add ``key`` to the record at ``path`` (created if absent); every key of one record shares one execution pin."""
    rec: dict
    if os.path.exists(path):
        rec = json.load(open(path))
        if rec.get("kind") != KIND_REC:
            raise Refusal(f"{path} is not an {KIND_REC} record")
        if {k: rec["execution_pin"].get(k) for k in PIN_KEYS} != {k: pin.get(k) for k in PIN_KEYS}:
            raise Refusal(f"{path} was calibrated under another execution pin (node class / fan-out width / "
                          "thread pins); write this key to a new record")
    else:
        rec = {"kind": KIND_REC, "execution_pin": pin, "rule": RULE, "keys": {}}
    rec["keys"][key] = entry
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1, sort_keys=True)


CALIBRATION = "equal_time/calibration"      # default calibration docs, relative to the data root


def inputs(key: str) -> list[str]:
    return [f"{CALIBRATION}/{key}_s{d}.json" for d in SEEDS]


def run(a):
    cal = a.calibration
    if not cal:
        require_inputs("time-limits", a.data_root, inputs(a.key))
        cal = [os.path.join(a.data_root, rel) for rel in inputs(a.key)]
    docs = {os.path.splitext(os.path.basename(p))[0]: p for p in cal}
    if len(docs) != len(cal):
        raise Refusal("calibration docs need distinct file names (the name labels the trained solver)")
    e, pin = key_entry(docs, a.serves)
    write_record(a.record, a.key, e, pin)
    pan = e["calibration_panel"]
    print(f"{a.key}: {len(docs)} calibration runs on {pan['id']}[0:{pan['size']}] x readings {pan['readings']}; "
          f"pooled {fdist(e['pooled'])} -> T = ceil(max) = {e['T_seconds']} s")
    print("    per run: " + "; ".join(f"{k} p50 {v['p50']:.3f} max {v['max']:.3f} max/p99 {v['max_over_p99']:.3f}"
                                    for k, v in e["per_run"].items()))
    print("    per node: " + "; ".join(f"{n} (n {v['n']}) p50 {v['p50']:.3f} max {v['max']:.3f}"
                                     for n, v in e["per_node"].items()))
    print(f"    serves {len(e['serves'])} panel(s); written to {a.record}")
    return 0


def add_parser(sp, common) -> None:
    p = sp.add_parser("time-limits", parents=[common], help="derive the equal-time limit T(n) from calibration runs "
                      "(limit record)", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("record", help="limit record to write; an existing record gains (or replaces) the key")
    p.add_argument("--key", required=True, help="limit key, e.g. n100 (nralns equal-time --limit-key)")
    p.add_argument("--calibration", nargs="+", metavar="DOC",
                   help="learned-arm equal-time docs of the calibration panel, one per trained solver (default: "
                        f"<data-root>/{CALIBRATION}/<key>_s<d>.json)")
    p.add_argument("--serves", nargs="+", required=True, metavar="PANEL",
                   help="panel files the limit applies to (their content_sha256 enters the record)")
    p.set_defaults(run=run)
