"""NLNS timer check: does the patched NLNS start its time limit only after all its workers are ready?

Two runs of NLNS's single-instance search (10 workers, 5 reheatings, final temperature 0.01, one run) on the same 40
separate 100-customer instances at 14 s, both with the port's ``--lns_timing_log`` (docs/nlns/): ON with ``--lns_warm_timer
--lns_worker_burnin`` (the timer patch) and OFF without them. Layout of DIR (default: ``external/nlns/timer_check``
under --data-root):

    ON/runs/run_*/search/results.txt     NLNS's results file (one run): "# name, cost, runtime" header, then one row
    OFF/runs/run_*/search/results.txt    "<instance file>,<cost>,<returned duration>" per instance, in order
    timing_ON.jsonl, timing_OFF.jsonl    the timing log; rows with kind "single" and warmup false are read

Printed per run: returned duration and its overshoot over 14 s, first-result latency, results received. ON vs OFF:
the paired cost difference on instances 1..39 (mean, SD, paired t; instance 0 is left out, as in the paper's
39-instance comparison) and the share of ON instances whose timer started after all 10 workers reported ready
(Section 5.8: 40/40, cost change -0.013, paired t -0.6). Exits 1 if the logs are inconsistent
(row counts, instance ids, logged limit / workers / reheatings, flags, results cost != logged final cost). The runs'
outputs are not part of the shipped result data; the paper's read is ``reads/nlns_timer_check.txt``.
"""
import argparse
import glob
import json
import math
import os
import statistics as st

from ..common import require_inputs
from ..stats import pct

T_LIM, NCPU, NB, N_INST = 14, 10, 5, 40     # the check's limit (s), workers, reheatings, instances
LEGS = ("ON", "OFF")
TIMER_CHECK = "external/nlns/timer_check"   # default DIR, relative to the data root


def read_results(legdir):
    """-> (rows [(name, cost, duration)], None) or (None, reason)."""
    res = sorted(glob.glob(f"{legdir}/runs/run_*/search/results.txt"))
    if len(res) != 1:
        return None, f"{len(res)} runs/run_*/search/results.txt under {legdir} (need exactly 1)"
    rows = []
    for ln in open(res[0]):
        if ln.startswith("#") or not ln.strip():
            continue
        parts = ln.rstrip("\n").split(",")
        if len(parts) != 3:
            return None, f"malformed results row {ln!r}"
        try:
            rows.append((parts[0], float(parts[1]), float(parts[2])))
        except ValueError:
            return None, f"malformed results row {ln!r}"
    return rows, None


def read_timing(path):
    """The search rows of a timing log (kind single, warm-up rows dropped). -> (rows, number of records)."""
    recs = [json.loads(x) for x in open(path).read().splitlines() if x.strip()]
    return [r for r in recs if r.get("kind") == "single" and r.get("warmup") is False], len(recs)


def after_ready(rec):
    """The timer started after all workers were ready (both clocks are time.time() of the parent process)."""
    tr, ts = rec.get("t_all_ready"), rec.get("timer_start")
    return (rec.get("warm_timer") is True and rec.get("ready_tokens") == NCPU and tr is not None and ts is not None
            and tr <= ts)


def leg_block(d, leg, errs):
    """-> (costs by instance id or None, timing rows)."""
    rows, why = read_results(f"{d}/{leg}")
    tpath = f"{d}/timing_{leg}.jsonl"
    try:
        recs, n_all = read_timing(tpath)
    except (OSError, ValueError) as e:
        recs, n_all = [], 0
        errs.append(f"{leg}: timing log {tpath} unreadable ({e.__class__.__name__}: {e})")
    costs, inst = None, None
    if rows is None:
        errs.append(f"{leg}: {why}")
    else:
        if len(rows) != N_INST:
            errs.append(f"{leg}: {len(rows)} results rows, need {N_INST}")
        names = {os.path.basename(nm) for nm, _c, _d in rows}
        if len(names) != 1:
            errs.append(f"{leg}: results rows name {len(names)} instance files, need 1")
        inst = names.pop() if len(names) == 1 else None
        costs = {i: c for i, (_n, c, _d) in enumerate(rows)}
        dur = [x for _n, _c, x in rows]
        ov = [x - T_LIM for x in dur]
        print(f"{leg}: results.txt rows {len(rows)}; returned duration median {pct(dur, 50):.3f} s / max "
              f"{max(dur):.3f} s; overshoot (duration - {T_LIM} s) median {pct(ov, 50):+.3f} s / max {max(ov):+.3f} s")
    ids = sorted(r.get("pkl_instance_id", -1) if r.get("pkl_instance_id") is not None else -1 for r in recs)
    if ids != list(range(N_INST)):
        errs.append(f"{leg}: timing rows (warmup == false) do not cover pkl_instance_id 0..{N_INST - 1} exactly once "
                    f"({len(recs)} rows)")
    bad = [r.get("pkl_instance_id") for r in recs if (r.get("lns_timelimit"), r.get("lns_nb_cpus"),
                                                      r.get("lns_reheating_nb")) != (T_LIM, NCPU, NB)]
    if bad:
        errs.append(f"{leg}: timing rows {bad[:10]} not logged at (lns_timelimit {T_LIM}, nb_cpus {NCPU}, nb {NB})")
    want = leg == "ON"
    flg = [r.get("pkl_instance_id") for r in recs if (r.get("warm_timer"), r.get("worker_burnin")) != (want, want)]
    if flg:
        errs.append(f"{leg}: timing rows {flg[:10]} have warm_timer/worker_burnin != {want}")
    if inst is not None and any(os.path.basename(str(r.get("instance_path"))) != inst for r in recs):
        errs.append(f"{leg}: a timing row's instance_path is not {inst}")
    if costs is not None:
        mism = [r.get("pkl_instance_id") for r in recs if r.get("pkl_instance_id") in costs and not (
            isinstance(r.get("final_cost"), (int, float)) and math.isclose(
                costs[r["pkl_instance_id"]], r["final_cost"], rel_tol=1e-9, abs_tol=0.0))]
        if mism:
            errs.append(f"{leg}: results.txt cost != timing final_cost for instance(s) {mism[:10]}")
    fl = [r.get("first_result_latency_s") for r in recs]
    fl_ok = [v for v in fl if v is not None]
    rr = [r.get("results_received", 0) for r in recs]
    print(f"{leg}: timing rows {n_all} total, {len(recs)} read (kind single, warmup == false); first-result latency "
          + (f"median {pct(fl_ok, 50):.3f} s / max {max(fl_ok):.3f} s" if fl_ok else "n/a")
          + f" (null {len(fl) - len(fl_ok)}); results received "
          + (f"median {pct(rr, 50):.1f} [p5 {pct(rr, 5):.1f}, p95 {pct(rr, 95):.1f}] / max {max(rr)}" if rr else "n/a")
          + " (includes the final over-limit result)")
    return costs, recs


def run(d):
    d = d.rstrip("/")
    errs = []
    print(f"NLNS timer check ({N_INST} instances at {T_LIM} s, {NCPU} workers, {NB} reheatings; ON = --lns_warm_timer "
          f"--lns_worker_burnin, OFF = without): {d}")
    legs = {leg: leg_block(d, leg, errs) for leg in LEGS}
    con, coff = legs["ON"][0], legs["OFF"][0]
    if con is not None and coff is not None and all(j in con and j in coff for j in range(1, N_INST)):
        D = [con[j] - coff[j] for j in range(1, N_INST)]
        m = st.fmean(D)
        sd = st.stdev(D)
        t = m / (sd / math.sqrt(len(D))) if sd > 0 else (0.0 if m == 0 else math.copysign(math.inf, m))
        print(f"COSTS instances 1..{N_INST - 1} (n {len(D)}; instance 0 left out): mean ON "
              f"{st.fmean(con[j] for j in range(1, N_INST)):.4f}, mean OFF "
              f"{st.fmean(coff[j] for j in range(1, N_INST)):.4f}; D = ON - OFF mean {m:+.4f}, SD {sd:.4f}, paired t "
              f"{t:+.3f} (df {len(D) - 1}); ON<OFF {sum(x < 0 for x in D)} / ON>OFF {sum(x > 0 for x in D)} / equal "
              f"{sum(x == 0 for x in D)}")
    else:
        errs.append(f"COSTS: instances 1..{N_INST - 1} not available in both runs")
        print("COSTS: n/a (see the inconsistencies below)")
    on = legs["ON"][1]
    k = sum(after_ready(r) for r in on)
    n = len(on)
    p = 100.0 * k / n if n else 0.0
    nf = [(r.get("pkl_instance_id"), r.get("ready_tokens"), r.get("t_all_ready"), r.get("timer_start"))
          for r in on if not after_ready(r)]
    if nf:
        print(f"timer NOT after all {NCPU} ready tokens (pkl_instance_id, ready_tokens, t_all_ready, timer_start): "
              f"{nf[:10]}")
    print(f"TIMER AFTER ALL WORKERS READY: {k}/{n} = {p:.1f} %")
    for e in errs:
        print(f"INCONSISTENT: {e}")
    return 1 if errs else 0


def inputs() -> list[str]:
    """What the default DIR must hold, relative to the data root (the results.txt are found under each leg)."""
    return [f"{TIMER_CHECK}/{x}" for leg in LEGS for x in (f"{leg}/runs", f"timing_{leg}.jsonl")]


def add_parser(sp, common) -> None:
    p = sp.add_parser("nlns-timer", parents=[common], help="NLNS timer check (the timer starts after every worker is "
                      "ready)", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", nargs="?", help="directory holding the ON and OFF runs' outputs (default: "
                   f"<data-root>/{TIMER_CHECK})")

    def go(a):
        if a.dir:
            return run(a.dir)
        require_inputs("nlns-timer", a.data_root, inputs())
        return run(os.path.join(a.data_root, TIMER_CHECK))
    p.set_defaults(run=go)
