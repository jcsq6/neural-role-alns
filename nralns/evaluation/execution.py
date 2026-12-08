"""Run-time utilities shared by the evaluation tools.

* Document I/O and digests: atomic JSON writes, canonical-JSON digests and file
  fingerprints.
* Execution pin and host calibration: the machine class, fan-out width and thread pins
  a timed run records, the field-by-field pin comparison that refuses a time limit
  measured on another machine class, and the host-calibration probe.
* Output and resume helpers of the timed tools (``nralns equal-time``, ``nralns hgs``):
  the result document's open / resume, the execution history, the dispatch order and
  the equal-time limit record.
* Where runs are written when no output directory is given: relative run paths resolve
  against the working directory; runs named by a bare name (or not named at all) go under
  ``./runs``. Nothing is created until a run starts.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import torch

from ..graph import ArchConfig
from ..instance import CVRPInstance
from ..search.state import Snapshot


# ---------------------------------------------------------------------------
# Document I/O and digests
# ---------------------------------------------------------------------------
def atomic_write_json(path: Path, value: Any) -> None:
    """Replace ``path`` with one complete JSON document (never a truncated file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def json_digest(value: Any) -> str:
    """sha256 of the canonical (sorted-key, compact) JSON text of ``value``."""
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: str | Path) -> str:
    """sha256 of a file's bytes, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def source_fingerprint(source: Path) -> dict[str, Any]:
    """Content fingerprint (path, size, sha256) of a file such as a checkpoint."""
    path = source.expanduser().resolve()
    return {
        "kind": "path", "path": str(path), "size": path.stat().st_size,
        "sha256": sha256_file(path),
    }


# ---------------------------------------------------------------------------
# Execution pin: machine class, fan-out width and thread pins.  A timed document
# records it, and a time limit (limit record or grant table) is only applied on a
# machine whose pin matches the one the limit was measured on.  The node identity is
# recorded per row and re-checked on --resume (a run must not move to another node
# mid-panel).
# ---------------------------------------------------------------------------
def pin_threads() -> None:
    """Use one torch intra-op thread per process.

    The per-instance tensor work is tiny, so intra-op threading is pure overhead, and
    a pool of workers each claiming every core thrashes them. A spawned worker does
    not inherit the setting, so every worker calls this.
    """
    torch.set_num_threads(1)


def pin_process_threads() -> None:
    """Pin both torch thread pools (intra-op and inter-op) to one thread.

    ``torch.set_num_interop_threads`` raises once parallel work has begun or when it
    is called twice, so it is called only when the pool is not already at 1; if it
    still cannot be pinned, the true value reaches :func:`_thread_pins` and hence the
    recorded pin.
    """
    pin_threads()                                   # intra-op = 1
    if torch.get_num_interop_threads() != 1:
        with contextlib.suppress(RuntimeError):
            torch.set_num_interop_threads(1)


def cpu_model() -> str | None:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.partition(":")[2].strip()
    except OSError:
        return None
    return None


def _node_class() -> dict[str, Any]:
    """Hardware class of this machine (compared across passes)."""
    gpu_names: list[str] = []
    gpu_count = 0
    if torch.cuda.is_available():
        gpu_count = int(torch.cuda.device_count())
        try:
            gpu_names = sorted({
                str(torch.cuda.get_device_name(index))
                for index in range(gpu_count)
            })
        except (RuntimeError, AssertionError):       # no usable context
            gpu_names = []
    return {
        "machine": platform.machine(),
        "cpu_model": cpu_model(),
        "gpu_count": gpu_count,
        "gpu_names": gpu_names,
    }


def cpu_affinity_count() -> int | None:
    """The number of CPUs this process may run on (None where the OS cannot say)."""
    getaffinity = getattr(os, "sched_getaffinity", None)
    if getaffinity is None:
        return None
    try:
        return len(getaffinity(0))
    except OSError:
        return None


def _thread_pins() -> dict[str, Any]:
    """This process's thread-pin configuration (recorded; see :func:`pin_comparison`)."""
    affinity = cpu_affinity_count()
    intra = int(torch.get_num_threads())
    interop = int(torch.get_num_interop_threads())
    return {
        "torch_num_threads": intra,
        "torch_num_interop_threads": interop,
        "threads_per_process": intra * interop,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "cpu_affinity_count": affinity,
    }


def measure_execution_pin(fanout_width: int) -> dict[str, Any]:
    """Machine class, fan-out width and thread pins (+ the recorded CPU precondition)."""
    pins = _thread_pins()
    width = int(fanout_width)
    affinity = pins["cpu_affinity_count"]
    demand = width * int(pins["threads_per_process"])
    return {
        "node_class": _node_class(),
        "fanout_width": width,
        "thread_pins": pins,
        # Recorded, not compared: whether the workers' threads fit on the CPUs.
        "precondition": {
            "rule": "fanout_width x threads_per_process <= cpu_affinity_count",
            "threads_demanded": demand,
            "cpus_available": affinity,
            "satisfied": (None if affinity is None else demand <= affinity),
        },
    }


_ABSENT = object()
# Fields the pin comparison checks: the machine class (every node_class field: CPU model,
# GPU count and names), the fan-out width and the threads each worker runs. The CPU
# affinity count and the thread environment variables are recorded, not compared: they
# describe the allocation, not the configuration being timed.
_COMPARED_THREAD_PIN = "threads_per_process"
# The opt-in that lets a timed tool run (or --resume) where the pin differs.
ALLOW_PIN_MISMATCH_FLAG = "--allow-pin-mismatch"


def _field_mismatches(recorded: dict[str, Any], actual: dict[str, Any], key: str,
                      label: str) -> list[str]:
    want, have = recorded.get(key, _ABSENT), actual[key]
    if isinstance(have, dict):
        fields = cast(dict[str, Any], want) if isinstance(want, dict) else {}
        return [f"{key}.{sub}: {label} {fields.get(sub)!r} != this machine {value!r}"
                for sub, value in have.items() if fields.get(sub, _ABSENT) != value]
    if want != have:
        return [f"{key}: {label} {None if want is _ABSENT else want!r} != this "
                f"machine {have!r}"]
    return []


def pin_comparison(recorded: dict[str, Any], actual: dict[str, Any]
                   ) -> dict[str, dict[str, Any]]:
    """The compared pin fields: ``field -> {record, here, match}``.

    The fields are this machine's ``node_class`` fields, ``fanout_width`` and
    ``thread_pins.threads_per_process``; a field the recorded pin lacks never matches.
    """
    def read(pin: dict[str, Any], path: tuple[str, ...]) -> Any:
        value: Any = pin
        for part in path:
            if not isinstance(value, dict) or part not in value:
                return _ABSENT
            value = value[part]
        return value

    paths: list[tuple[str, ...]] = [("node_class", sub) for sub in actual["node_class"]]
    paths += [("fanout_width",), ("thread_pins", _COMPARED_THREAD_PIN)]
    out: dict[str, dict[str, Any]] = {}
    for path in paths:
        want, have = read(recorded, path), read(actual, path)
        out[".".join(path)] = {"record": None if want is _ABSENT else want, "here": have,
                               "match": want is not _ABSENT and want == have}
    return out


def pin_mismatches(recorded: dict[str, Any], actual: dict[str, Any], *,
                   label: str) -> list[str]:
    """Where a recorded execution pin differs from ``actual`` (this machine's); empty == match.

    Compares the fields of :func:`pin_comparison`; a field only the recorded pin
    carries is ignored.
    """
    return [f"{name}: {label} {field['record']!r} != this machine {field['here']!r}"
            for name, field in pin_comparison(recorded, actual).items()
            if not field["match"]]


def pin_field_matches(recorded: dict[str, Any], actual: dict[str, Any], key: str) -> bool:
    """Whether one whole pin field (``node_class``, ``fanout_width``, ``thread_pins``)
    matches, every sub-field included (recorded, never asserted)."""
    return not _field_mismatches(recorded, actual, key, "")


def warn_pin_mismatch(problems: list[str], *, against: str) -> None:
    """Print the mismatching pin fields a run proceeds with under --allow-pin-mismatch."""
    print(f"WARNING: {ALLOW_PIN_MISMATCH_FLAG}: this machine's execution pin differs from "
          f"the {against}; the recorded time limits were measured elsewhere:\n- "
          + "\n- ".join(problems), file=sys.stderr, flush=True)


def determinism_state() -> dict[str, Any]:
    """Recorded, never compared: timed runs leave torch determinism off."""
    return {
        "deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()),
        "TORCH_DETERMINISTIC": os.environ.get("TORCH_DETERMINISTIC"),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def node_id() -> dict[str, Any]:
    """Which machine this process ran on (recorded, never digested)."""
    return {"node": platform.node()}


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


# ---------------------------------------------------------------------------
# Host-calibration probe: one fixed unit of pure-host work (``Snapshot.initial`` +
# ``solution_cost``) timed right before every timed rollout, outside the solve
# clock.  Comparing its median between two passes separates "the passes got
# different CPU shares" from "the algorithms differ".  It always runs on a
# CPU-resident copy of the instance: on a GPU-resident one the element-wise distance
# reads would time device->host transfers instead of host contention.
# ---------------------------------------------------------------------------
def host_calibration_probe(
    probe_inst: CVRPInstance,
    cfg: ArchConfig,
) -> dict[str, Any]:
    """Time one ``Snapshot.initial`` + ``solution_cost`` on CPU-resident data."""
    if probe_inst.device.type != "cpu":
        raise ValueError(
            "the host-calibration probe requires a CPU-resident instance, got "
            f"{probe_inst.device}: on a device-resident instance it would time "
            "device->host transfers instead of host contention")
    started = time.perf_counter()
    snap = Snapshot.initial(cfg, probe_inst)
    cost = float(probe_inst.solution_cost(snap.routes))
    finished = time.perf_counter()
    return {
        "seconds": finished - started,
        "started_mark": started,
        "finished_mark": finished,
        "work": "Snapshot.initial + solution_cost on a CPU-resident instance",
        "residency": str(probe_inst.device),
        "scope": (
            "EXCLUDED from the solve clock and from the grants; compare its "
            "median between passes to detect different per-process CPU shares"),
        "reference_cost": cost,
    }


# ---------------------------------------------------------------------------
# Output document and resume
# ---------------------------------------------------------------------------
# Invocation keys that describe the machine, not the run: with --allow-pin-mismatch a
# --resume may continue a document whose invocation differs only in these.
_MACHINE_INVOCATION_KEYS = ("execution_pin", "pin_comparison")


def _run_invocation_digest(invocation: dict[str, Any]) -> str:
    return json_digest({k: v for k, v in invocation.items()
                        if k not in _MACHINE_INVOCATION_KEYS})


def open_output(
    path: Path,
    expected: dict[str, Any],
    *,
    resume: bool,
    allow_pin_mismatch: bool = False,
) -> dict[str, Any]:
    """Create ``path`` from ``expected``, or (``resume``) reopen a matching document.

    With ``allow_pin_mismatch`` a resumed document may have been started on another
    machine class: its invocation must then match everywhere but the execution pin
    (the document keeps its original invocation).
    """
    if not path.exists():
        atomic_write_json(path, expected)
        return expected
    if not resume:
        raise FileExistsError(
            f"{path} already exists; pass --resume for a matching incomplete run "
            "or choose a new --out")
    actual = json.loads(path.read_text())
    if actual.get("kind") != expected["kind"]:
        raise ValueError(
            f"cannot resume {path}: not a {expected['kind']} artifact")
    if actual.get("invocation_sha256") != expected["invocation_sha256"]:
        same_run = (allow_pin_mismatch and isinstance(actual.get("invocation"), dict)
                    and _run_invocation_digest(actual["invocation"])
                    == _run_invocation_digest(expected["invocation"]))
        if not same_run:
            raise ValueError(
                f"cannot resume {path}: invocation digest differs (it also covers "
                "the execution pin: machine class, fan-out width, thread pins; "
                f"{ALLOW_PIN_MISMATCH_FLAG} resumes across machines)")
        problems = pin_mismatches(actual["invocation"].get("execution_pin") or {},
                                  expected["invocation"]["execution_pin"],
                                  label="document")
        if problems:
            warn_pin_mismatch(problems, against=f"execution pin {path} was started with")
    if not isinstance(actual.get("rows"), list):
        raise ValueError(f"cannot resume {path}: rows is not a list")
    return cast(dict[str, Any], actual)


def append_execution_history(output: dict[str, Any], *, allow_pin_mismatch: bool = False,
                             execution_pin: dict[str, Any] | None = None) -> None:
    """Record this execution; refuse to continue a document's rows on another machine.

    ``allow_pin_mismatch`` lets the rows continue on another machine; the entry then
    records the flag and this machine's ``execution_pin``.
    """
    history = output.get("execution_history")
    if not isinstance(history, list):
        raise ValueError(
            "artifact's execution_history is not a list: its timing provenance "
            "is unusable. Re-run under a new --out rather than continuing")
    node = node_id()
    previous = [
        entry for entry in history
        if isinstance(entry, dict) and entry.get("node_id", {}).get("node")
    ]
    if previous and output["rows"]:
        first = previous[0]["node_id"]["node"]
        if first != node["node"] and not allow_pin_mismatch:
            raise ValueError(
                f"refusing to resume: this document's rows were timed on node "
                f"{first!r} and this execution is on node {node['node']!r}. Re-run "
                f"the whole pass on one machine under a new --out, or pass "
                f"{ALLOW_PIN_MISMATCH_FLAG} to continue here")
        if first != node["node"]:
            print(f"WARNING: {ALLOW_PIN_MISMATCH_FLAG}: continuing rows timed on node "
                  f"{first!r} on node {node['node']!r}", file=sys.stderr, flush=True)
    entry: dict[str, Any] = {
        "node_id": node,
        "started_utc": utc_now(),
        "determinism": determinism_state(),
    }
    if allow_pin_mismatch:
        entry["allow_pin_mismatch"] = True
        entry["execution_pin"] = execution_pin
    history.append(entry)
    output["execution_history"] = history


def dispatch_order(
    units: list[tuple[int, int]],
    *,
    dispatch_seed: int,
) -> list[tuple[int, int]]:
    """A private ``random.Random(dispatch_seed)`` permutation of the work units.

    Slow drift of the machine over a pass (thermal, allocator) then lands as noise
    across instances rather than as an instance-id trend; row content does not
    depend on the order.
    """
    shuffled = list(units)
    random.Random(dispatch_seed).shuffle(shuffled)
    return shuffled


# ---------------------------------------------------------------------------
# Limit record: one elapsed-time limit T per key, applied to every instance and
# reading seed of the panels the key serves (the equal-time classical arm and
# the HGS reference).  Schema:
#   {"kind": "equal_time_limit_record_v1", "entry": ..., "execution_pin": {...},
#    "keys": {KEY: {"T_seconds", "status", "serves": [...], ...}}}
# A ``serves`` entry is a panel content_sha256 (the whole panel) or
# ``{"content_sha256": ..., "prefix": k}`` (only instances [0:k] of that panel).
# ---------------------------------------------------------------------------
LIMIT_RECORD_KIND = "equal_time_limit_record_v1"
_LIMIT_RECORD_FINAL = "final"
# How to produce a limit record for the machine at hand (quoted in pin refusals).
LIMIT_RECORD_HINT = (
    "A time limit is only meaningful on the machine class it was measured on. To "
    "produce a limit record for this machine, time the learned arm on the calibration "
    "panels here and turn those runs into a record with `nralns report "
    f"time-limits`; or pass {ALLOW_PIN_MISMATCH_FLAG} to run with the recorded limits "
    "anyway (the mismatching fields are recorded in the document)")


def _serves_panel(serves: Any, content_sha256: str, selected_size: int) -> bool:
    """Whether ``serves`` covers instances [0:selected_size) of the panel."""
    for item in serves if isinstance(serves, list) else []:
        if isinstance(item, str):
            if item == content_sha256:
                return True
        elif isinstance(item, dict) and item.get("content_sha256") == content_sha256:
            prefix = item.get("prefix")
            if prefix is None:
                return True
            if (not isinstance(prefix, bool) and isinstance(prefix, int)
                    and 0 < selected_size <= prefix):
                return True
    return False


def load_limit_record(
    path: str | Path,
    *,
    key: str,
    panel_content_sha256: str,
    selected_size: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Read + validate a limit record; ``(document, fingerprint, key entry, limit_source)``.

    Refuses (``ValueError``) an unreadable file, a wrong ``kind``, a missing ``KEY``,
    a key whose ``status`` is not ``final``, a missing / non-positive / non-finite
    ``T_seconds``, a panel prefix no ``serves`` entry covers, and a record without an
    ``execution_pin``.  ``limit_source = {record_sha256, entry, key, T_seconds}`` is
    what every consumer records.
    """
    source = Path(path).expanduser()
    try:
        document = json.loads(source.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read limit record {source}: {exc}") from exc
    kind = document.get("kind") if isinstance(document, dict) else None
    if kind != LIMIT_RECORD_KIND:
        raise ValueError(
            f"limit-record REFUSAL: {source} is not a {LIMIT_RECORD_KIND} "
            f"document (kind={kind!r})")
    keys = document.get("keys")
    if not isinstance(keys, dict) or key not in keys:
        raise ValueError(
            f"limit-record REFUSAL: {source} has no key {key!r} (keys: "
            f"{sorted(keys) if isinstance(keys, dict) else None})")
    entry = keys[key]
    if not isinstance(entry, dict):
        raise ValueError(f"limit-record REFUSAL: {source} key {key!r} is not an object")
    if entry.get("status") != _LIMIT_RECORD_FINAL:
        raise ValueError(
            f"limit-record REFUSAL: {source} key {key!r} has status "
            f"{entry.get('status')!r}, not {_LIMIT_RECORD_FINAL!r}; a non-final key "
            "may not be consumed")
    t_raw = entry.get("T_seconds")
    if (isinstance(t_raw, bool) or not isinstance(t_raw, (int, float))
            or not math.isfinite(float(t_raw)) or not float(t_raw) > 0.0):
        raise ValueError(
            f"limit-record REFUSAL: {source} key {key!r} has an invalid "
            f"T_seconds {t_raw!r} (a finite positive number is required)")
    if not _serves_panel(entry.get("serves"), panel_content_sha256, selected_size):
        raise ValueError(
            f"limit-record REFUSAL: panel content_sha256 {panel_content_sha256} "
            f"[0:{selected_size}] is not served by {source} key {key!r} "
            f"(keys[{key!r}].serves, declared prefixes included); T({key}) may only "
            "be applied to the panels its calibration serves")
    if not isinstance(document.get("execution_pin"), dict):
        raise ValueError(
            f"limit-record REFUSAL: {source} carries no execution_pin to compare "
            "this pass's pinned configuration against")
    fingerprint = source_fingerprint(source)
    limit_source = {
        "record_sha256": fingerprint["sha256"],
        "entry": document.get("entry"),
        "key": key,
        "T_seconds": float(t_raw),
    }
    return document, fingerprint, entry, limit_source


# ---------------------------------------------------------------------------
# Default run locations
# ---------------------------------------------------------------------------
def project_root() -> Path:
    """The directory relative run paths resolve against (the working directory)."""
    return Path.cwd()


def output_dir() -> Path:
    """The default parent of run directories, ``./runs``."""
    return Path.cwd() / "runs"
