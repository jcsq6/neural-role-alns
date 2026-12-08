"""CVRPLIB (VRPLIB) instances and reference solutions -> native panel artifacts.

Subcommands
-----------
``import OUT.json --instance-list TXT --solutions-dir DIR``
    Parse every listed ``.vrp`` and its ``<stem>.sol``, check every pair, and -- only
    if every file passes -- write one panel (single-n, or mixed-n with
    ``distribution.n_customers: "per-instance"``), reload it with
    :func:`~nralns.panels.format.load_panel` and assert the round trip
    bit-exactly. A failing file aborts the import; it is never repaired.
``xml100 OUT.json --instances-7z P --solutions-7z P``
    The paper's XML100 panel ``XML100_S756v2`` (756 instances): check all 10,000
    published solutions, then take ``_01`` and ``_02`` of each of the 378 generator
    groups ``XML100_<ABCD>``. Order: all first picks (groups ascending), then all second
    picks, so the prefix ``[0:378]`` holds one instance per group. A pick whose published
    solution fails the check is refused.
``x OUT_DIR --archive X.7z --solutions-dir DIR``
    The paper's X panels: the 100 instances of set X ordered by size, split into
    ``X_S1`` (n <= 300, 43), ``X_S2`` (300 < n <= 500, 25), ``X_S3a`` (500 < n <= 750,
    19) and ``X_S3b`` (n > 750, 13); n counts customers.

Sources (both subcommands verify the archives' sha256 and extract them with ``7z``)
----------------------------------------------------------------------------------
* XML100 (Queiroga, Sadykov, Uchoa & Vidal): https://galgos.inf.puc-rio.br/cvrplib/en/xml100,
  archives https://galgos.inf.puc-rio.br/cvrplib/uploads/files/xml100/instances.7z
  (:data:`XML100_INSTANCES`) and .../xml100/solutions.7z (:data:`XML100_SOLUTIONS`);
  any other version of either archive is refused. Its ``.sol`` files sit at the top
  level of the solutions archive.
* X (Uchoa et al.): https://galgos.inf.puc-rio.br/cvrplib/en/download/instance-set/17
  (:data:`X_ARCHIVE_SHA256`). The reference solutions are the per-instance best-known
  solutions ``https://galgos.inf.puc-rio.br/cvrplib/en/download/bks/<id>`` as of
  8 October 2026 with their ``NB_ROUTES`` / ``CPU_TIME`` lines removed (not the
  archive's ``.sol`` files, four of which are stale). Later best-known solutions
  change ``OPT`` and the panel digest.

Parser (refusals)
-----------------
Only ``TYPE: CVRP``, ``EDGE_WEIGHT_TYPE: EUC_2D``, integer node coordinates, a single
depot at node 1 with demand 0, customer demands in ``(0, Q]``, node ids exactly
``1..DIMENSION``; any ``DISTANCE`` / ``DURATION`` / ``SERVICE_TIME`` key or section,
unknown header key or section is refused. Solutions: ``Route #k: c1 c2 ...`` lines
(customer ids 1..n = VRPLIB nodes 2..n+1, the LOCAL convention), one integer
``Cost`` and at most one ``Time <seconds>`` line (the solver's run time, ignored).

Solution check (integer data only)
----------------------------------
Exact coverage (every customer 1..n exactly once, no empty route), integer route
loads <= Q, and the integer nint EUC_2D recost (``floor(d + 0.5)`` per edge, float64
``d``) equal to the stated ``Cost``.

Normalization
-------------
Coordinates ``(P - min) / S`` per axis with ``S`` the larger axis range
(aspect-preserving; float64 arithmetic, stored float32); demand ratios
``float32(d) / Q`` exactly as ``CVRPInstance.random``. The fleet is unlimited. The
per-instance ``cvrplib`` block keeps the original integer data (``Q``, ``demands``,
``coords_original`` depot first), ``S``, ``origin``, the reference cost ``OPT`` and its
routes ``opt_routes``, ``opt_float_cost`` (those routes in the float32 panel metric),
``opt_reachable`` and ``opt_reachable_learned_repair_rule``.

Reachability of the reference solution
--------------------------------------
A capacity rule can rebuild an exactly-full route (integer load ``Q``) only if it
accepts inserting some customer of the route into the rest of it. Three rules are
checked on every exactly-full route of the reference (:func:`reach`):

* the default classical-repair rule, the one the solver runs without
  ``--capacity-tolerance-q``: the float32 comparison of
  ``search/operators._insertion_costs`` (``fl32(load) + fl32(ratio) <= 1``). Float32
  ratio sums make some exactly-full routes fail it (thirteen ratios ``1/13`` sum to
  ``1.0000001``); ``opt_reachable`` records it.
* the same comparison with the capacity tolerance ``0.5 / Q`` added to the bound
  (``--capacity-tolerance-q``, :func:`~nralns.search.operators.capacity_tolerance_slack`):
  it accepts every exactly-full route and still rejects every over-full one. Reported
  by ``xml100`` only (all 756 reachable); not stored in the panel.
* the learned repair decoder's default rule, float64 ``load + dc <= 1.0 + 1e-9`` (also
  the initial construction's); ``opt_reachable_learned_repair_rule`` records it. The
  solver does not use it: its repair is classical. With ``--capacity-tolerance-q`` the
  learned decoder, too, accepts every exactly-full route.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from ..cli import Refusal
from ..evaluation.execution import sha256_file
from ..instance import CVRPInstance
from ..search.operators import (
    _insertion_costs,
    _route_loads,
    capacity_tolerance_slack,
    load_limit,
)
from .format import (
    PANEL_ROLES,
    PER_INSTANCE,
    PanelRole,
    build_panel_document,
    load_panel,
    save_panel_document,
)

# The learned repair decoder's default capacity rule: load + dc <= 1.0 + 1e-9 (float64).
DEFAULT_KIND = "cvrplib-normalized"
# The imported panels' distribution note. It is covered by the panel digest of the released
# panel files, so it stays byte-identical, including the module names it gives
# (helpers/classical.py is nralns.search.operators, repair.py is nralns.search.repair).
DEFAULT_NOTE = (
    "CVRPLIB/VRPLIB CVRP instances normalized to the native format: coordinates "
    "(P - min)/S per axis, S = max per-axis range (aspect-preserving), float32; demand "
    "ratios float32(d)/Q exactly as CVRPInstance.random; distribution.capacity is "
    "nominal (ratios are already capacity-normalized). Per-instance `cvrplib` block "
    "(digest-covered): original integer data, S/origin, the supplied solution's stated "
    "cost OPT and routes (official EUC_2D nint metric; a proven optimum or a best-known "
    "solution), opt_float_cost (those routes in the native float32 panel metric), "
    "opt_reachable (executed classical-repair capacity rule, helpers/classical.py) and "
    "opt_reachable_learned_repair_rule (repair.py rule).")


# The XML100 panel's distribution note and generator record (archive name -> sha256) are
# covered by the released panel's digest and stay byte-identical (the note's module names
# are those of DEFAULT_NOTE; the solutions archive's name is the one the record gives it).
XML100_PANEL_ID = "XML100_S756v2"
XML100_INSTANCES = ("xml100_instances.7z",
                    "f138fd17316a7958401073deeb72d67a11c8ee957d5145454919e27eaf60c1ff")
XML100_SOLUTIONS = ("xml100_solutions_2026-12-07.7z",
                    "69239d2385919c8b009ff6472fa72ade1e47b7deb9a436495f237f44943e011b")
XML100_NOTE = (
    "CVRPLIB XML100 (Queiroga, Sadykov, Uchoa & Vidal 2021) normalized to the native "
    "format: coordinates (P - min)/S per axis, S = max per-axis range (aspect-preserving), "
    "float32; demand ratios float32(d)/Q exactly as CVRPInstance.random; "
    "distribution.capacity is nominal (ratios are already capacity-normalized). "
    "Per-instance `cvrplib` block (digest-covered): original integer data, S/origin, the "
    "published optimum OPT and its routes (official EUC_2D nint metric), opt_float_cost "
    "(those routes in the native float32 panel metric), opt_reachable (executed "
    "classical-repair capacity rule, helpers/classical.py) and "
    "opt_reachable_learned_repair_rule (repair.py rule).")
XML100_N = 100
X_ARCHIVE_SHA256 = "141b45603580ab88c79b830c697c95348393f9105be14b0d70a9b9334f569fcb"
# (panel id, smallest n, largest n) of the X panels; n = customers.
X_PANELS = (("X_S1", 1, 300), ("X_S2", 301, 500), ("X_S3a", 501, 750),
            ("X_S3b", 751, 10**9))
HOLDOUT_ROLE: PanelRole = "untouched-final-holdout"


class Refused(Refusal, ValueError):
    """A file outside the accepted VRPLIB subset."""


# ----------------------------------------------------------------------------- parser
HEADER_OK = frozenset({"NAME", "COMMENT", "TYPE", "DIMENSION", "EDGE_WEIGHT_TYPE",
                       "CAPACITY"})
FORBIDDEN = ("DISTANCE", "DURATION", "SERVICE_TIME")
SECTIONS_OK = frozenset({"NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"})


def parse_vrp_text(text: str, label: str, *, n_customers: int | None = None) -> dict[str, Any]:
    """Strict VRPLIB-subset parse of one ``.vrp`` text (see the module docstring)."""
    hdr: dict[str, str] = {}
    unknown: list[str] = []
    sec: str | None = None
    coords: dict[int, tuple[int, int]] = {}
    dem: dict[int, int] = {}
    depots: list[int] = []
    depot_closed = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line == "EOF":
            continue
        head = (line.split(":", 1)[0].strip().upper() if ":" in line
                else line.split()[0].upper())
        if any(f in head for f in FORBIDDEN):
            raise Refused(f"{label}: forbidden field {head} (distance / duration / "
                          "service-time constraints are not CVRP)")
        if ":" in line and not line[0].isdigit() and line[0] != "-":
            k, v = (x.strip() for x in line.split(":", 1))
            if k not in HEADER_OK:
                unknown.append(k)
            hdr[k] = v
            sec = None
            continue
        if line.endswith("SECTION"):
            if line not in SECTIONS_OK:
                if line.startswith("EDGE_WEIGHT"):
                    raise Refused(f"{label}: {line} (explicit edge weights) refused")
                raise Refused(f"{label}: unsupported section {line}")
            sec = line
            continue
        a = line.split()
        try:
            if sec == "NODE_COORD_SECTION":
                if len(a) != 3:
                    raise Refused(f"{label}: bad coord line {line!r}")
                i, x, y = int(a[0]), float(a[1]), float(a[2])
                if x != int(x) or y != int(y):
                    raise Refused(f"{label}: non-integer coordinate {line!r}")
                if i in coords:
                    raise Refused(f"{label}: duplicate node {i}")
                coords[i] = (int(x), int(y))
            elif sec == "DEMAND_SECTION":
                if len(a) != 2 or int(a[0]) in dem:
                    raise Refused(f"{label}: bad demand line {line!r}")
                dem[int(a[0])] = int(a[1])
            elif sec == "DEPOT_SECTION":
                if depot_closed:
                    raise Refused(f"{label}: data after DEPOT_SECTION terminator")
                v = int(a[0])
                if v == -1:
                    depot_closed = True
                else:
                    depots.append(v)
            else:
                raise Refused(f"{label}: data outside a section {line!r}")
        except ValueError as exc:
            if isinstance(exc, Refused):
                raise
            raise Refused(f"{label}: unparsable line {line!r}") from exc
    weight = hdr.get("EDGE_WEIGHT_TYPE")
    if weight == "EXPLICIT":
        raise Refused(f"{label}: EDGE_WEIGHT_TYPE EXPLICIT (explicit edge weights) refused")
    if unknown:
        raise Refused(f"{label}: unknown header key(s) {unknown}")
    if hdr.get("TYPE") != "CVRP":
        raise Refused(f"{label}: TYPE {hdr.get('TYPE')!r} != CVRP")
    if weight != "EUC_2D":
        raise Refused(f"{label}: EDGE_WEIGHT_TYPE {weight!r} != EUC_2D")
    try:
        dim = int(hdr["DIMENSION"])
        capacity = int(hdr["CAPACITY"])
    except (KeyError, ValueError) as exc:
        raise Refused(f"{label}: missing / non-integer DIMENSION or CAPACITY") from exc
    if capacity <= 0:
        raise Refused(f"{label}: CAPACITY {capacity} <= 0")
    if depots != [1] or not depot_closed:
        raise Refused(f"{label}: depot section {depots} (closed={depot_closed}) != "
                      "single depot at node 1")
    if sorted(coords) != list(range(1, dim + 1)) or sorted(dem) != list(range(1, dim + 1)):
        raise Refused(f"{label}: node ids not exactly 1..{dim}")
    if dem[1] != 0:
        raise Refused(f"{label}: depot demand {dem[1]} != 0")
    if any(not (0 < dem[i] <= capacity) for i in range(2, dim + 1)):
        raise Refused(f"{label}: customer demand outside (0, Q]")
    if dim < 2:
        raise Refused(f"{label}: no customers")
    if n_customers is not None and dim - 1 != n_customers:
        raise Refused(f"{label}: n = {dim - 1} != {n_customers}")
    return dict(name=hdr.get("NAME"), Q=capacity, n=dim - 1,
                coords=[list(coords[i]) for i in range(1, dim + 1)],   # depot first
                demand=[dem[i] for i in range(2, dim + 1)])           # customers 1..n


def parse_sol_text(text: str, label: str) -> dict[str, Any]:
    """``Route #k: ...`` lines + one integer ``Cost`` + at most one ``Time <seconds>``
    (keywords case-insensitive; the time is ignored)."""
    routes: list[list[int]] = []
    cost: int | None = None
    time_seen = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("Route"):
            head, _, body = line.partition(":")
            if not head.replace("Route", "").strip().startswith("#"):
                raise Refused(f"{label}: bad route line {line!r}")
            try:
                routes.append([int(t) for t in body.split()])
            except ValueError as exc:
                raise Refused(f"{label}: bad route line {line!r}") from exc
        elif line.lower().startswith("cost"):
            if cost is not None:
                raise Refused(f"{label}: two Cost lines")
            try:
                c = float(line.split()[1])
            except (IndexError, ValueError) as exc:
                raise Refused(f"{label}: bad Cost line {line!r}") from exc
            if c != int(c):
                raise Refused(f"{label}: non-integer Cost {c}")
            cost = int(c)
        elif line.lower().startswith("time") and len(line.split()) == 2:
            if time_seen:
                raise Refused(f"{label}: two Time lines")
            try:
                seconds = float(line.split()[1])
            except ValueError as exc:
                raise Refused(f"{label}: bad Time line {line!r}") from exc
            if not seconds >= 0:
                raise Refused(f"{label}: bad Time line {line!r}")
            time_seen = True
        else:
            raise Refused(f"{label}: unexpected solution line {line!r}")
    if cost is None:
        raise Refused(f"{label}: no Cost line")
    return dict(routes=routes, cost=cost)


# ---------------------------------------------------------------------- official metric
def nint_euc2d_matrix(coords: Sequence[Sequence[int]]) -> np.ndarray:
    """VRPLIB EUC_2D: ``floor(sqrt(dx^2 + dy^2) + 0.5)`` per pair (float64), int64."""
    points = np.asarray(coords, dtype=np.float64)
    dist = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
    return np.floor(dist + 0.5).astype(np.int64)


def official_cost(matrix: np.ndarray, routes: list[list[int]]) -> int:
    """Integer cost of LOCAL-id routes (depot 0 implied at both ends) under ``matrix``."""
    total = 0
    for route in routes:
        seq = [0, *route, 0]
        total += int(sum(int(matrix[a, b]) for a, b in zip(seq[:-1], seq[1:])))
    return total


def check_solution(inst: dict[str, Any], sol: dict[str, Any]) -> tuple[bool, list[str], int]:
    """The import check (integer data only): (pass, failure reasons, integer recost)."""
    n, capacity = inst["n"], inst["Q"]
    matrix = nint_euc2d_matrix(inst["coords"])
    routes = sol["routes"]
    why: list[str] = []
    flat = [c for r in routes for c in r]
    if sorted(flat) != list(range(1, n + 1)) or any(len(r) == 0 for r in routes):
        cnt = Counter(flat)
        dup = sorted(c for c, k in cnt.items() if k > 1)
        miss = sorted(set(range(1, n + 1)) - set(flat))
        bad = sorted(c for c in cnt if not 1 <= c <= n)
        why.append(
            f"coverage (visits {len(set(flat) & set(range(1, n + 1)))}/{n} customers; "
            f"duplicated {dup}; missing {len(miss)}; out-of-range {bad}; empty routes "
            f"{sum(len(r) == 0 for r in routes)})")
    loads = [sum(inst["demand"][c - 1] for c in r if 1 <= c <= n) for r in routes]
    if any(load > capacity for load in loads):
        why.append(f"load > Q ({max(loads)} > {capacity})")
    recost = official_cost(matrix, [[c if 1 <= c <= n else 0 for c in r] for r in routes])
    if recost != sol["cost"]:
        why.append(f"recost {recost} != stated {sol['cost']}")
    return not why, why, recost


# ------------------------------------------------------------------------ normalization
def normalize(inst: dict[str, Any]) -> dict[str, Any]:
    """Native coordinates / demand ratios (float64 arithmetic, stored float32)."""
    points = np.asarray(inst["coords"], dtype=np.float64)
    lo = points.min(0)
    scale = float((points.max(0) - lo).max())
    if not scale > 0:
        raise Refused(f"{inst.get('name')}: all nodes coincide (S = 0)")
    normalized = ((points - lo) / scale).astype(np.float32)
    demand = (torch.tensor(inst["demand"], dtype=torch.int64).float()
              / float(inst["Q"]))                                   # == CVRPInstance.random
    return dict(depot=[float(v) for v in normalized[0]],
                coords=[[float(v) for v in row] for row in normalized[1:]],
                demand=demand.tolist(),
                S=int(scale) if scale == int(scale) else scale,
                origin=[int(v) for v in lo])


def loader_instance(item: dict[str, Any]) -> CVRPInstance:
    """Byte-for-byte the construction ``panels.format.load_panel`` performs."""
    depot = torch.tensor(item["depot"], dtype=torch.float32)
    coords = torch.tensor(item["coords"], dtype=torch.float32)
    demand = torch.tensor(item["demand"], dtype=torch.float32)
    allc = torch.cat([depot[None, :], coords], dim=0)
    distance = torch.cdist(allc, allc, compute_mode="donot_use_mm_for_euclid_dist")
    return CVRPInstance(depot=depot, coords=coords, demand=demand, distance=distance)


def reach(inst: CVRPInstance, routes: list[list[int]], dem_int: list[int],
          capacity: int, *, tolerance: bool = False) -> dict[str, int]:
    """Per exactly-full route: can some / every / the listed-last customer x be
    re-inserted into the solution minus x? ``cl_*``: the classical-repair rule the
    solver runs, ``search/operators._insertion_costs`` (finite cost at a slot of that
    route); ``lr_*``: the learned repair decoder's default float64
    ``load + dc <= 1.0 + 1e-9``; with ``tolerance``, also ``tol_*``: the classical
    comparison against :func:`~nralns.search.operators.load_limit` with the capacity
    tolerance's slack ``0.5 / Q``."""
    out = dict(full=0, cl_any=0, cl_all=0, cl_last=0, lr_any=0, lr_all=0, lr_last=0)
    if tolerance:
        out.update(tol_any=0, tol_all=0, tol_last=0)
    bound = load_limit(capacity_tolerance_slack(capacity))
    ratios = inst.demand.tolist()
    for ri, r in enumerate(routes):
        if sum(dem_int[c - 1] for c in r) != capacity:
            continue
        out["full"] += 1
        cl, lr, tol = [], [], []
        for x in r:
            rs = [list(rr) for rr in routes]
            rs[ri] = [c for c in r if c != x]
            loads = _route_loads(inst, rs)
            cost, slots = _insertion_costs(inst, rs, loads, [x])
            cl.append(any(math.isfinite(float(cost[p, 0]))
                          for p, (rid, _) in enumerate(slots) if rid == ri))
            if tolerance:
                # _insertion_costs' comparison (float32 load + float32 ratio against a
                # Python-float bound) for the slots of route ri, which share one load
                load = torch.tensor([loads[ri]], device=inst.device)
                tol.append(bool(load + inst.demand[x - 1:x] <= bound))
            s = 0.0
            for c in rs[ri]:
                s += ratios[c - 1]
            lr.append(s + ratios[x - 1] <= load_limit())
        out["cl_any"] += any(cl)
        out["cl_all"] += all(cl)
        out["cl_last"] += cl[-1]
        out["lr_any"] += any(lr)
        out["lr_all"] += all(lr)
        out["lr_last"] += lr[-1]
        if tolerance:
            out["tol_any"] += any(tol)
            out["tol_all"] += all(tol)
            out["tol_last"] += tol[-1]
    return out


def build_item(name: str, inst: dict[str, Any], sol: dict[str, Any], *,
               tolerance: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """One panel instance payload (with its ``cvrplib`` block) + its diagnostics
    (``tolerance``: also the capacity-tolerance reachability, see :func:`reach`)."""
    nz = normalize(inst)
    item: dict[str, Any] = dict(depot=nz["depot"], coords=nz["coords"], demand=nz["demand"])
    native = loader_instance(item)
    routes = sol["routes"]
    opt_float_cost = float(native.solution_cost(routes))
    rch = reach(native, routes, inst["demand"], inst["Q"], tolerance=tolerance)
    item["cvrplib"] = dict(
        name=name, Q=inst["Q"], demands=inst["demand"], coords_original=inst["coords"],
        S=nz["S"], origin=nz["origin"], OPT=sol["cost"], opt_routes=routes,
        opt_float_cost=opt_float_cost,
        opt_reachable=bool(rch["cl_any"] == rch["full"]),
        opt_reachable_learned_repair_rule=bool(rch["lr_any"] == rch["full"]))
    diag = dict(name=name, n=inst["n"], Q=inst["Q"], routes=len(routes),
                D=100.0 * (nz["S"] * opt_float_cost - sol["cost"]) / sol["cost"], **rch)
    return item, diag


# ------------------------------------------------------------------------------- files
def _read_instance_list(listing: Path) -> list[Path]:
    """``.vrp`` paths, one per line (relative to the list's directory; ``#`` comments)."""
    paths = []
    for line in listing.read_text().splitlines():
        entry = line.strip()
        if entry and not entry.startswith("#"):
            path = Path(entry)
            paths.append(path if path.is_absolute() else listing.parent / path)
    return paths


def _parse_pairs(paths: list[Path], solutions_dir: Path, *, n_customers: int | None
                 ) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Parse + check every (vrp, sol) pair; returns (parsed, refused-reasons)."""
    parsed: dict[str, dict[str, Any]] = {}
    refused: dict[str, str] = {}
    for path in paths:
        name = path.stem
        sol_path = solutions_dir / f"{name}.sol"
        try:
            inst = parse_vrp_text(path.read_text(), path.name, n_customers=n_customers)
            if not sol_path.exists():
                raise Refused(f"{name}: no solution file {sol_path}")
            sol = parse_sol_text(sol_path.read_text(), sol_path.name)
        except Refused as exc:
            refused[name] = str(exc)
            continue
        if inst["name"] != name:
            refused[name] = f"{path.name}: NAME {inst['name']!r} != file stem {name!r}"
            continue
        ok, why, recost = check_solution(inst, sol)
        parsed[name] = dict(inst=inst, sol=sol, ok=ok, why=why, recost=recost,
                            vrp_sha256=sha256_file(path), sol_sha256=sha256_file(sol_path))
    return parsed, refused


def _write_report(path: str | Path | None, report: dict[str, Any]) -> None:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(report, indent=1) + "\n")


def import_panel(
    paths: list[Path],
    solutions_dir: Path,
    out_path: str | Path,
    *,
    panel_id: str,
    role: PanelRole,
    n_customers: int | None = None,
    kind: str = DEFAULT_KIND,
    note: str = DEFAULT_NOTE,
    generator: dict[str, Any] | None = None,
    report_path: str | Path | None = None,
    tolerance: bool = False,
) -> dict[str, Any]:
    """Import ``paths`` (panel order) as one panel; returns the import report.

    ``generator`` defaults to ``{kind: cvrplib-import, seed: 0, source_files_sha256}``
    over every ``.vrp`` / ``.sol`` pair. ``tolerance`` adds the reachability of the
    reference solutions under the capacity tolerance to the report (not to the panel).
    """
    if not paths:
        raise Refusal("no instances given")
    dup = sorted(s for s, k in Counter(p.stem for p in paths).items() if k > 1)
    if dup:
        raise Refusal(f"duplicate instance names {dup}")
    parsed, refused = _parse_pairs(paths, solutions_dir, n_customers=n_customers)
    failing = {name: p["why"] for name, p in parsed.items() if not p["ok"]}
    report: dict[str, Any] = dict(files=len(paths), refused=refused, errata=failing)
    if refused or failing:
        _write_report(report_path, report)
        lines = [f"  REFUSED {k}: {v}" for k, v in sorted(refused.items())]
        lines += [f"  GATE {k}: {'; '.join(v)}" for k, v in sorted(failing.items())]
        raise Refusal(
            f"import refused: {len(refused)} file(s) outside the VRPLIB subset, "
            f"{len(failing)} solution(s) failing the check -- exclude them explicitly:\n"
            + "\n".join(lines))
    names = [p.stem for p in paths]
    built = {name: build_item(name, parsed[name]["inst"], parsed[name]["sol"],
                              tolerance=tolerance)
             for name in names}
    sizes = sorted({parsed[name]["inst"]["n"] for name in names})
    n_field: int | str = sizes[0] if len(sizes) == 1 else PER_INSTANCE
    if generator is None:
        generator = {"kind": "cvrplib-import", "seed": 0, "source_files_sha256": {
            name: {"vrp": parsed[name]["vrp_sha256"], "sol": parsed[name]["sol_sha256"]}
            for name in names}}
    distribution = {"kind": kind, "n_customers": n_field, "capacity": 1.0,
                    "coordinate_dtype": "float32", "demand_dtype": "float32",
                    "note": note}
    doc = build_panel_document(
        panel_id=panel_id, role=role, generator=generator,
        distribution=distribution, instances=[built[name][0] for name in names])
    out = save_panel_document(out_path, doc)
    panel = load_panel(out, device="cpu")                 # digest + shape re-check
    assert panel.content_sha256 == doc["content_sha256"] and panel.size == len(names)
    for name, loaded in zip(names, panel.instances):
        ref = loader_instance(built[name][0])
        assert torch.equal(loaded.depot, ref.depot) and torch.equal(loaded.coords, ref.coords)
        assert torch.equal(loaded.demand, ref.demand)
        assert torch.equal(loaded.distance, ref.distance)
        block = built[name][0]["cvrplib"]
        assert float(loaded.solution_cost(block["opt_routes"])) == block["opt_float_cost"]
    diags = [built[name][1] for name in names]
    report.update(
        panel=dict(path=str(out), id=panel.panel_id, role=panel.role,
                   content_sha256=panel.content_sha256, file_sha256=sha256_file(out),
                   size=panel.size, n_customers=n_field, members=names),
        sizes=dict(Counter(parsed[name]["inst"]["n"] for name in names)),
        opt_reachable=sum(built[name][0]["cvrplib"]["opt_reachable"] for name in names),
        opt_reachable_learned_repair_rule=sum(
            built[name][0]["cvrplib"]["opt_reachable_learned_repair_rule"]
            for name in names),
        unreachable=[name for name in names
                     if not built[name][0]["cvrplib"]["opt_reachable"]],
        D_j_pct=dict(mean=float(np.mean([d["D"] for d in diags])),
                     max=float(np.max([d["D"] for d in diags])),
                     min=float(np.min([d["D"] for d in diags]))),
        per_instance=diags)
    tail = ""
    if tolerance:
        report.update(
            opt_reachable_capacity_tolerance_q=sum(d["tol_any"] == d["full"] for d in diags),
            unreachable_capacity_tolerance_q=[d["name"] for d in diags
                                              if d["tol_any"] < d["full"]])
        tail = (f"  under the capacity tolerance "
                f"{report['opt_reachable_capacity_tolerance_q']}/{panel.size}")
    _write_report(report_path, report)
    print(json.dumps(panel.reference(), indent=2))
    print(f"{panel.panel_id}: content_sha256 {panel.content_sha256}  file sha256 "
          f"{report['panel']['file_sha256']}  size {panel.size}  n {n_field}  "
          f"opt_reachable {report['opt_reachable']}/{panel.size}{tail}")
    return report


def _check_pin(archive: Path, expected_sha256: str) -> None:
    if not archive.is_file():
        raise Refusal(f"{archive}: no such file")
    actual = sha256_file(archive)
    if actual != expected_sha256:
        raise Refusal(f"{archive}: sha256 {actual} != pinned {expected_sha256}")


def _extract(archive: Path, expected_sha256: str, dest: Path) -> None:
    _check_pin(archive, expected_sha256)
    subprocess.run(["7z", "x", "-y", f"-o{dest}", str(archive)], check=True,
                   stdout=subprocess.DEVNULL)


# ----------------------------------------------------------------- benchmark selections
def select_xml100(names: list[str], passing: set[str]) -> list[str]:
    """The XML100 panel members in panel order: ``_01`` of every generator group
    (ascending), then ``_02`` of every group.

    ``names`` are all ``XML100_<ABCD>_<id>`` stems; ``passing`` those whose published
    solution passes :func:`check_solution`. A pick that does not pass is refused.
    """
    groups = sorted({nm.split("_")[1] for nm in names})
    members = [f"XML100_{g}_{pick}" for pick in ("01", "02") for g in groups]
    failing = [nm for nm in members if nm not in passing]
    if failing:
        raise Refusal(f"the published solutions of these XML100 picks fail the check: {failing}")
    return members


def import_xml100(args: argparse.Namespace) -> None:
    _check_pin(Path(args.solutions_7z), XML100_SOLUTIONS[1])
    with tempfile.TemporaryDirectory(prefix="xml100-") as raw:
        ex = Path(raw)
        _extract(Path(args.instances_7z), XML100_INSTANCES[1], ex)
        _extract(Path(args.solutions_7z), XML100_SOLUTIONS[1], ex / "solutions")
        sol_dir = ex / "solutions"
        names = sorted(p.stem for p in (ex / "instances").glob("*.vrp"))
        if names != sorted(p.stem for p in sol_dir.glob("*.sol")):
            raise Refusal("the XML100 archives do not hold one solution per instance")
        parsed = {}
        for nm in names:
            inst = parse_vrp_text((ex / "instances" / f"{nm}.vrp").read_text(), nm,
                                  n_customers=XML100_N)
            sol = parse_sol_text((sol_dir / f"{nm}.sol").read_text(), nm)
            if check_solution(inst, sol)[0]:
                parsed[nm] = (inst, sol)
        members = select_xml100(names, set(parsed))
        print(f"{len(names)} instances, {len(names) - len(parsed)} failing the check; "
              f"{len(members)} selected")
        report = import_panel(
            [ex / "instances" / f"{nm}.vrp" for nm in members], sol_dir, args.out,
            panel_id=XML100_PANEL_ID, role=HOLDOUT_ROLE, n_customers=XML100_N,
            kind="cvrplib-xml100-normalized", note=XML100_NOTE,
            generator={"kind": "cvrplib-import", "seed": 0, "archive_sha256": dict(
                (XML100_INSTANCES, XML100_SOLUTIONS))},
            tolerance=True)
    if args.report:
        _write_report(args.report, {
            "selection": dict(files=len(names), failing=sorted(set(names) - set(parsed))),
            **report,
            "published_optima": _optima_reachability(parsed)})


def _optima_reachability(parsed: dict[str, tuple[dict[str, Any], dict[str, Any]]]
                         ) -> dict[str, int]:
    """Instances (of all whose published solution passes the check) whose reference
    solution each capacity rule of :func:`reach` cannot rebuild."""
    rules = ("classical", "capacity_tolerance_q", "learned_repair_rule")
    unreachable = dict.fromkeys(rules, 0)
    for inst, sol in parsed.values():
        nz = normalize(inst)
        native = loader_instance(dict(depot=nz["depot"], coords=nz["coords"],
                                      demand=nz["demand"]))
        r = reach(native, sol["routes"], inst["demand"], inst["Q"], tolerance=True)
        for rule, prefix in zip(rules, ("cl", "tol", "lr")):
            unreachable[rule] += r[f"{prefix}_any"] < r["full"]
    return {"instances": len(parsed),
            **{f"unreachable_{rule}": count for rule, count in unreachable.items()}}


def import_x(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    with tempfile.TemporaryDirectory(prefix="cvrplib-x-") as raw:
        ex = Path(raw)
        _extract(Path(args.archive), X_ARCHIVE_SHA256, ex)
        size = {p: parse_vrp_text(p.read_text(), p.name)["n"]
                for p in ex.rglob("X-n*.vrp")}
        ordered = sorted(size, key=size.__getitem__)
        for panel_id, lo, hi in X_PANELS:
            import_panel(
                [p for p in ordered if lo <= size[p] <= hi], Path(args.solutions_dir),
                out_dir / f"{panel_id}.json", panel_id=panel_id, role=HOLDOUT_ROLE,
                kind="cvrplib-x-normalized",
                report_path=out_dir / f"{panel_id}.report.json" if args.reports else None)


# ------------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nralns panel",
        description="Build panels from CVRPLIB (VRPLIB) instances and reference solutions")
    commands = parser.add_subparsers(dest="command", required=True)

    imp = commands.add_parser(
        "import", help="write a panel from .vrp + .sol files",
        description=(
            "Import CVRPLIB (VRPLIB) instances and their reference solutions as one panel "
            "(Section 4.3). Every listed .vrp file and its <stem>.sol are parsed and checked (exact "
            "customer coverage, route loads within the capacity, the stated integer cost equal to "
            "the EUC_2D recost); any failing file aborts the import. Coordinates are rescaled to the "
            "unit square preserving the aspect ratio and demands are divided by the published "
            "capacity; each instance keeps its original integer data and the reference solution in "
            "a cvrplib block. The written panel is reloaded and checked to round-trip exactly."))
    imp.add_argument("out", help="output panel JSON path")
    imp.add_argument("--panel-id", required=True,
                     help="panel name recorded in the file and in every evaluation document")
    imp.add_argument("--role", required=True, choices=PANEL_ROLES, metavar="ROLE",
                     help=f"the panel's declared use, one of {', '.join(PANEL_ROLES)}: a label "
                          "recorded in the file (it enters the content digest) and in every evaluation "
                          "document; it changes no instance "
                          "and no result. The paper's benchmark panels use untouched-final-holdout")
    imp.add_argument("--instance-list", required=True, metavar="TXT",
                     help="file listing .vrp paths in panel order, one per line "
                          "(relative to the list's directory)")
    imp.add_argument("--solutions-dir", required=True,
                     help="directory holding <stem>.sol for every instance")
    imp.add_argument("--n-customers", type=int, default=None,
                     help="refuse any instance whose n differs (default: any n; "
                          "differing sizes produce a mixed-n panel)")
    imp.add_argument("--kind", default=DEFAULT_KIND,
                     help=f"distribution.kind recorded in the panel (default {DEFAULT_KIND!r})")
    imp.add_argument("--note", default=DEFAULT_NOTE,
                     help="distribution.note recorded in the panel (default: a description of the "
                          "normalization)")
    imp.add_argument("--generator-json", default=None,
                     help="exact generator record (JSON object with an integer 'seed'); "
                          "default: {kind: cvrplib-import, seed: 0, "
                          "source_files_sha256: {...}}")
    imp.add_argument("--report", default=None, help="write the import report JSON here")

    xml = commands.add_parser(
        "xml100", help="build the XML100 benchmark panel",
        description=(
            "Build the paper's XML100 panel XML100_S756v2 (Section 4.3, Table 3): 756 instances "
            "of the XML100 set, two per generator group. All 10,000 published solutions are "
            "checked (exact customer coverage, route loads within the capacity, the stated cost "
            "equal to the EUC_2D recost) and the instances _01 and _02 of each of the 378 groups "
            "are taken; a pick whose published solution fails the check is refused. Both "
            "archives are pinned by SHA-256 (the versions CVRPLIB serves; any other version is "
            "refused). The report counts the published optima each capacity rule can rebuild: "
            "the solver's classical-repair rule, the same with the capacity tolerance 0.5/Q "
            "(--capacity-tolerance-q of evaluate and equal-time), and the learned repair "
            "decoder's default rule. Needs the 7z program."))
    xml.add_argument("out", help="output panel JSON path (XML100_S756v2.json)")
    xml.add_argument("--instances-7z", required=True,
                     help="the XML100 instances archive (instances.7z)")
    xml.add_argument("--solutions-7z", required=True,
                     help="the XML100 solutions archive (solutions.7z)")
    xml.add_argument("--report", default=None,
                     help="write the import report JSON here: the selection, per-instance "
                          "diagnostics and the reachability of the published optima under each "
                          "capacity rule, on the panel and over every instance whose published "
                          "solution passes the check")

    x = commands.add_parser(
        "x", help="build the four CVRPLIB X benchmark panels",
        description=(
            "Build the paper's X panels (Section 4.3, Table 3): the 100 instances of the CVRPLIB X "
            "set, ordered by size and split into X_S1 (n <= 300), X_S2 (300 < n <= 500), X_S3a "
            "(500 < n <= 750) and X_S3b (n > 750), each instance with its best-known solution. The "
            "archive's SHA-256 is checked. The reference solutions are the per-instance best-known "
            "solutions as of 8 October 2026 (recorded in the released panels); later best-known "
            "solutions change the reference costs and the panel digests. Needs the 7z program."))
    x.add_argument("out_dir", help="output directory for X_S1/X_S2/X_S3a/X_S3b.json")
    x.add_argument("--archive", required=True, help="the X instance-set archive (X.7z)")
    x.add_argument("--solutions-dir", required=True,
                   help="directory holding the best-known <name>.sol of every instance")
    x.add_argument("--reports", action="store_true",
                   help="also write <panel>.report.json next to each panel")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "import":
        generator = None
        if args.generator_json:
            generator = json.loads(args.generator_json)
            if not isinstance(generator, dict):
                raise Refusal("--generator-json must be a JSON object")
        import_panel(
            _read_instance_list(Path(args.instance_list)), Path(args.solutions_dir), args.out,
            panel_id=args.panel_id, role=cast(PanelRole, args.role),
            n_customers=args.n_customers, kind=args.kind, note=args.note,
            generator=generator, report_path=args.report)
    elif args.command == "xml100":
        import_xml100(args)
    else:
        import_x(args)
