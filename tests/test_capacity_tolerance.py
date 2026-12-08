"""The capacity tolerance (``--capacity-tolerance-q``, ``--capacity-tolerance-q-initial``).

Demands are stored as float32 ratios ``q_i / Q``. Classical repair accepts an insertion
when the float32 load sum stays within ``1 + 1e-9`` (which rounds to ``1.0f``); the learned
repair decode and the initial construction compare the double-precision sum of the float32
ratios with ``1 + 1e-9``. On some instances a route loaded exactly to ``Q`` sums to slightly
more than 1 (thirteen ``1/13`` ratios give ``1.0000001f``; five ``10/50`` ratios give
``1.0000000149`` in double precision) and is rejected. The tolerance adds ``0.5 / Q`` to the
bound: every route with integer load ``<= Q`` is accepted and every route with load
``>= Q + 1`` still rejected, in every one of these checks.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from pipeline import EVALUATE
from support import assert_refused, nralns, read_json

from nralns.graph import ArchConfig, collate
from nralns.instance import CVRPInstance
from nralns.model import ALNSPolicy, SharedRepr
from nralns.panels.format import canonical_json_digest
from nralns.search.alns import ALNSInstance
from nralns.search.operators import (
    _insertion_costs,
    capacity_tolerance_slack,
    cheapest_insertion,
    regret2_insertion,
)
from nralns.search.repair import (
    _COL_C_LOC,
    _COL_ROUTE_IDX,
    BatchedRepairDecoder,
    _repair_gap_ids_batch,
    _Rollout,
    make_rollout,
)
from nralns.search.state import Snapshot

FLAG = "--capacity-tolerance-q"
INITIAL_FLAG = "--capacity-tolerance-q-initial"
# a document with learned-repair cells records the classical rule without its last clause
CLASSICAL_RULE = ("classical-repair float32 load check fl32(fl32(load) + ratio) <= 1 + 0.5/Q_j "
                  "(helpers/classical._insertion_costs capacity_slack): every exactly-full "
                  "integer route reachable, every over-full one rejected")
RULE = (CLASSICAL_RULE + "; learned repair (repair.py) and the initial construction "
        "(snapshot.py) unchanged")
LEARNED_RULE = (
    "learned-repair decode load check load + ratio <= 1 + 1e-9 + 0.5/Q_j on the double "
    "sum of the float32 ratios (nralns.search.repair._repair_gap_ids_batch capacity_slack): "
    "every exactly-full integer route reachable, every over-full one rejected; applies to "
    "every learned-repair cell of this run")
INITIAL_RULE = (
    "initial nearest-neighbour construction load check load + ratio <= 1 + 1e-9 + 0.5/Q_j "
    "on the double sum of the float32 ratios (nralns.search.state.Snapshot.initial "
    "capacity_slack): a customer joins a route whenever the integer load stays <= Q_j; "
    "applies to every row of this run")
LEARNED_CELLS = ("classical_slot_related_lr", "classical_destroy")


# ---------------------------------------------------------------------------
# The rule, in float32 as the classical repair operators compute it
# ---------------------------------------------------------------------------
def _ratios(demands: list[int], capacity: int) -> torch.Tensor:
    """Float32 demand ratios as the panels store them (``float32(q) / Q``)."""
    return torch.tensor(demands, dtype=torch.int64).float() / float(capacity)


def _insertable(route: list[int], candidate: int, capacity: int, slack: float | None) -> bool:
    """Can a customer of demand ``candidate`` join a route of demands ``route``?

    The route's load is the running double sum of its float32 ratios, as the repair
    operators keep it; the check is :func:`_insertion_costs`' own, on a two-customer
    instance whose first customer stands for the route.
    """
    ratios = _ratios([*route, candidate], capacity)
    load = sum(float(r) for r in ratios[:-1].tolist())
    coords = torch.tensor([[0.2, 0.3], [0.4, 0.5]])
    depot = torch.tensor([0.0, 0.0])
    points = torch.cat([depot[None, :], coords])
    inst = CVRPInstance(depot=depot, coords=coords, demand=torch.stack([ratios[0], ratios[-1]]),
                        distance=torch.cdist(points, points))
    cost, slots = _insertion_costs(inst, [[1]], [load], [2], capacity_slack=slack)
    return any(math.isfinite(float(cost[p, 0])) for p, (rid, _) in enumerate(slots) if rid == 0)


def _filled(capacity: int, rng: random.Random) -> list[int]:
    """Integer demands summing to exactly ``capacity``."""
    out: list[int] = []
    while sum(out) < capacity:
        out.append(min(rng.randint(1, max(1, capacity // 3)), capacity - sum(out)))
    return out


def test_slack_accepts_exactly_full_and_rejects_over_full_routes() -> None:
    rng = random.Random(7)
    for capacity in range(3, 4001):
        slack = capacity_tolerance_slack(capacity)
        assert slack == 0.5 / capacity
        # unit demands: the Q-th customer joins Q - 1 others; a (Q+1)-th never does
        assert _insertable([1] * (capacity - 1), 1, capacity, slack), capacity
        assert not _insertable([1] * capacity, 1, capacity, slack), capacity
        # mixed demands: an exactly-full last insertion, and one unit more
        demands = _filled(capacity, rng)
        assert _insertable(demands[:-1], demands[-1], capacity, slack), (capacity, demands)
        assert not _insertable(demands, 1, capacity, slack), (capacity, demands)
        assert not _insertable(demands[:-1], demands[-1] + 1, capacity, slack), (capacity, demands)


def test_default_check_rejects_some_exactly_full_unit_routes() -> None:
    full = {q: _insertable([1] * (q - 1), 1, q, None) for q in (3, 7, 8, 13)}
    assert full == {3: True, 7: False, 8: True, 13: False}
    assert not any(_insertable([1] * q, 1, q, None) for q in (3, 7, 8, 13))


def test_slack_rejects_a_non_positive_capacity() -> None:
    for capacity in (0, -13):
        with pytest.raises(ValueError, match="capacity must be positive"):
            capacity_tolerance_slack(capacity)


def _q13_line() -> CVRPInstance:
    """Thirteen unit-demand customers (Q = 13) on an arc; customer 13 sits halfway
    between customers 6 and 7, so joining their route costs almost nothing."""
    angles = [0.1 * i for i in range(12)]
    pts = [[0.5 + 0.4 * math.cos(a), 0.5 + 0.4 * math.sin(a)] for a in angles]
    pts.append([(pts[5][0] + pts[6][0]) / 2, (pts[5][1] + pts[6][1]) / 2])
    coords = torch.tensor(pts, dtype=torch.float32)
    depot = torch.tensor([0.5, 0.5])
    points = torch.cat([depot[None, :], coords])
    return CVRPInstance(depot=depot, coords=coords, demand=_ratios([1] * 13, 13),
                        distance=torch.cdist(points, points,
                                             compute_mode="donot_use_mm_for_euclid_dist"))


@pytest.mark.parametrize("repair", [cheapest_insertion, regret2_insertion])
def test_tolerance_reaches_an_exactly_full_route(repair) -> None:
    inst = _q13_line()
    route = list(range(1, 13))
    assert repair(inst, [route], [13]) == [route, [13]]          # the 13th unit is rejected
    full = repair(inst, [route], [13], capacity_slack=capacity_tolerance_slack(13))
    assert full == [[1, 2, 3, 4, 5, 6, 13, 7, 8, 9, 10, 11, 12]]


# ---------------------------------------------------------------------------
# The learned repair decode: the rule in the decoder's own arithmetic
# ---------------------------------------------------------------------------
def _decoder_feasible(demands: list[int], capacity: int, slack: float | None) -> np.ndarray:
    """``out[k, j]``: may customer ``j`` join a route holding the first ``k`` customers?

    Customers ``1..m`` carry ``demands``; route ``k`` (``k = 1..m``) holds customers
    ``1..k`` and its load is their double ratio sum as the decode keeps it. The answer is
    read from :func:`_repair_gap_ids_batch` itself: with ``exact_topk`` = every gap, a
    customer's candidate gaps are exactly its capacity-feasible ones.
    """
    m = len(demands)
    ratios = _ratios(demands, capacity).tolist()
    gaps = [(sum(ratios[:k]), k - 1, 0, 0, 0) for k in range(1, m + 1)]
    selected, counts = _repair_gap_ids_batch(
        list(range(1, m + 1)), ratios, [set() for _ in range(m + 1)],
        [[] for _ in range(m + 1)], gaps, np.zeros((m + 1, m + 1)), len(gaps), slack)
    out = np.zeros((m + 1, m + 1), dtype=bool)
    for j, gap_ids in enumerate(selected, start=1):
        assert counts[j - 1] == len(gap_ids) + 1
        for gi in gap_ids:
            out[gi + 1, j] = True
    return out


@pytest.mark.parametrize("capacity", [13, 50, 70, 130, 206, 1000])
def test_decoder_slack_is_integer_feasibility(capacity: int) -> None:
    rng = random.Random(capacity)
    default_misses = 0
    for _ in range(40):
        demands: list[int] = []
        while sum(demands) <= capacity + 5:
            demands.append(rng.choice([1, rng.randint(1, max(1, capacity // 4))]))
        prefix = np.cumsum([0, *demands])
        want = prefix[:, None] + np.array([0, *demands])[None, :] <= capacity
        want[0, :] = want[:, 0] = False
        got = _decoder_feasible(demands, capacity, capacity_tolerance_slack(capacity))
        assert (got[1:, 1:] == want[1:, 1:]).all(), (capacity, demands)
        default = _decoder_feasible(demands, capacity, None)
        assert not (default[1:, 1:] & ~want[1:, 1:]).any()    # never admits an over-full route
        default_misses += int((want[1:, 1:] & ~default[1:, 1:]).sum())
    if capacity in (13, 50, 70):
        assert default_misses > 0, capacity


def _toy_policy() -> ALNSPolicy:
    torch.manual_seed(0)
    return ALNSPolicy(ArchConfig(d=16, n_heads=2, d_e=4, ff_width=32, L_s=1, L_d=1, k=4,
                                 lap_dim=4))


def _instance(demands: list[int], capacity: int, seed: int) -> CVRPInstance:
    gen = torch.Generator().manual_seed(seed)
    depot = torch.rand(2, generator=gen)
    coords = torch.rand(len(demands), 2, generator=gen)
    points = torch.cat([depot[None, :], coords])
    return CVRPInstance(depot=depot, coords=coords, demand=_ratios(demands, capacity),
                        distance=torch.cdist(points, points,
                                             compute_mode="donot_use_mm_for_euclid_dist"))


def _encoded(policy: ALNSPolicy, insts: list[CVRPInstance],
             routes: list[list[list[int]]]) -> tuple[ALNSInstance, SharedRepr]:
    """A search loop on ``insts`` with incumbents ``routes``, and its dynamic encode."""
    alns = ALNSInstance(insts, policy)
    for snap, r in zip(alns.snaps, routes):
        snap.routes = [list(x) for x in r]
        snap.invalidate_solution_cache()
    with torch.no_grad():
        search_x = alns._search_tokens()
        rep = policy.backbone.encode_dynamic(alns.static_repr, collate(policy.cfg, [
            s.instance_graph(search_x=search_x[b]) for b, s in enumerate(alns.snaps)]))
    return alns, rep


@pytest.mark.parametrize("route,extra,capacity,fits", [
    ([1] * 12, 1, 13, True),            # thirteen 1/13: 1.0000000373 in double precision
    ([10] * 4, 10, 50, True),           # five 10/50: 1.0000000149
    ([14, 7, 13, 15], 1, 50, True),     # 1.0000000037
    ([1] * 13, 1, 13, False),           # load Q + 1
    ([10, 10, 10, 11], 10, 50, False),  # load Q + 1
])
def test_decoder_reaches_an_exactly_full_route(route: list[int], extra: int, capacity: int,
                                               fits: bool) -> None:
    """The customer ``c`` torn out of the full route can go back into it only with the
    slack (and never when that makes the load ``Q + 1``)."""
    policy = _toy_policy()
    demands = [*route, extra]
    c = len(demands)
    inst = _instance(demands, capacity, seed=capacity + len(route))
    alns, rep = _encoded(policy, [inst], [[list(range(1, c + 1))]])
    for slack, want in ((None, False), (capacity_tolerance_slack(capacity), fits)):
        rollout = make_rollout(0, 0, alns.snaps[0], 0, [c], slack)
        step = BatchedRepairDecoder(policy, rep)._enumerate_step([rollout])
        into_route = [row for row in step.cand
                      if row[_COL_C_LOC] == c and row[_COL_ROUTE_IDX] >= 0]
        assert bool(into_route) == want, (slack, route, extra)


def _decode(policy: ALNSPolicy, rep: SharedRepr, alns: ALNSInstance,
            plan: list[tuple[int, list[int], float | None]], *, lockstep: bool,
            ) -> list[tuple[list[list[int]], float, float]]:
    """Greedy-decode every ``(b, removed, slack)`` of ``plan``: all in one lockstep group,
    or each alone. Returns ``(routes, cost, candidate evaluations)`` per entry."""
    groups = [list(range(len(plan)))] if lockstep else [[i] for i in range(len(plan))]
    out: dict[int, tuple[list[list[int]], float, float]] = {}
    for group in groups:
        rollouts: list[_Rollout] = [
            make_rollout(r, plan[i][0], alns.snaps[plan[i][0]], 0, plan[i][1], plan[i][2])
            for r, i in enumerate(group)]
        work: list = [None] * len(rollouts)
        with torch.no_grad():
            costs, *_ = BatchedRepairDecoder(policy, rep).rollout_group(
                rollouts, kind="greedy", collect_stats=False, work_out=work)
        for r, i in enumerate(group):
            out[i] = ([list(x.seq) for x in rollouts[r].partial], costs[r],
                      work[r]["candidate_evaluations"])
    return [out[i] for i in range(len(plan))]


def test_lockstep_and_single_decodes_agree_with_the_slack() -> None:
    """Rollouts with and without the slack, decoded together or one at a time, give the
    same solutions; the slack admits more candidates and never an over-full route."""
    policy = _toy_policy()
    capacity = 13
    insts = [_instance([1] * 26, capacity, seed) for seed in (1, 2, 3)]
    routes = [[list(range(1, 13)), list(range(13, 25)), [25, 26]]] * 3
    alns, rep = _encoded(policy, insts, routes)
    slack = capacity_tolerance_slack(capacity)
    removals = [[25, 26, 3], [26, 25, 14], [25, 26]]      # each leaves a 12-customer route
    plan = [(b, removed, s) for s in (None, slack) for b, removed in enumerate(removals)]
    together = _decode(policy, rep, alns, plan, lockstep=True)
    alone = _decode(policy, rep, alns, plan, lockstep=False)
    assert together == alone
    k = len(removals)
    for (_, _, evals_off), (solution, _, evals_on) in zip(together[:k], together[k:]):
        assert evals_on > evals_off
        assert max(len(r) for r in solution) <= capacity
    assert all(max(len(r) for r in solution) <= capacity - 1 for solution, _, _ in together[:k])


def test_search_loop_passes_the_slack_to_the_learned_decode(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """``ALNSInstance.capacity_slack`` reaches every rollout of the learned repair."""
    policy = _toy_policy()
    insts = [_instance([1] * 26, 13, seed) for seed in (1, 2)]
    alns, rep = _encoded(policy, insts, [[list(range(1, 13)), list(range(13, 25)), [25, 26]]] * 2)
    removed = [[25, 26], [25, 26]]
    arm = torch.zeros(2, dtype=torch.long)
    seen: dict[str, list[float | None]] = {}
    original = BatchedRepairDecoder.rollout_group

    def spy(self, rollouts, **kwargs):
        seen.setdefault("slack", []).extend(r.capacity_slack for r in rollouts)
        return original(self, rollouts, **kwargs)

    monkeypatch.setattr(BatchedRepairDecoder, "rollout_group", spy)
    alns._repair(rep, arm, arm, removed, generator=None)
    alns.capacity_slack = [0.5 / 13, 0.25]
    alns._repair(rep, arm, arm, removed, generator=None)
    assert seen["slack"] == [None, None, 0.5 / 13, 0.25]


# ---------------------------------------------------------------------------
# The initial construction
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("demands,capacity,routes_default", [
    ([1] * 13, 13, 2),      # twelve customers, then the thirteenth alone
    ([10] * 5, 50, 2),
    ([1] * 26, 13, 3),
])
def test_construction_fills_exactly_full_routes(demands: list[int], capacity: int,
                                                routes_default: int) -> None:
    cfg = ArchConfig()
    inst = _instance(demands, capacity, seed=7)
    default = Snapshot.initial(cfg, inst).routes
    tolerant = Snapshot.initial(cfg, inst, capacity_slack=capacity_tolerance_slack(capacity))
    loads = [[sum(demands[c - 1] for c in r) for r in sol] for sol in (default, tolerant.routes)]
    assert len(default) == routes_default and max(loads[0]) < capacity
    assert loads[1] == [capacity] * (sum(demands) // capacity)
    # The default is the slack-free construction, unchanged by the parameter.
    assert Snapshot.initial(cfg, inst, capacity_slack=None).routes == default
    assert tolerant.sigma0_mean_edge == inst.solution_cost(tolerant.routes) / len(demands)


def test_search_loop_builds_its_initial_solutions_with_the_slack() -> None:
    policy = _toy_policy()
    insts = [_instance([1] * 13, 13, 7), _instance([10] * 5, 50, 7)]
    plain = ALNSInstance(insts, policy)
    tolerant = ALNSInstance(insts, policy, initial_capacity_slack=[0.5 / 13, 0.5 / 50])
    assert [len(s.routes) for s in plain.snaps] == [2, 2]
    assert [len(s.routes) for s in tolerant.snaps] == [1, 1]
    assert tolerant.costs == [i.solution_cost(s.routes) for i, s in zip(insts, tolerant.snaps)]
    with pytest.raises(ValueError, match="one slack per instance"):
        ALNSInstance(insts, policy, initial_capacity_slack=[0.5 / 13])


# ---------------------------------------------------------------------------
# nralns evaluate
# ---------------------------------------------------------------------------
def evaluate(solver_dir: Path, panel: Path, out: Path, *extra: object) -> int:
    return nralns("evaluate", solver_dir, *EVALUATE, "--panel-path", panel, "--no-job-cache",
                  "--out", out, *extra)


def test_flag_off_documents_carry_no_capacity_key(evaluation: Path) -> None:
    doc = read_json(evaluation)
    assert "capacity_tolerance_q" not in doc and "capacity_tolerance_q_row_suffix" not in doc
    assert not any(row.endswith("+capq") for row in doc["per_instance"])


@pytest.fixture(scope="module")
def capq_classical(work: Path, solver_dir: Path, panel: Path) -> Path:
    """The classical-repair cells of ``EVALUATE`` with the tolerance."""
    out = work / "capacity_tolerance" / "eval_capq.json"
    assert evaluate(solver_dir, panel, out, FLAG) == 0
    return out


def test_flag_on_document_records_the_tolerance(evaluation: Path, capq_classical: Path,
                                                panel: Path) -> None:
    doc, off = read_json(capq_classical), read_json(evaluation)
    capacity = read_json(panel)["distribution"]["capacity"]
    assert doc["capacity_tolerance_q"] == {
        "rule": RULE, "slack": "0.5 / Q_j", "capacities": [capacity, capacity],
        "capacity_sources": {"cvrplib": 0, "default_capacity": 2}}
    assert doc["capacity_tolerance_q_row_suffix"] == "+capq"
    assert sorted(doc["per_instance"]) == sorted(row + "+capq" for row in off["per_instance"])
    # A uniform panel's exactly-full routes already pass the default check: the rows are
    # the flag-off rows.
    strip = {row: row.removesuffix("+capq") for row in doc["per_instance"]}
    assert {strip[r]: v for r, v in doc["per_instance"].items()} == off["per_instance"]
    assert {strip[r]: v for r, v in doc["selection_log"].items()} == off["selection_log"]


def _with_learned_repair(*extra: object) -> tuple[object, ...]:
    """``EVALUATE`` with the two learned-repair cells added to its classical ones."""
    i = EVALUATE.index("--budgets")
    return (*EVALUATE[:i], *LEARNED_CELLS, *EVALUATE[i:], *extra)


def _run_evaluate(solver_dir: Path, panel: Path, out: Path, *argv: object) -> int:
    return nralns("evaluate", solver_dir, *argv, "--panel-path", panel, "--no-job-cache",
                  "--out", out)


def test_learned_repair_cells_run_with_the_tolerance(
        evaluation: Path, capq_classical: Path, solver_dir: Path, panel: Path,
        tmp_path: Path) -> None:
    on, off = tmp_path / "on.json", tmp_path / "off.json"
    assert _run_evaluate(solver_dir, panel, on, *_with_learned_repair(FLAG)) == 0
    assert _run_evaluate(solver_dir, panel, off, *_with_learned_repair()) == 0
    doc, doc_off = read_json(on), read_json(off)
    classical = read_json(capq_classical)
    record = classical["capacity_tolerance_q"]
    assert "learned_repair_rule" not in record and record["rule"] == RULE
    assert doc["capacity_tolerance_q"] == {**record, "rule": CLASSICAL_RULE,
                                           "learned_repair_rule": LEARNED_RULE}
    assert doc["capacity_tolerance_q_row_suffix"] == "+capq"
    learned_rows = {f"ckpt_epoch0+{cell}+capq" for cell in LEARNED_CELLS}
    assert set(doc["per_instance"]) == set(classical["per_instance"]) | learned_rows
    assert set(doc_off["per_instance"]) == {r.removesuffix("+capq") for r in doc["per_instance"]}
    # The classical-repair rows are those of the run without learned-repair cells, with
    # the tolerance and without it.
    for key in ("per_instance", "selection_log"):
        assert {r: v for r, v in doc[key].items() if r not in learned_rows} == classical[key]
        plain = read_json(evaluation)[key]
        assert {r: v for r, v in doc_off[key].items() if r in plain} == plain
    assert "capacity_tolerance_q" not in doc_off
    assert not any("capacity_tolerance_q_initial" in d for d in (doc, doc_off))


def test_initial_construction_flag(evaluation: Path, solver_dir: Path, panel: Path,
                                   tmp_path: Path) -> None:
    out = tmp_path / "initial.json"
    assert nralns("evaluate", solver_dir, *EVALUATE, "--panel-path", panel,
                  "--job-cache", tmp_path / "jobs", "--out", out, INITIAL_FLAG) == 0
    doc, off = read_json(out), read_json(evaluation)
    capacity = read_json(panel)["distribution"]["capacity"]
    assert doc["capacity_tolerance_q_initial"] == {
        "rule": INITIAL_RULE, "slack": "0.5 / Q_j", "capacities": [capacity, capacity],
        "capacity_sources": {"cvrplib": 0, "default_capacity": 2}}
    assert "capacity_tolerance_q" not in doc and "capacity_tolerance_q_initial" not in off
    assert sorted(doc["per_instance"]) == sorted(off["per_instance"])   # no row suffix
    # The record is part of the job-cache identity: a run without the flag on the same
    # cache root gets its own namespace.
    assert nralns("evaluate", solver_dir, *EVALUATE, "--panel-path", panel,
                  "--job-cache", tmp_path / "jobs", "--out", tmp_path / "plain.json") == 0
    manifests = [read_json(m)["invocation"] for m in (tmp_path / "jobs").glob("*/manifest.json")]
    assert len(manifests) == 2
    assert sorted("capacity_tolerance_q_initial" in m for m in manifests) == [False, True]
    assert read_json(tmp_path / "plain.json")["per_instance"] == off["per_instance"]


def _repanel(panel: Path, path: Path, edit) -> Path:
    """A copy of ``panel`` changed by ``edit`` and re-digested."""
    doc = read_json(panel)
    edit(doc)
    body = {k: v for k, v in doc.items() if k != "content_sha256"}
    doc["content_sha256"] = canonical_json_digest(body)
    path.write_text(json.dumps(doc))
    return path


def test_evaluate_refuses_an_unknown_capacity(solver_dir: Path, panel: Path, tmp_path: Path,
                                              capsys: pytest.CaptureFixture[str]) -> None:
    def other_capacity(doc: dict) -> None:
        doc["distribution"]["capacity"] = doc["distribution"]["capacity"] + 1

    def fractional_demand(doc: dict) -> None:
        doc["instances"][0]["demand"][0] = 0.123456

    for name, edit, message in (
            ("capacity", other_capacity, "the per-instance Q_j is unknown"),
            ("demand", fractional_demand, "is not an integer demand")):
        bad = _repanel(panel, tmp_path / f"{name}.json", edit)
        out = tmp_path / f"eval_{name}.json"
        capsys.readouterr()
        assert evaluate(solver_dir, bad, out, FLAG) == 2
        assert_refused(capsys, "nralns evaluate", message)
        assert not out.exists()


# ---------------------------------------------------------------------------
# nralns equal-time
# ---------------------------------------------------------------------------
LEARNED = ("--arm", "learned", "--cell", "LDxCR", "--epoch", 0, "--budget", 6,
           "--reading-seeds", 0, "--device", "cpu", "--rollout-devices", "cpu")
CLASSICAL = ("--arm", "classical", "--classical-anneal", "iteration-budget",
             "--classical-max-iterations", 6, "--classical-repair-pool", "regret2",
             "--reading-seeds", 0, "--rollout-devices", "cpu")


def _learned(solver_dir: Path, panel: Path, out: Path, *extra: object) -> int:
    return nralns("equal-time", *LEARNED, "--label", "solver", "--run-dir", solver_dir,
                  "--panel-path", panel, "--out", out, *extra)


@pytest.fixture(scope="module")
def learned_passes(work: Path, solver_dir: Path, panel: Path) -> dict[bool, Path]:
    """One learned LDxCR pass per flag setting (their grant tables sit beside them)."""
    base = work / "capacity_tolerance"
    out = {False: base / "off.json", True: base / "on.json"}
    assert _learned(solver_dir, panel, out[False]) == 0
    assert _learned(solver_dir, panel, out[True], FLAG) == 0
    return out


def _grants(doc: Path) -> Path:
    return doc.with_name(doc.stem + "_grants.json")


def test_equal_time_documents(learned_passes: dict[bool, Path], panel: Path) -> None:
    off, on = read_json(learned_passes[False]), read_json(learned_passes[True])
    assert "capacity_tolerance_q" not in off["invocation"]
    assert not any("capacity_tolerance_q" in row for row in off["rows"])
    grants_off = read_json(_grants(learned_passes[False]))
    assert "capacity_tolerance_q" not in grants_off
    assert not any("capacity_tolerance_q" in row for row in grants_off["rows"])

    capacity = read_json(panel)["distribution"]["capacity"]
    record = {"rule": RULE, "slack": "0.5 / Q_j", "capacities": [capacity, capacity],
              "capacity_sources": {"cvrplib": 0, "default_capacity": 2}}
    assert on["invocation"]["capacity_tolerance_q"] == record
    for row in on["rows"]:
        assert row["capacity_tolerance_q"] == {"capacity": capacity, "slack": 0.5 / capacity}
    grants_on = read_json(_grants(learned_passes[True]))
    assert grants_on["capacity_tolerance_q"] == record
    assert all(row["capacity_tolerance_q"] is True for row in grants_on["rows"])
    # The tolerance enters the row identity.
    assert {r["row_id"] for r in on["rows"]}.isdisjoint(r["row_id"] for r in off["rows"])


def test_classical_pass_follows_its_grant_table(
        learned_passes: dict[bool, Path], panel: Path, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    def classical(table: bool, flag: bool, out: Path) -> int:
        return nralns("equal-time", *CLASSICAL, "--label", out.stem, "--panel-path", panel,
                      "--grant-table", _grants(learned_passes[table]), "--out", out,
                      *([FLAG] if flag else []))

    for table, flag, message in ((True, False, "measured with --capacity-tolerance-q but"),
                                 (False, True, "measured without --capacity-tolerance-q but")):
        out = tmp_path / f"refused_{table}_{flag}.json"
        capsys.readouterr()
        assert classical(table, flag, out) == 2
        assert_refused(capsys, "nralns equal-time", message)
        assert not out.exists()

    assert classical(True, True, tmp_path / "on.json") == 0
    doc = read_json(tmp_path / "on.json")
    assert doc["invocation"]["grant_source"]["capacity_tolerance_q"] is True
    assert doc["invocation"]["capacity_tolerance_q"]["capacities"] == [
        read_json(panel)["distribution"]["capacity"]] * 2
    assert all("capacity_tolerance_q" in row for row in doc["rows"])


def test_equal_time_learned_repair_cells(learned_passes: dict[bool, Path], solver_dir: Path,
                                         panel: Path, tmp_path: Path) -> None:
    ldxcr = read_json(learned_passes[True])["invocation"]["capacity_tolerance_q"]
    assert "learned_repair_rule" not in ldxcr
    capacity = read_json(panel)["distribution"]["capacity"]
    for cell in ("LDxLR", "CDxLR"):
        out = tmp_path / f"{cell}.json"
        assert nralns("equal-time", "--arm", "learned", "--label", cell, "--cell", cell,
                      "--run-dir", solver_dir, "--epoch", 0, "--budget", 6,
                      "--reading-seeds", 0, "--panel-path", panel, "--rollout-devices", "cpu",
                      "--device", "cpu", "--out", out, FLAG) == 0
        doc = read_json(out)
        assert doc["invocation"]["capacity_tolerance_q"] == {
            **ldxcr, "rule": CLASSICAL_RULE, "learned_repair_rule": LEARNED_RULE}
        assert all(row["capacity_tolerance_q"] == {"capacity": capacity,
                                                   "slack": 0.5 / capacity}
                   for row in doc["rows"])
        assert read_json(_grants(out))["capacity_tolerance_q"] == doc["invocation"][
            "capacity_tolerance_q"]
        # a classical pass with the tolerance consumes the grant table of a learned-repair pass
        consumer = tmp_path / f"classical_{cell}.json"
        assert nralns("equal-time", *CLASSICAL, "--label", consumer.stem, "--panel-path", panel,
                      "--grant-table", _grants(out), "--out", consumer, FLAG) == 0
        assert read_json(consumer)["invocation"]["capacity_tolerance_q"]["rule"] == RULE
