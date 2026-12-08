"""Classical operators: worst, random and Shaw removal; cheapest and regret-2 insertion.

The destroy operators are the classical counterparts of the three destroy roles (worst ~
intensifier, random ~ diversifier, Shaw ~ related). They fill the Shaw slot of the final solver,
form the classical portfolio, act as training partners of the learned heads, and
stand in for the learned heads during backbone pretraining. Given a solution, each returns an
*order* of customers to remove, which a repair operator then reinserts.

Conventions (shared with :mod:`nralns.instance` and :mod:`nralns.graph`):

* A customer id is its index into ``inst.distance`` -- ``1..n`` -- with the depot
  at index ``0``. This is exactly the LOCAL id used by ``InstanceGraph.routes``.
* A solution is ``routes: list[list[int]]``: one ordered list of customer ids per
  route (depot endpoints implied, never stored).
* ``inst.demand`` is ``(n,)`` indexed ``0..n-1``, so customer ``c``'s demand is
  ``inst.demand[c - 1]``.
* Each operator returns the removed customers as a ``list[int]`` *in removal
  order* (the unit the Plackett-Luce machinery and sequential repair consume).

Randomness is funneled through an optional ``torch.Generator`` so a search loop can
make runs reproducible; passing ``None`` uses the global RNG. The selection follows
Ropke & Pisinger (2006): rank candidates best-first, then pick rank
``floor(rand**p * len)`` -- ``p = 1`` is uniform, larger ``p`` is greedier.

The repair operators are the two cost-based insertions of the classical portfolio (Ropke &
Pisinger 2006), the repair half of the final solver (Section 3.6). Route feasibility uses
demand *ratios*: a route is feasible iff its ratios sum to <= 1. Everything is plain torch on
the instance's device, intended for CPU copies of the panel instances (per-step tensors are
tiny; GPU launch overhead dominates there).

References:
    Shaw (1998), "Using constraint programming and local search methods to solve
        vehicle routing problems."
    Ropke & Pisinger (2006), "An adaptive large neighborhood search heuristic for
        the pickup and delivery problem with time windows."
    Pisinger & Ropke (2007), "A general heuristic for vehicle routing problems."
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor

from ..instance import CVRPInstance
from ..rng import biased_rank, gen_device, randint

__all__ = ["random_removal", "worst_removal", "shaw_removal", "ROLE_OPS",
           "cheapest_insertion", "regret2_insertion", "capacity_tolerance_slack",
           "load_limit", "CLASSICAL_DESTROY_OPS", "CLASSICAL_REPAIR_OPS"]

# Rank-bias determinism p (Ropke & Pisinger; Table D.1). Shaw grows a related set
# so it is kept fairly greedy; worst removal a touch less so to avoid always
# evicting the single costliest customer.
SHAW_P = 6.0
WORST_P = 3.0

# Shaw relatedness weights (Table D.1), applied to terms each normalized to [0, 1]:
# geometric distance, demand similarity, and a different-route indicator.
SHAW_ALPHA = 0.7   # distance
SHAW_BETA = 0.2    # demand difference
SHAW_GAMMA = 0.1   # different-route penalty


def _customers(routes: list[list[int]]) -> list[int]:
    """Flatten the solution into its customer ids (depot excluded)."""
    return [c for route in routes for c in route]


def demand_gap(inst: CVRPInstance) -> float:
    """``max demand - min demand``, cached on the instance (clamped away from 0)."""
    gap = inst._cache.get("demand_gap")
    if gap is None:
        gap = max(float(inst.demand.max() - inst.demand.min()), 1e-9)
        inst._cache["demand_gap"] = gap
    return gap


def shaw_relatedness(inst: CVRPInstance, r: int, cand: Tensor, diff_route: Tensor) -> Tensor:
    """Shaw relatedness R(r, c) over candidate id tensor ``cand`` (smaller = more related).

    Distance and demand terms normalized by the instance's cached diameter and demand
    gap, plus the ``diff_route`` different-route indicator (float 0/1 per candidate).
    """
    dist, dem = inst.distance, inst.demand
    max_dist = max(inst.max_distance(), 1e-9)          # cached; no per-call max+sync
    return (SHAW_ALPHA * dist[r, cand] / max_dist
            + SHAW_BETA * (dem[r - 1] - dem[cand - 1]).abs() / demand_gap(inst)
            + SHAW_GAMMA * diff_route)


# ---------------------------------------------------------------------------
# Random removal
# ---------------------------------------------------------------------------
def random_removal(inst: CVRPInstance, routes: list[list[int]], q: int, *,
                   generator: torch.Generator | None = None) -> list[int]:
    """Remove ``q`` customers chosen uniformly at random.

    The diversifier's classical counterpart: it ignores geometry, demand and routing
    cost. ``inst`` is unused but kept for the uniform operator signature. The
    returned order is the random permutation itself.
    """
    custs = _customers(routes)
    q = min(q, len(custs))
    if q <= 0:
        return []
    perm = torch.randperm(len(custs), generator=generator, device=gen_device(generator))
    return [custs[i] for i in perm[:q].tolist()]


# ---------------------------------------------------------------------------
# Shaw / related removal
# ---------------------------------------------------------------------------
def shaw_removal(inst: CVRPInstance, routes: list[list[int]], q: int, *,
                 generator: torch.Generator | None = None) -> list[int]:
    """Remove ``q`` mutually *related* customers (Shaw 1998; Ropke & Pisinger 2006).

    Seeds with one random customer, then repeatedly draws an already-removed
    customer ``r`` and removes a not-yet-removed customer ranked by relatedness to
    ``r``::

        R(r, c) = alpha * d(r, c)        / max_dist
                + beta  * |q_r - q_c|    / max_demand_gap
                + gamma * [route(r) != route(c)]

    Smaller ``R`` is more related. Ranking is best-first and selection uses the
    ``SHAW_P``-biased rank, so the removed set is geometrically and structurally
    coherent (a good neighborhood to re-optimize) without being deterministic.
    """
    custs = _customers(routes)
    q = min(q, len(custs))
    if q <= 0:
        return []

    n = inst.n_nodes
    device = inst.distance.device

    route_of = torch.full((n + 1,), -1, dtype=torch.long, device=device)
    for rid, route in enumerate(routes):
        for c in route:
            route_of[c] = rid

    seed = custs[randint(len(custs), generator)]
    removed = [seed]
    in_removed = {seed}

    while len(removed) < q:
        r = removed[randint(len(removed), generator)]
        pool = [c for c in custs if c not in in_removed]
        pool_t = torch.tensor(pool, device=device)

        rel = shaw_relatedness(inst, r, pool_t, (route_of[r] != route_of[pool_t]).float())
        ranked = torch.argsort(rel)                       # most related first
        chosen = pool[int(ranked[biased_rank(len(pool), SHAW_P, generator)])]

        removed.append(chosen)
        in_removed.add(chosen)

    return removed


# ---------------------------------------------------------------------------
# Worst removal
# ---------------------------------------------------------------------------
def worst_removal(inst: CVRPInstance, routes: list[list[int]], q: int, *,
                  generator: torch.Generator | None = None) -> list[int]:
    """Remove the ``q`` customers with the largest removal gain (Ropke & Pisinger).

    A customer's gain is the routing cost it saves by being cut out::

        gain(c) = d(prev, c) + d(c, next) - d(prev, next)

    (``prev`` / ``next`` are the depot at a route's ends). The customer is spliced
    out after each removal so its neighbors' gains are recomputed against the
    updated adjacency. Selection is ``WORST_P``-biased over the gain-sorted list, which
    keeps the operator from greedily evicting only the single costliest customer.
    """
    work = [list(route) for route in routes]
    q = min(q, sum(len(route) for route in work))
    if q <= 0:
        return []

    dist = inst.distance
    device = dist.device
    removed: list[int] = []

    while len(removed) < q:
        gains: list[Tensor] = []
        meta: list[tuple[int, int]] = []   # (route idx, position) aligned to gains rows
        custs: list[int] = []
        for rid, route in enumerate(work):
            if not route:
                continue
            cur = torch.tensor(route, device=device)
            prev = torch.tensor([0, *route[:-1]], device=device)
            nxt = torch.tensor([*route[1:], 0], device=device)
            gains.append(dist[prev, cur] + dist[cur, nxt] - dist[prev, nxt])
            meta.extend((rid, pos) for pos in range(len(route)))
            custs.extend(route)

        ranked = torch.argsort(torch.cat(gains), descending=True)   # costliest first
        sel = int(ranked[biased_rank(len(custs), WORST_P, generator)])
        rid, pos = meta[sel]
        work[rid].pop(pos)
        removed.append(custs[sel])

    return removed


# The classical operator of each destroy role, in destroy-head order (0 intensifier,
# 1 diversifier, 2 related): a classical slot or the pretraining stand-in destroy for head h
# runs ``ROLE_OPS[h]``.
ROLE_OPS = (worst_removal, random_removal, shaw_removal)

_EPS = 1e-9


def load_limit(capacity_slack: float | None = None) -> float:
    """The bound a route's demand-ratio sum is checked against: ``1 + 1e-9``, plus the
    capacity tolerance's ``capacity_slack`` (:func:`capacity_tolerance_slack`) when given.

    Classical insertion compares float32 loads with it (:func:`_insertion_costs`); the
    learned repair decode (:mod:`nralns.search.repair`) and the initial construction
    (:meth:`~nralns.search.state.Snapshot.initial`) compare double-precision sums of the
    float32 ratios with it.
    """
    return 1.0 + _EPS if capacity_slack is None else 1.0 + _EPS + capacity_slack


def _insertion_costs(inst: CVRPInstance, routes: list[list[int]], loads: list[float],
                     cand: list[int], *,
                     work_counter: dict[str, int] | None = None,
                     capacity_slack: float | None = None,
                     ) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Feasible insertion costs of every candidate at every slot, plus slot metadata.

    Returns ``(cost, slots)``: ``cost[p, c]`` is the detour cost of inserting candidate
    ``cand[c]`` at slot ``p`` (``inf`` where the route's load would exceed capacity),
    and ``slots[p] = (route_id, position)`` locates the slot -- ``route_id ==
    len(routes)`` is the always-feasible *open-a-new-route* slot (demand ratios are
    < 1 by construction), so the enumeration can never deadlock.

    The load check is the float32 comparison ``fl32(fl32(load) + ratio) <= 1.0f``
    (the Python ``1.0 + 1e-9`` bound rounds to ``1.0f`` against the float32 tensor),
    which rejects some exactly-full integer routes (e.g. three ``1/3`` ratios sum to
    ``1.0000001f``). ``capacity_slack`` (``None``: the check above, unchanged) adds a
    per-instance slack to the bound: with ``0.5 / Q`` for integer demands under capacity
    ``Q`` every exactly-full route (integer load ``Q``) is accepted and every over-full one
    (load ``>= Q + 1``, ratio sum ``>= 1 + 1/Q``) still rejected
    (:func:`capacity_tolerance_slack`). ``work_counter``, when given, accumulates the
    evaluated (slot, customer) pairs under ``candidate_evaluations``.
    """
    prev: list[int] = []
    nxt: list[int] = []
    slots: list[tuple[int, int]] = []
    slot_load: list[float] = []
    for rid, route in enumerate(routes):
        nodes = [0, *route, 0]
        for pos in range(len(route) + 1):
            prev.append(nodes[pos])
            nxt.append(nodes[pos + 1])
            slots.append((rid, pos))
            slot_load.append(loads[rid])
    prev.append(0)                                   # open a new route: depot -> c -> depot
    nxt.append(0)
    slots.append((len(routes), 0))
    slot_load.append(0.0)

    device = inst.device
    d = inst.distance
    prev_t = torch.tensor(prev, dtype=torch.long, device=device)
    nxt_t = torch.tensor(nxt, dtype=torch.long, device=device)
    cand_t = torch.tensor(cand, dtype=torch.long, device=device)
    cost = (d[prev_t][:, cand_t] + d[cand_t][:, nxt_t].T
            - d[prev_t, nxt_t][:, None])                                 # (P, C)
    load_t = torch.tensor(slot_load, device=device)
    feasible = (load_t[:, None] + inst.demand[cand_t - 1][None, :]
                <= load_limit(capacity_slack))
    if work_counter is not None:
        work_counter["candidate_evaluations"] = (
            work_counter.get("candidate_evaluations", 0) + int(cost.numel()))
    return cost.masked_fill(~feasible, math.inf), slots


def _apply_insertion(routes: list[list[int]], loads: list[float],
                     slot: tuple[int, int], cust: int, demand: float) -> None:
    rid, pos = slot
    if rid == len(routes):
        routes.append([cust])
        loads.append(demand)
    else:
        routes[rid].insert(pos, cust)
        loads[rid] += demand


def _route_loads(inst: CVRPInstance, routes: list[list[int]]) -> list[float]:
    return [sum(float(inst.demand_of(c)) for c in route) for route in routes]


def cheapest_insertion(inst: CVRPInstance, routes: list[list[int]], pending: list[int],
                       *, work_counter: dict[str, int] | None = None,
                       capacity_slack: float | None = None,
                       ) -> list[list[int]]:
    """Greedy cheapest insertion: repeatedly place the globally cheapest (customer, slot).

    Each step re-enumerates every feasible slot (including opening a new route) and
    commits the single cheapest insertion over all remaining customers, so later
    placements see the updated adjacency; ties go to the first (slot, customer) in
    enumeration order. Returns the repaired routes (``routes`` is not mutated).
    ``work_counter``, when given, accumulates the evaluated (slot, customer) pairs
    and the committed insertions (``repair_insertions``). ``capacity_slack`` is the
    load-check slack of :func:`_insertion_costs` (``None``: the default check).
    """
    work = [list(r) for r in routes]
    loads = _route_loads(inst, work)
    remaining = list(pending)
    while remaining:
        cost, slots = _insertion_costs(
            inst, work, loads, remaining, work_counter=work_counter,
            capacity_slack=capacity_slack)
        flat = int(cost.argmin())
        p, c = flat // len(remaining), flat % len(remaining)
        cust = remaining.pop(c)
        _apply_insertion(work, loads, slots[p], cust, float(inst.demand_of(cust)))
        if work_counter is not None:
            work_counter["repair_insertions"] = (
                work_counter.get("repair_insertions", 0) + 1)
    return work


def regret2_insertion(inst: CVRPInstance, routes: list[list[int]], pending: list[int],
                      *, work_counter: dict[str, int] | None = None,
                      capacity_slack: float | None = None,
                      ) -> list[list[int]]:
    """Regret-2 insertion (Ropke & Pisinger 2006).

    Each step inserts the customer with the largest *regret* -- the gap between its
    second-best and best feasible insertion cost -- at its best slot: customers whose
    good options are about to disappear are placed first. A customer whose only
    feasible slot is the new-route slot has infinite regret and is placed
    immediately. Returns the repaired routes (``routes`` is not mutated).
    ``work_counter`` and ``capacity_slack`` are as in :func:`cheapest_insertion`.
    """
    work = [list(r) for r in routes]
    loads = _route_loads(inst, work)
    remaining = list(pending)
    while remaining:
        cost, slots = _insertion_costs(
            inst, work, loads, remaining, work_counter=work_counter,
            capacity_slack=capacity_slack)
        if cost.size(0) >= 2:
            best2, best2_idx = cost.topk(2, dim=0, largest=False)        # (2, C)
            regret = best2[1] - best2[0]
            # inf - inf at single-feasible-slot candidates -> nan; treat as max regret.
            regret = torch.nan_to_num(regret, nan=math.inf)
            c = int(regret.argmax())
            p = int(best2_idx[0, c])
        else:                                       # only the new-route slot exists
            c = int(cost[0].argmin())
            p = 0
        cust = remaining.pop(c)
        _apply_insertion(work, loads, slots[p], cust, float(inst.demand_of(cust)))
        if work_counter is not None:
            work_counter["repair_insertions"] = (
                work_counter.get("repair_insertions", 0) + 1)
    return work


# The classical portfolio's operator pools: the destroy set mirrors the three roles
# (worst ~ intensifier, random ~ diversifier, Shaw ~ related). Name order, not head
# order (that is ``ROLE_OPS``): the equal-time classical arm draws its
# destroy operator by index into this order and records the names.
CLASSICAL_DESTROY_OPS: dict[str, Callable] = {
    "random": random_removal,
    "worst": worst_removal,
    "shaw": shaw_removal,
}
CLASSICAL_REPAIR_OPS: dict[str, Callable] = {
    "cheapest": cheapest_insertion,
    "regret2": regret2_insertion,
}


def capacity_tolerance_slack(capacity: float) -> float:
    """The capacity-tolerance load-check slack ``0.5 / Q`` (:func:`load_limit`).

    For integer demands under integer capacity ``Q`` a route's ratio sum is ``L / Q`` up
    to the float32 rounding of the ratios (far below ``0.5 / Q`` for every ``Q`` of the
    paper's panels, 3..4000), so the bound ``1 + 0.5/Q`` accepts exactly the
    integer-feasible routes ``L <= Q`` and rejects every ``L >= Q + 1``, in the float32
    load check of classical insertion and in the double-precision one of the learned
    repair decode and the initial construction alike.
    """
    if not capacity > 0:
        raise ValueError(f"capacity must be positive, got {capacity!r}")
    return 0.5 / float(capacity)
