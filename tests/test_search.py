"""Search components: classical removal and insertion, SA acceptance (Section 3.6,
Table D.1) and the component-keyed random streams of the equal-time rollouts."""

from __future__ import annotations

import math

import pytest
import torch
from support import Instance, assert_feasible, nearest_neighbour, solution_cost

from nralns.instance import CVRPInstance
from nralns.rng import ComponentRNG, RNGComponent
from nralns.search.alns import make_sa_accept
from nralns.search.operators import (
    cheapest_insertion,
    random_removal,
    regret2_insertion,
    shaw_removal,
    worst_removal,
)

REMOVALS = {"random": random_removal, "worst": worst_removal, "shaw": shaw_removal}
INSERTIONS = {"cheapest": cheapest_insertion, "regret2": regret2_insertion}


def instance(n: int, capacity: int, seed: int) -> tuple[CVRPInstance, Instance]:
    """A uniform random instance, and the same instance as the independent checker sees it."""
    inst = CVRPInstance.random(n, torch.device("cpu"), capacity=float(capacity),
                               generator=torch.Generator().manual_seed(seed))
    ratios = inst.demand.tolist()
    plain = Instance(depot=tuple(inst.depot.tolist()),
                     coords=[tuple(c) for c in inst.coords.tolist()], ratios=ratios,
                     demand=[round(r * capacity) for r in ratios], capacity=capacity)
    return inst, plain


# Q = 30 (the default for n = 20) and a tight Q = 10, where repairs must open routes.
CASES = [(20, 30, 0), (20, 10, 1), (13, 10, 2)]


@pytest.mark.parametrize("op", REMOVALS)
@pytest.mark.parametrize("n,capacity,seed", CASES)
def test_removal_returns_distinct_customers_of_the_requested_count(
        op: str, n: int, capacity: int, seed: int) -> None:
    inst, plain = instance(n, capacity, seed)
    routes = nearest_neighbour(plain)
    for q in (1, 4, n, n + 5):
        removed = REMOVALS[op](inst, routes, q, generator=torch.Generator().manual_seed(q))
        assert len(removed) == min(q, n)
        assert len(set(removed)) == len(removed)
        assert set(removed) <= set(range(1, n + 1))


@pytest.mark.parametrize("op", REMOVALS)
def test_removal_is_reproducible_from_its_generator(op: str) -> None:
    inst, plain = instance(20, 30, 0)
    routes = nearest_neighbour(plain)
    draws = [REMOVALS[op](inst, routes, 6, generator=torch.Generator().manual_seed(s))
             for s in (7, 7, 8)]
    assert draws[0] == draws[1]
    if op != "worst":       # worst removal is nearly deterministic on a 6-of-20 draw
        assert draws[0] != draws[2]


@pytest.mark.parametrize("repair", INSERTIONS)
@pytest.mark.parametrize("destroy", REMOVALS)
@pytest.mark.parametrize("n,capacity,seed", CASES)
def test_insertion_repairs_to_a_feasible_complete_solution(
        repair: str, destroy: str, n: int, capacity: int, seed: int) -> None:
    inst, plain = instance(n, capacity, seed)
    routes = nearest_neighbour(plain)
    removed = REMOVALS[destroy](inst, routes, n // 2, generator=torch.Generator().manual_seed(3))
    partial = [kept for route in routes if (kept := [c for c in route if c not in removed])]

    repaired = INSERTIONS[repair](inst, partial, removed)

    assert_feasible(plain, repaired)
    assert inst.solution_cost(repaired) == pytest.approx(solution_cost(plain, repaired), rel=1e-5)
    # Insertion only adds customers: the partial routes keep their order and position,
    # new routes are appended after them.
    for before, after in zip(partial, repaired):
        assert [c for c in after if c not in removed] == before
    assert all(set(route) <= set(removed) for route in repaired[len(partial):])


def test_sa_accepts_every_improvement_and_tie() -> None:
    accept = make_sa_accept(0.02, 0.001)
    for frac in (0.0, 0.3, 1.0):
        assert accept(10.0, 9.0, frac, 0.999999)
        assert accept(10.0, 10.0, frac, 0.999999)


@pytest.mark.parametrize("frac,tau", [(0.0, 0.02), (1.0, 0.001), (0.5, math.sqrt(0.02 * 0.001))])
def test_sa_temperature_runs_from_tau0_to_tau_end(frac: float, tau: float) -> None:
    """A worsening by ``rel`` is accepted iff u < exp(-rel / tau(frac)), with tau(0) =
    tau0, tau(1) = tau_end and geometric cooling in between (Eqs. (12)-(13))."""
    accept = make_sa_accept(0.02, 0.001)
    old, new = 1.0, 1.003
    threshold = math.exp(-((new - old) / old) / tau)
    assert accept(old, new, frac, threshold * (1 - 1e-9))
    assert not accept(old, new, frac, threshold * (1 + 1e-9))


def test_component_streams_are_keyed_not_ordered() -> None:
    rng = ComponentRNG(panel="p", instance=3, continuation=0)

    def draw(iteration: int, component: RNGComponent) -> list[float]:
        return torch.rand(4, generator=rng.generator(iteration, component)).tolist()

    forward = [draw(5, "repair"), draw(2, "arm"), draw(5, "acceptance")]
    backward = [draw(5, "acceptance"), draw(2, "arm"), draw(5, "repair")][::-1]
    assert forward == backward                      # same key -> same draw, in any order
    assert len({tuple(d) for d in forward}) == 3    # different keys -> different draws

    bundle = rng.for_iteration(5)
    assert torch.rand(4, generator=bundle.repair).tolist() == forward[0]
    for other in (ComponentRNG(panel="q", instance=3, continuation=0),
                  ComponentRNG(panel="p", instance=4, continuation=0),
                  ComponentRNG(panel="p", instance=3, continuation=1)):
        assert other.seed_for(5, "repair") != rng.seed_for(5, "repair")
    assert rng.seed_for(5, "repair") == ComponentRNG("p", 3, 0).seed_for(5, "repair")
