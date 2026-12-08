"""Helpers shared by the test modules: the command line, and an independent CVRP checker.

The checker reads instances from the panel JSON (not through the package's loader) and
verifies solutions with its own arithmetic, so a defect in the package's cost or
feasibility code cannot hide behind itself.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from nralns.cli import main as nralns_main


def nralns(*argv: object) -> int:
    """Run ``nralns <argv...>`` in this process; returns the exit status."""
    try:
        return int(nralns_main([str(a) for a in argv]) or 0)
    except SystemExit as exc:                     # argparse: --help, usage errors
        code = exc.code
        return code if isinstance(code, int) else (0 if code is None else 1)


def assert_refused(capsys: Any, command: str, message: str) -> None:
    """The last command was refused: one ``<command>: error: ...`` message naming
    ``message`` on stderr, no traceback."""
    err = capsys.readouterr().err
    assert f"{command}: error: " in err and message in err, err
    assert "Traceback" not in err, err


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def untrained_solver(run_dir: Path) -> Path:
    """A solver run directory with the paper's solver configuration and freshly initialised
    weights (seed 0) of a tiny architecture: enough for the classical cells, which never
    read the network's output."""
    from nralns.model import ALNSPolicy
    from nralns.training.config import ArchRunConfig, solver_run_config

    arch = ArchRunConfig(d=16, n_heads=2, d_e=4, ff_width=32, L_s=1, L_d=1, k=4, lap_dim=4)
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps(solver_run_config(arch).model_dump(mode="json"), indent=2) + "\n")
    with torch.random.fork_rng():
        torch.manual_seed(0)
        policy = ALNSPolicy(arch.to_arch_config())
    torch.save({"policy": policy.state_dict(), "epoch": 0}, run_dir / "checkpoints" / "ckpt_epoch0.pt")
    return run_dir


def tensors_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor],
                  prefix: str = "") -> bool:
    """Whether the ``prefix``-ed tensors of two state dicts are bit-identical."""
    keys = [k for k in a if k.startswith(prefix)]
    assert keys, f"no tensors under {prefix!r}"
    return keys == [k for k in b if k.startswith(prefix)] and all(
        torch.equal(a[k], b[k]) for k in keys)


# ---------------------------------------------------------------------------
# Independent CVRP checker
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Instance:
    """One panel instance as stored: depot, customers 1..n, integer demands, capacity."""

    depot: tuple[float, float]
    coords: list[tuple[float, float]]
    ratios: list[float]
    demand: list[int]
    capacity: int

    @property
    def n(self) -> int:
        return len(self.coords)

    def point(self, node: int) -> tuple[float, float]:
        return self.depot if node == 0 else self.coords[node - 1]

    def dist(self, a: int, b: int) -> float:
        (xa, ya), (xb, yb) = self.point(a), self.point(b)
        return math.hypot(xa - xb, ya - yb)


def panel_instances(path: Path) -> list[Instance]:
    """The instances of a uniform panel file (demand ratios are integer demands / Q)."""
    doc = read_json(path)
    capacity = doc["distribution"]["capacity"]
    assert float(capacity).is_integer(), capacity
    out = []
    for item in doc["instances"]:
        demand = [round(r * capacity) for r in item["demand"]]
        assert all(abs(r * capacity - q) < 1e-4 for r, q in zip(item["demand"], demand))
        out.append(Instance(depot=tuple(item["depot"]), coords=[tuple(c) for c in item["coords"]],
                            ratios=list(item["demand"]), demand=demand, capacity=int(capacity)))
    return out


def solution_cost(inst: Instance, routes: list[list[int]]) -> float:
    """Total length of the routes, each starting and ending at the depot."""
    total = 0.0
    for route in routes:
        path = [0, *route, 0]
        total += sum(inst.dist(a, b) for a, b in zip(path, path[1:]))
    return total


def assert_feasible(inst: Instance, routes: list[list[int]]) -> None:
    """Every customer 1..n served exactly once; no route over capacity."""
    served = [c for route in routes for c in route]
    assert sorted(served) == list(range(1, inst.n + 1)), \
        f"customers not served exactly once: {sorted(served)}"
    for route in routes:
        load = sum(inst.demand[c - 1] for c in route)
        assert load <= inst.capacity, f"route {route} carries {load} > Q = {inst.capacity}"


def nearest_neighbour(inst: Instance) -> list[list[int]]:
    """The initial solution sigma_0: each route starts at the depot and repeatedly
    visits the nearest unvisited customer that still fits; a new route opens when
    none fits. "Fits" is the solver's rule on the stored demand ratios (route load +
    ratio <= 1 + 1e-9), which can close a route one unit before it is exactly full."""
    unvisited = set(range(1, inst.n + 1))
    routes: list[list[int]] = []
    while unvisited:
        route: list[int] = []
        load, cur = 0.0, 0
        while True:
            fits = [c for c in unvisited if load + inst.ratios[c - 1] <= 1.0 + 1e-9]
            if not fits:
                break
            cur = min(fits, key=lambda c, cur=cur: inst.dist(cur, c))
            route.append(cur)
            load += inst.ratios[cur - 1]
            unvisited.discard(cur)
        routes.append(route)
    return routes
