"""A single CVRP instance.

A :class:`CVRPInstance` has no batch axis: its tensors are ``(2,)`` / ``(n, 2)`` /
``(n,)`` / ``(n+1, n+1)``. A batch is a list of instances, which :mod:`.graph`
turns into per-instance graphs and collates into one flattened graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

# (n_customers -> vehicle capacity Q) anchors of the standard uniform-random CVRP
# benchmarks (Nazari et al. 2018; Kool et al. 2019). :func:`default_capacity`
# interpolates between them and extrapolates the end segments, which gives the
# capacities of Eq. (17) for n = 200 and n = 500.
CAPACITY_ANCHORS = {10: 20.0, 20: 30.0, 50: 40.0, 100: 50.0}


def default_capacity(n_nodes: int) -> float:
    """Vehicle capacity Q for an ``n_nodes``-customer instance (Eq. (17)).

    Piecewise-linear through :data:`CAPACITY_ANCHORS`, with the first and last
    segments extended beyond the anchor range, rounded to a whole unit.
    """
    anchors = sorted(CAPACITY_ANCHORS.items())
    ns = [n for n, _ in anchors]
    caps = [c for _, c in anchors]
    if n_nodes <= ns[0]:            # extrapolate along the first segment
        lo, hi = 0, 1
    elif n_nodes >= ns[-1]:         # extrapolate along the last segment
        lo, hi = len(ns) - 2, len(ns) - 1
    else:                           # bracket n_nodes between two anchors
        hi = next(i for i, n in enumerate(ns) if n >= n_nodes)
        lo = hi - 1
    t = (n_nodes - ns[lo]) / (ns[hi] - ns[lo])
    return float(round(caps[lo] + t * (caps[hi] - caps[lo])))


@dataclass
class CVRPInstance:
    depot: Tensor       # (2,)
    coords: Tensor      # (n, 2)
    demand: Tensor      # (n,)        demand ratio q_i / Q
    distance: Tensor    # (n+1, n+1)  index 0 = depot, 1..n = customers

    # Instance-static derived data (Laplacian eigendecomposition, static slot set,
    # host copies), keyed by consumer. The instance is immutable, so each value is
    # computed once and reused by every encode; the cache never takes part in
    # construction or equality.
    _cache: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    @property
    def n_nodes(self) -> int:
        return self.coords.size(0)

    @property
    def device(self) -> torch.device:
        return self.coords.device

    def all_coords(self) -> Tensor:
        """Depot + customers stacked as 0..n: (n+1, 2)."""
        return torch.cat([self.depot[None, :], self.coords], dim=0)

    def demand_of(self, c: int) -> float:
        """Demand ratio q_c / Q of customer ``c`` (distance index, 1..n).

        ``demand`` is indexed ``0..n-1``, so customer ``c`` is ``demand[c - 1]``.
        Reads a cached host copy: this sits in the insertion inner loops, where a
        per-call device read would synchronize.
        """
        dl = self._cache.get("demand_list")
        if dl is None:
            dl = self.demand.tolist()
            self._cache["demand_list"] = dl
        return dl[c - 1]

    def max_distance(self) -> float:
        """``float(distance.max())``, cached (the features normalize by it every iteration)."""
        md = self._cache.get("max_dist_f")
        if md is None:
            md = float(self.distance.max())
            self._cache["max_dist_f"] = md
        return md

    def max_distance_tensor(self) -> Tensor:
        """``distance.max()`` as a cached 0-d tensor on the instance's device."""
        md = self._cache.get("max_dist_t")
        if md is None:
            md = self.distance.max()
            self._cache["max_dist_t"] = md
        return md

    def route_cost_tensor(self, route) -> Tensor:
        """0-d tensor cost of one route of customer ids (1..n), depot at both ends."""
        if len(route) == 0:
            return self.distance.new_zeros(())
        idx = torch.as_tensor(route, dtype=torch.long, device=self.device)
        depot = idx.new_zeros(1)
        idx = torch.cat((depot, idx, depot))
        return self.distance[idx[:-1], idx[1:]].sum()

    def route_costs(self, routes) -> Tensor:
        """(R,) costs of routes of customer ids (1..n), in one scatter over all edges."""
        costs = self.distance.new_zeros(len(routes))
        if len(routes) == 0:
            return costs

        src: list[int] = []
        dst: list[int] = []
        seg: list[int] = []
        for rid, route in enumerate(routes):
            prev = 0
            for c in route:
                ci = int(c)
                src.append(prev)
                dst.append(ci)
                seg.append(rid)
                prev = ci
            if prev != 0:
                src.append(prev)
                dst.append(0)
                seg.append(rid)
        if not src:
            return costs

        src_t = torch.tensor(src, dtype=torch.long, device=self.device)
        dst_t = torch.tensor(dst, dtype=torch.long, device=self.device)
        seg_t = torch.tensor(seg, dtype=torch.long, device=self.device)
        costs.scatter_add_(0, seg_t, self.distance[src_t, dst_t])
        return costs

    def solution_cost(self, routes) -> float:
        """Total cost of a solution given as routes of customer ids (1..n)."""
        return float(self.route_costs(routes).sum())

    @classmethod
    def random(cls, n_nodes: int, device: torch.device, *,
               capacity: float | None = None,
               generator: torch.Generator | None = None) -> CVRPInstance:
        """Draw one uniform-random instance on the unit square (Section 4.1).

        Depot and customers ~ U[0,1]^2, integer demands ~ U{1..9} divided by Q
        (:func:`default_capacity` unless ``capacity`` is given). ``None`` for
        ``generator`` uses the global RNG; a CUDA generator drives draws only on
        its own device.
        """
        capacity = default_capacity(n_nodes) if capacity is None else capacity
        depot = torch.rand(2, device=device, generator=generator)
        coords = torch.rand(n_nodes, 2, device=device, generator=generator)
        demand = torch.randint(1, 10, (n_nodes,), device=device,
                               generator=generator).float() / capacity
        all_coords = torch.cat([depot[None, :], coords], dim=0)
        distance = torch.cdist(all_coords, all_coords, compute_mode="donot_use_mm_for_euclid_dist")
        return cls(depot=depot, coords=coords, demand=demand, distance=distance)
