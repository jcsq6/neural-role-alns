"""Search-state snapshot: an instance paired with a current solution.

A :class:`Snapshot` builds the solution-dependent inputs of the dynamic stack
(Appendix A.1): the per-node dynamic features u_i(t), the route-token
features, the route map, and the Laplacian positional encoding with its random
sign flip, and assembles them into the :class:`~nralns.graph.InstanceGraph`
the backbone consumes. It sits between the data model (:mod:`..instance`,
:mod:`..graph`) and the search loop and has no ``nn.Module`` dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import torch
from torch import Tensor

from ..graph import ArchConfig, InstanceGraph
from ..instance import CVRPInstance
from .operators import load_limit


@dataclass
class Snapshot:
    """An instance paired with a current solution (``routes``: customer ids 1..n).

    Feature tensors are cached per route version; after mutating ``routes`` the
    caller must call :meth:`invalidate_solution_cache`.
    """

    cfg: ArchConfig
    inst: CVRPInstance
    routes: list[list[int]]
    # cost(sigma_0) / n, set by :meth:`initial`
    sigma0_mean_edge: float | None = field(default=None, init=False, compare=False, repr=False)
    _route_version: int = field(default=0, init=False, compare=False, repr=False)
    _dyn_feat_cache: tuple[int, Tensor] | None = field(default=None, init=False, compare=False, repr=False)
    _route_x_cache: tuple[int, Tensor] | None = field(default=None, init=False, compare=False, repr=False)
    _route_of_cache: tuple[int, Tensor] | None = field(default=None, init=False, compare=False, repr=False)
    _slot_cache_cache: tuple[int, Any] | None = field(default=None, init=False, compare=False, repr=False)

    @classmethod
    def initial(cls, cfg: ArchConfig, inst: CVRPInstance,
                capacity_slack: float | None = None) -> Snapshot:
        """sigma_0: the capacity-feasible nearest-neighbour construction (Section
        3.6).

        Each route starts at the depot and appends the nearest unvisited customer
        that still fits; a new route opens when none fits. A customer fits when the
        route's load (the double sum of the float32 demand ratios) plus its ratio is at
        most :func:`~nralns.search.operators.load_limit` of ``capacity_slack``:
        ``1 + 1e-9`` by default, which leaves some routes one customer short of an
        exactly-full integer load; ``0.5 / Q`` (the capacity tolerance) admits every
        exactly-full route.
        """
        limit = load_limit(capacity_slack)
        unvisited = set(range(1, inst.n_nodes + 1))
        dist = inst.distance
        routes: list[list[int]] = []
        while unvisited:
            route: list[int] = []
            load, cur = 0.0, 0  # start at the depot
            while True:
                feasible = [c for c in unvisited if load + inst.demand_of(c) <= limit]
                if not feasible:
                    break
                nxt = min(feasible, key=lambda c: float(dist[cur, c]))
                route.append(nxt)
                load += inst.demand_of(nxt)
                unvisited.discard(nxt)
                cur = nxt
            if not route:  # unreachable for demand ratios <= 1; guards an endless loop
                break
            routes.append(route)
        snap = cls(cfg, inst, routes)
        snap.sigma0_mean_edge = inst.solution_cost(routes) / max(inst.n_nodes, 1)
        return snap

    @property
    def device(self) -> torch.device:
        return self.inst.device

    # --- feature construction ------------------------------------------------
    def instance_graph(self, search_x: Tensor | None = None, generator: torch.Generator | None = None) -> InstanceGraph:
        """The :class:`InstanceGraph` of this snapshot.

        ``search_x`` defaults to zeros; ``generator`` draws the Laplacian sign flip
        (see :meth:`lap_pe`).
        """
        cached_slot = self._slot_cache_cache
        slot_cache = cached_slot[1] if cached_slot is not None and cached_slot[0] == self._route_version else None
        return InstanceGraph.from_cvrp(
            self.cfg, self.inst, routes=self.routes,
            dyn_feat=self.dyn_feat(), route_x=self.route_x(), route_of=self.route_of(),
            search_x=search_x if search_x is not None else torch.zeros(self.cfg.search_feat_dim, device=self.device),
            lap_pe=self.lap_pe(generator),
            slot_cache=slot_cache, slot_cache_sink=self._store_slot_cache,
        )

    def _store_slot_cache(self, slot_cache: Any) -> None:
        """Keep the route-dependent slot cache that :func:`collate` built for this snapshot."""
        self._slot_cache_cache = (self._route_version, slot_cache)

    def lap_pe(self, generator: torch.Generator | None = None) -> Tensor:
        """(n+1, lap_dim) Laplacian positional encoding (Appendix A.1).

        With a ``generator``, every nonzero column is multiplied by an independent
        random sign. The search loop passes its generator on every iteration, so the
        draw always consumes the stream, although the dynamic stack never reads
        the customer/depot features; removing it would shift every later draw.
        """
        base = self._lap_pe_base()                               # (n+1, lap_dim), unflipped
        ncols = self._lap_pe_cols
        if generator is None or ncols == 0:
            return base.clone()
        out = base.clone()
        sign = torch.randint(0, 2, (ncols,), generator=generator,
                             device=generator.device).to(self.device) * 2 - 1
        out[1:, :ncols] = out[1:, :ncols] * sign
        return out

    def _lap_pe_base(self) -> Tensor:
        """Unflipped encoding, cached on the instance.

        Eigenvectors of the symmetric-normalized Laplacian of the symmetrized
        customer kNN graph, skipping the trivial one, zero-padded to ``lap_dim``;
        the depot row is zero. Eigenvector signs depend on the LAPACK build.
        """
        cached = self.inst._cache.get("lap_pe")
        if cached is not None and cached[0] == self.cfg.lap_dim:
            self._lap_pe_cols = cached[2]
            return cached[1]
        cfg, inst = self.cfg, self.inst
        n = inst.n_nodes
        device = self.device
        out = torch.zeros(n + 1, cfg.lap_dim, device=device)
        ncols = 0
        if n >= 2:
            d = torch.cdist(inst.coords, inst.coords)
            k = min(cfg.k, n - 1)
            knn = d.topk(k + 1, largest=False).indices[:, 1:]    # drop self-column
            adj = torch.zeros(n, n, device=device)
            rows = torch.arange(n, device=device).unsqueeze(1).expand(-1, k)
            adj[rows.reshape(-1), knn.reshape(-1)] = 1.0
            adj = torch.maximum(adj, adj.t())                    # symmetrize
            deg = adj.sum(1)
            dinv = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
            lap = torch.eye(n, device=device) - dinv[:, None] * adj * dinv[None, :]
            # decomposed on CPU (no eigh kernel on every backend)
            _, evecs = torch.linalg.eigh(lap.cpu())              # ascending eigenvalues
            evecs = evecs.to(device)
            pe = evecs[:, 1:1 + cfg.lap_dim]                     # skip the trivial vector
            ncols = pe.size(1)
            out[1:, :ncols] = pe
        inst._cache["lap_pe"] = (cfg.lap_dim, out, ncols)
        self._lap_pe_cols = ncols
        return out

    def dyn_feat(self) -> Tensor:
        """(n+1, dyn_feat_dim) dynamic features u_i(t), rows [depot, customers].

        Customer columns: 0-1 sin/cos of the position in the route, 2 route load,
        3 route length / max distance, 4 route size / n, 5 residual capacity,
        6 marginal removal cost delta_i / max distance, 7 depot distance / max
        distance; columns 8-11 and the depot row are zero.
        """
        cached = self._dyn_feat_cache
        if cached is not None and cached[0] == self._route_version:
            return cached[1]

        cfg, inst, routes = self.cfg, self.inst, self.routes
        n = inst.n_nodes
        dist = inst.distance
        device = self.device
        dyn = torch.zeros(n + 1, cfg.dyn_feat_dim, device=device)
        max_d = inst.max_distance() + 1e-9                       # cached; no per-rebuild sync
        demand = inst._cache.get("demand_list")
        if demand is None:
            demand = inst.demand.tolist()                        # one sync per instance
            inst._cache["demand_list"] = demand

        cust: list[int] = []
        pred: list[int] = []
        succ: list[int] = []
        frac: list[float] = []
        load_pc: list[float] = []
        card_pc: list[float] = []
        rlen_route: list[Tensor] = []                            # per nonempty route, on device
        rlen_count: list[int] = []
        for route in routes:
            k = len(route)
            if k == 0:
                continue
            load = sum(demand[c - 1] for c in route)
            rlen_route.append(inst.route_cost_tensor(route))
            rlen_count.append(k)
            full = [0, *route, 0]
            for pos, c in enumerate(route):
                cust.append(c)
                pred.append(full[pos])
                succ.append(full[pos + 2])
                frac.append((pos + 1) / (k + 1))
                load_pc.append(load)
                card_pc.append(k)
        if not cust:
            self._dyn_feat_cache = (self._route_version, dyn)
            return dyn

        c_t = torch.tensor(cust, device=device)
        pred_t = torch.tensor(pred, device=device)
        succ_t = torch.tensor(succ, device=device)
        frac_t = torch.tensor(frac, device=device)
        load_t = torch.tensor(load_pc, device=device)
        rlen_t = torch.stack(rlen_route).repeat_interleave(
            torch.tensor(rlen_count, dtype=torch.long, device=device))
        delta = dist[pred_t, c_t] + dist[c_t, succ_t] - dist[pred_t, succ_t]  # marginal removal cost
        dyn[c_t, 0] = torch.sin(2 * math.pi * frac_t)            # cyclic position-in-route
        dyn[c_t, 1] = torch.cos(2 * math.pi * frac_t)
        dyn[c_t, 2] = load_t                                     # route load ratio
        dyn[c_t, 3] = rlen_t / max_d                             # route length
        dyn[c_t, 4] = torch.tensor(card_pc, device=device) / n  # route cardinality
        dyn[c_t, 5] = 1.0 - load_t                              # residual capacity
        dyn[c_t, 6] = delta / max_d                             # delta_i
        dyn[c_t, 7] = dist[0, c_t] / max_d                      # depot distance
        self._dyn_feat_cache = (self._route_version, dyn)
        return dyn

    def route_x(self) -> Tensor:
        """(R, route_feat_dim) route-token features.

        Columns: 0 load, 1 length / max distance, 2 size / n, 3 mean and 4 max member
        demand, 5-6 centroid; column 7 is zero.
        """
        cached = self._route_x_cache
        if cached is not None and cached[0] == self._route_version:
            return cached[1]

        cfg, inst, routes = self.cfg, self.inst, self.routes
        R = len(routes)
        rx = torch.zeros(R, cfg.route_feat_dim, device=self.device)
        if R == 0:
            self._route_x_cache = (self._route_version, rx)
            return rx
        n = inst.n_nodes
        device = self.device
        max_d = inst.max_distance_tensor() + 1e-9

        seg: list[int] = []
        custm: list[int] = []                                    # customer 0-indexed
        for rid, route in enumerate(routes):
            for c in route:
                seg.append(rid)
                custm.append(c - 1)
        card = torch.tensor([len(route) for route in routes], dtype=rx.dtype, device=device)
        rlen = inst.route_costs(routes)
        if not custm:
            self._route_x_cache = (self._route_version, rx)
            return rx
        seg_t = torch.tensor(seg, dtype=torch.long, device=device)
        custm_t = torch.tensor(custm, dtype=torch.long, device=device)
        dem = inst.demand[custm_t]                               # (P,)
        crd = inst.coords[custm_t]                               # (P, 2)

        def pool(src: Tensor, reduce: str) -> Tensor:
            out = torch.zeros(R, device=device)
            return out.scatter_reduce(0, seg_t, src, reduce=reduce, include_self=False)

        rx[:, 0] = pool(dem, "sum")                              # load ratio
        rx[:, 1] = rlen / max_d                                  # length
        rx[:, 2] = card / n                                      # cardinality
        rx[:, 3] = pool(dem, "mean")
        rx[:, 4] = pool(dem, "amax")
        rx[:, 5] = pool(crd[:, 0], "mean")                       # centroid x
        rx[:, 6] = pool(crd[:, 1], "mean")                       # centroid y
        self._route_x_cache = (self._route_version, rx)
        return rx

    def route_of(self) -> Tensor:
        """(n+1,) LOCAL entity -> route id; the depot entry is 0."""
        cached = self._route_of_cache
        if cached is not None and cached[0] == self._route_version:
            return cached[1]
        device = self.device
        route_of = torch.zeros(self.inst.n_nodes + 1, dtype=torch.long, device=device)
        lengths = [len(route) for route in self.routes]
        if any(lengths):
            cust = torch.tensor([c for route in self.routes for c in route],
                                dtype=torch.long, device=device)
            route_ids = torch.repeat_interleave(
                torch.arange(len(self.routes), dtype=torch.long, device=device),
                torch.tensor(lengths, dtype=torch.long, device=device),
            )
            # customers partition across routes, so a plain assignment suffices
            route_of[cust] = route_ids
        self._route_of_cache = (self._route_version, route_of)
        return route_of

    # --- learned-repair candidates -------------------------------------------
    @cached_property
    def _knn_neighbors(self) -> dict[int, set[int]]:
        """Per-customer kNN neighbour sets (instance-static)."""
        cfg, inst = self.cfg, self.inst
        n = inst.n_nodes
        cust_dist = inst.distance[1:, 1:]
        k = min(cfg.k, n - 1)
        knn = cust_dist.topk(k + 1, largest=False).indices[:, 1:] + 1   # back to 1..n ids
        return {c: set(knn[c - 1].tolist()) for c in range(1, n + 1)}

    @cached_property
    def allowed_slots(self) -> dict[int, set[int]]:
        """Per customer: its kNN neighbours plus the members of its current route.

        The learned repair offers customer c the gaps incident to this set (its
        former route, since ``routes`` is the pre-destroy incumbent), plus the
        exact-delta gaps and route opening (Appendix C.1).
        """
        allowed: dict[int, set[int]] = {c: set(nb) for c, nb in self._knn_neighbors.items()}
        for route in self.routes:                                      # current-route members
            members = set(route)
            for c in route:
                allowed[c] |= members
        return allowed

    def invalidate_solution_cache(self) -> None:
        """Drop every route-dependent cache; call after changing ``routes``."""
        self._route_version += 1
        self.__dict__.pop("allowed_slots", None)
        self._dyn_feat_cache = None
        self._route_x_cache = None
        self._route_of_cache = None
        self._slot_cache_cache = None
