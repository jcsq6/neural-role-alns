"""Data model: the entity graph of Section 3.2.

Turns per-instance, *locally indexed* CVRP state into the single flattened graph
the network in :mod:`.model` consumes. All index arithmetic lives here (global row
layout, slot-set construction, static<->dynamic slot alignment, segment indices);
the network never computes a global row, a slot ordering or an alignment mask,
and the search loop owns the actions taken on the graph (removal orders, repair
candidates). Layering: ``instance -> graph -> model``; this module depends only on
:mod:`.instance` and torch, so :func:`collate` runs without a network.

Local index convention for a single :class:`InstanceGraph`::

    depot        -> 0
    customers    -> 1 .. n
    route tokens -> n+1 .. n+R
    search token -> n+R+1

Global (flattened-batch) row layout, owned by :class:`LayoutAuthority`::

    [ depots (B) | customers (sum n_b) | route tokens (sum R_b) | search (B) ]

so ``softmax``/``scatter`` group by the query index and no dense padding is
materialized.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from itertools import accumulate
from typing import Literal, overload

import torch
from torch import Tensor

from .instance import CVRPInstance


# ---------------------------------------------------------------------------
# Entity and relation typing
# ---------------------------------------------------------------------------
class EntityType(IntEnum):
    """Entity type nu(u) of Eq. (2). The value is the row of the type embedding."""

    CUST = 0   # customer
    DEP = 1    # depot v_0 (a physical node, not a token)
    ROUTE = 2  # route token g_r (dynamic stack only)
    SRCH = 3   # search token z (dynamic stack only)


class Relation(IntEnum):
    """Relation labels xi of the multi-hot set rho_t(u, v) summed in Eq. (4).

    The value is the row of the relation embedding table.
    """

    KNN = 0  # symmetrized customer kNN
    RT = 1   # consecutive customers in the current route
    SR = 2   # same current route
    DEP = 3  # depot-customer hub
    MEM = 4  # customer <-> its route token
    CTX = 5  # search-token / route-token context


class EdgeClass(IntEnum):
    """Slot class kappa(u, v) (Table 1): selects the raw pair-feature encoder."""

    NN = 0   # problem node -> problem node: geometric features x^edge
    MEM = 1  # customer <-> route token: relation embedding only
    CTX = 2  # search/context or route-token pair: relation embedding only


N_RELATIONS = len(Relation)
# The relations a cached static slot can newly acquire at the edge handoff of
# Eq. (8): only their embeddings are added to the cached static edge state.
DYNAMIC_RELATIONS: tuple[Relation, ...] = (Relation.RT, Relation.SR)


# ---------------------------------------------------------------------------
# Decode-mode registry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DecodeMode:
    """One decode mode of the repair head: greedy argmax or sampling at ``temp``.

    The decode-mode axis is one factor of the arm (destroy head x decode mode x
    destruction bucket). Under classical repair the mode is drawn but unused; its
    width still fixes the arm count, the selector's draw range and the search
    token's previous-arm layout.
    """

    name: str
    kind: Literal["greedy", "sampling"]
    temp: float | None = None   # required for sampling

    def __post_init__(self) -> None:
        if self.kind == "sampling" and self.temp is None:
            raise ValueError(f"decode mode {self.name!r} (sampling) requires a temp")


def _default_decode_modes() -> tuple[DecodeMode, ...]:
    # T = 0.3 stays close to greedy; T = 1.0 is the scale the cost anchor
    # (Eq. (C.2)) calibrates the repair score to.
    return (
        DecodeMode("greedy", "greedy"),
        DecodeMode("sampling_t0.3", "sampling", temp=0.3),
        DecodeMode("sampling_t1", "sampling", temp=1.0),
    )


# ---------------------------------------------------------------------------
# Configuration (Table 2)
# ---------------------------------------------------------------------------
@dataclass
class ArchConfig:
    """Architecture configuration; the defaults are the paper's (Table 2).

    Every field is stored in a checkpoint's ``config`` (``dataclasses.asdict``). The
    released checkpoints also store settings that had no effect on the model; the
    loaders ignore keys that are not fields here.
    """

    # --- backbone widths ---
    d: int = 128          # embedding width
    n_heads: int = 8      # attention heads N_h (d_h = d / n_heads)
    d_e: int = 32         # edge-state width
    ff_width: int = 512   # feed-forward width (pre-LN)

    # --- depths ---
    L_s: int = 4          # static stream depth
    L_d: int = 2          # dynamic stack depth

    # --- sparsity / encodings ---
    k: int = 12           # k of the symmetrized kNN slots
    lap_dim: int = 16     # Laplacian positional-encoding eigenvectors

    # --- raw input feature widths per entity type (Appendix A.1) ---
    # customers/depot: coords(2) + depot-relative radius, angle(2) + demand ratio(1);
    # the Laplacian encoding is appended (node_in_dim).
    node_geom_dim: int = 5
    # route token: 7 route statistics + 1 zero column (Snapshot.route_x)
    route_feat_dim: int = 8
    # search token: 15 used columns + 1 zero column (ALNSInstance._search_tokens)
    search_feat_dim: int = 16
    # per-node dynamic features u_i(t): 8 features + 4 zero columns (Snapshot.dyn_feat)
    dyn_feat_dim: int = 12
    # x^edge of an NN slot: 4 features + 1 zero column (edge_geom)
    edge_geom_dim: int = 5

    # --- operator heads ---
    # intensifier, diversifier, related. The related head (index 2) is built but
    # not used by the solver (Shaw removal fills the related slot).
    n_destroy_heads: Literal[3] = 3
    destruction_buckets: tuple[float, ...] = (0.10, 0.20, 0.35)   # fractions F
    # Training role temperatures; the solver overrides the diversifier's at run time.
    role_temps: tuple[float, ...] = (0.4, 1.8, 1.0)
    decode_modes: tuple[DecodeMode, ...] = field(default_factory=_default_decode_modes)
    # s_max of the repair score saturation (Eq. (C.1))
    score_clip: float = 10.0
    # M: cheapest capacity-feasible routed gaps added to each customer's repair
    # candidates (Appendix C.1); >= 2 keeps best and runner-up visible.
    repair_exact_topk: int = 2
    # width of the refreshed repair state v_t (Eq. (C.1))
    repair_state_dim: Literal[4] = 4

    def __post_init__(self) -> None:
        if self.repair_exact_topk < 2:
            raise ValueError(
                "ArchConfig.repair_exact_topk must be >= 2 so the best and "
                "runner-up exact-delta slots remain representable"
            )
        n_greedy = sum(1 for dm in self.decode_modes if dm.kind == "greedy")
        if n_greedy != 1:
            raise ValueError(
                f"ArchConfig.decode_modes must contain exactly one 'greedy' entry (got {n_greedy})"
            )

    @property
    def n_decode_modes(self) -> int:
        return len(self.decode_modes)

    @property
    def d_head(self) -> int:
        assert self.d % self.n_heads == 0, "d must be divisible by n_heads"
        return self.d // self.n_heads

    @property
    def node_in_dim(self) -> int:
        """Raw feature width of CUST/DEP entities: geometry + Laplacian encoding."""
        return self.node_geom_dim + self.lap_dim

    @property
    def n_arms(self) -> int:
        """Arm count: destroy head x decode mode x destruction bucket."""
        return self.n_destroy_heads * self.n_decode_modes * len(self.destruction_buckets)

    @overload
    def arm(self, idx: Tensor) -> tuple[Tensor, Tensor, Tensor]: ...

    @overload
    def arm(self, idx: int) -> tuple[int, int, int]: ...

    def arm(self, idx: Tensor | int) -> tuple[Tensor | int, Tensor | int, Tensor | int]:
        """Split a flat arm index into (head, mode, bucket)."""
        head = idx // (self.n_decode_modes * len(self.destruction_buckets))
        mode = (idx // len(self.destruction_buckets)) % self.n_decode_modes
        bucket = idx % len(self.destruction_buckets)
        return head, mode, bucket

    def pack_arm(self, head: Tensor | int, mode: Tensor | int,
                 bucket: Tensor | int) -> Tensor | int:
        """Inverse of :meth:`arm`; ints and tensors broadcast."""
        return (head * self.n_decode_modes + mode) * len(self.destruction_buckets) + bucket

    @overload
    def partial_arm(self, head: Tensor, bucket: Tensor) -> Tensor: ...

    @overload
    def partial_arm(self, head: int, bucket: int) -> int: ...

    def partial_arm(self, head: Tensor | int, bucket: Tensor | int) -> Tensor | int:
        """Flat (head, bucket) index, the arm without its decode mode.

        It indexes the repair head's arm embedding bar a_t (Eq. (C.1)) and the
        selection units of roulette selection.
        """
        return head * len(self.destruction_buckets) + bucket

    @overload
    def unpack_partial_arm(self, idx: Tensor) -> tuple[Tensor, Tensor]: ...

    @overload
    def unpack_partial_arm(self, idx: int) -> tuple[int, int]: ...

    def unpack_partial_arm(self, idx: Tensor | int) -> tuple[Tensor | int, Tensor | int]:
        """Inverse of :meth:`partial_arm`: (head, bucket)."""
        n_bucket = len(self.destruction_buckets)
        return idx // n_bucket, idx % n_bucket

    def num_to_remove(self, n_customers: int, bucket: int) -> int:
        """Removal-set size |D_t| for destruction ``bucket``: Eq. (11) for n >= 4.

        ``round`` is Python's round-half-to-even.
        """
        return max(4, min(n_customers, round(self.destruction_buckets[bucket] * n_customers)))


# ---------------------------------------------------------------------------
# Edge slots container
# ---------------------------------------------------------------------------
@dataclass
class EdgeSlots:
    """An ordered slot set (A_s, or A(t) of Eq. (3)) in flattened COO form.

    Each ordered (query u, key v) pair appears once; co-occurring relations are
    merged into the multi-hot ``rho`` of that slot.
    """

    q_idx: Tensor          # (E,) query entity row u
    k_idx: Tensor          # (E,) key entity row v
    cls: Tensor            # (E,) EdgeClass
    rho: Tensor            # (E, N_RELATIONS) multi-hot relation set
    geom: Tensor           # (E, edge_geom_dim) x^edge, zero unless cls == NN
    state: Tensor | None = None  # (E, d_e) current edge state, set by the encoder

    @property
    def n_slots(self) -> int:
        return self.q_idx.size(0)


# ---------------------------------------------------------------------------
# Geometric edge features
# ---------------------------------------------------------------------------
def edge_geom(all_coords: Tensor, dist: Tensor, u: Tensor, v: Tensor) -> Tensor:
    """Raw pair features x^edge of NN slots (u, v), in LOCAL indices.

    ``[c_uv, log(1 + c_uv), 0, atan2(p_v - p_u), c_u0 + c_0v - c_uv]``: the four
    features of Appendix A.2 plus an always-zero third
    column, which the checkpoints' ``phi_NN`` input width includes.

    Args:
        all_coords: (n+1, 2) depot+customer coordinates, index 0 = depot.
        dist:       (n+1, n+1) pairwise distances.
        u, v:       (E,) long local entity indices.
    """
    d = dist[u, v]                                   # (E,)
    dvec = all_coords[v] - all_coords[u]             # (E, 2)
    angle = torch.atan2(dvec[:, 1], dvec[:, 0])      # (E,)
    savings = dist[u, 0] + dist[0, v] - dist[u, v]   # (E,) Clarke-Wright
    rank = torch.zeros_like(d)                       # always-zero column
    return torch.stack([d, torch.log1p(d), rank, angle, savings], dim=-1)


@dataclass
class _StaticGraph:
    """Instance-static parts of an :class:`InstanceGraph`, cached on the instance.

    They depend only on geometry and demand, not on the solution or the Laplacian
    sign flip, so they are built once per instance and reused by every encode.
    """

    cust_geom: Tensor             # (n, node_geom_dim) coords + depot-relative polar + demand
    dep_geom: Tensor              # (1, node_geom_dim)
    static_pairs: Tensor          # (E_s, 2) long LOCAL (u, v)
    static_rho: Tensor            # (E_s, N_RELATIONS)
    static_geom: Tensor           # (E_s, edge_geom_dim)
    static_pairs_list: list[tuple[int, int]]
    static_pairs_set: set[tuple[int, int]]


def _build_static_graph(cfg: ArchConfig, inst: CVRPInstance) -> _StaticGraph:
    """Build (or fetch from the instance cache) the instance-static graph parts."""
    cached = inst._cache.get("static_graph")
    if cached is not None and cached[0] == (cfg.k, cfg.lap_dim):
        return cached[1]

    depot = inst.depot                       # (2,)
    coords = inst.coords                     # (n, 2)
    demand = inst.demand                     # (n,)  demand ratio q_i / Q
    all_coords = inst.all_coords()           # (n+1, 2), index 0 = depot
    dist = inst.distance                     # (n+1, n+1)
    n = coords.size(0)
    device = coords.device

    # node geometry of Appendix A.1 (the Laplacian encoding is
    # appended per encode): coords, depot-relative radius and angle, demand.
    rel = coords - depot                                      # (n, 2)
    radius = rel.norm(dim=-1, keepdim=True)                   # (n, 1)
    theta = torch.atan2(rel[:, 1], rel[:, 0]).unsqueeze(-1)   # (n, 1)
    cust_geom = torch.cat([coords, radius, theta, demand.unsqueeze(-1)], dim=-1)
    dep_geom = torch.cat([depot.unsqueeze(0), torch.zeros(1, 3, device=device)], dim=-1)

    # A_s = depot hub + symmetrized kNN, all NN class. The insertion-ordered dict
    # merges co-occurring relations onto one slot and fixes the static slot order.
    static_rel: dict[tuple[int, int], set[Relation]] = {}

    def add(u: int, v: int, r: Relation) -> None:
        static_rel.setdefault((u, v), set()).add(r)

    for c in range(1, n + 1):                                 # depot hub edges
        add(0, c, Relation.DEP)
        add(c, 0, Relation.DEP)
    cust_dist = dist[1:, 1:]                                  # (n, n)
    knn = cust_dist.topk(min(cfg.k + 1, n), largest=False).indices  # self at col 0
    for i in range(n):
        for j in knn[i, 1:].tolist():
            add(i + 1, j + 1, Relation.KNN)
            add(j + 1, i + 1, Relation.KNN)

    items = list(static_rel.items())
    static_pairs_list = [uv for uv, _ in items]
    static_pairs_set = set(static_pairs_list)
    static_pairs = torch.tensor(static_pairs_list, dtype=torch.long, device=device).reshape(len(items), 2)
    # multi-hot relation set per slot, written with one indexed assignment
    rho_rows: list[int] = []
    rho_cols: list[int] = []
    for i, (_, rels) in enumerate(items):
        for r in rels:
            rho_rows.append(i)
            rho_cols.append(int(r))
    static_rho = torch.zeros(len(items), N_RELATIONS, device=device)
    if rho_rows:
        static_rho[rho_rows, rho_cols] = 1.0
    static_geom = edge_geom(all_coords, dist, static_pairs[:, 0], static_pairs[:, 1])

    sg = _StaticGraph(cust_geom=cust_geom, dep_geom=dep_geom, static_pairs=static_pairs,
                      static_rho=static_rho, static_geom=static_geom,
                      static_pairs_list=static_pairs_list,
                      static_pairs_set=static_pairs_set)
    inst._cache["static_graph"] = ((cfg.k, cfg.lap_dim), sg)
    return sg


# ---------------------------------------------------------------------------
# Per-instance graph (LOCAL indices)
# ---------------------------------------------------------------------------
@dataclass
class _SlotCache:
    """The per-instance products of :func:`collate` that do not depend on batch position.

    The NN class vector, the cached-slot relation sets with their RT/SR overlays,
    and the dynamic-only slots in LOCAL indices. They depend only on geometry and
    routes, so :class:`~nralns.search.state.Snapshot` keeps them while its routes are
    unchanged; only the mapping to global rows is redone per collate.
    """

    nn_cls: Tensor          # (E_s,) static/cached NN edge class
    cached_rho: Tensor      # (E_s, N_RELATIONS) cached-slot rho with RT/SR flips
    dyn_local_pairs: Tensor  # (M, 2) dynamic-only LOCAL (u, v)
    dyn_cls: Tensor         # (M,)
    dyn_rho: Tensor         # (M, N_RELATIONS)
    dyn_geom: Tensor        # (M, edge_geom_dim)


@dataclass
class InstanceGraph:
    """One instance and its current solution, in LOCAL indices.

    Carries the raw entity features, the static slot set A_s (kNN + depot hub) and
    the route partition; :func:`collate` derives the dynamic slots, the RT/SR
    overlays, all global offsets and the static<->dynamic slot alignment from it.
    Built by :meth:`from_cvrp`.
    """

    # raw entity features x_u of Eq. (2)
    dep_x: Tensor        # (1, node_in_dim)
    cust_x: Tensor       # (n, node_in_dim)
    dyn_feat: Tensor     # (n+1, dyn_feat_dim) u_i(t), LOCAL order [depot, cust_1..n]
    route_x: Tensor      # (R, route_feat_dim)
    search_x: Tensor     # (search_feat_dim,)

    # solution structure (drives the RT/SR overlays and the MEM/CTX slots)
    routes: list[list[int]]  # ordered LOCAL customer ids (1..n) per route
    route_of: Tensor         # (n+1,) long: local entity -> route id; depot entry unused

    # geometry for x^edge (A_s and the new routed-adjacency slots)
    all_coords: Tensor   # (n+1, 2) index 0 = depot
    dist: Tensor         # (n+1, n+1)

    # static slot set A_s (instance-static, shared with the instance cache)
    static_pairs: Tensor  # (E_s, 2) long, LOCAL (u, v)
    static_rho: Tensor    # (E_s, N_RELATIONS)
    static_geom: Tensor   # (E_s, edge_geom_dim)
    static_pairs_list: list[tuple[int, int]]   # host copies of static_pairs
    static_pairs_set: set[tuple[int, int]]

    # Route-dependent collate products, filled by the first :func:`collate` (or
    # supplied by the snapshot that built this graph); ``_slot_cache_sink`` hands a
    # freshly built cache back to that snapshot.
    _slot_cache: _SlotCache | None = field(default=None, compare=False, repr=False)
    _slot_cache_sink: Callable[[_SlotCache], None] | None = field(default=None, compare=False, repr=False)

    @property
    def n(self) -> int:
        return self.cust_x.size(0)

    @property
    def n_routes(self) -> int:
        return len(self.routes)

    @classmethod
    def from_cvrp(cls, cfg: ArchConfig, inst: CVRPInstance, *,
                  routes: list[list[int]], route_of: Tensor, dyn_feat: Tensor,
                  route_x: Tensor, search_x: Tensor, lap_pe: Tensor,
                  slot_cache: _SlotCache | None = None,
                  slot_cache_sink: Callable[[_SlotCache], None] | None = None,
                  ) -> InstanceGraph:
        """Assemble the graph of ``inst`` under the solution ``routes``.

        The customer/depot features are the cached static geometry with ``lap_pe``
        ((n+1, lap_dim), depot row first) appended; the solution-state tensors
        (``route_of``, ``dyn_feat``, ``route_x``, ``search_x``) come from the caller.
        """
        assert cfg.node_geom_dim == 5, "from_cvrp builds coords+polar+demand (=5) node geom features"
        sg = _build_static_graph(cfg, inst)
        cust_x = torch.cat([sg.cust_geom, lap_pe[1:]], dim=-1)
        dep_x = torch.cat([sg.dep_geom, lap_pe[:1]], dim=-1)
        return cls(dep_x=dep_x, cust_x=cust_x, dyn_feat=dyn_feat, route_x=route_x,
                   search_x=search_x, routes=routes, route_of=route_of,
                   all_coords=inst.all_coords(), dist=inst.distance,
                   static_pairs=sg.static_pairs, static_rho=sg.static_rho,
                   static_geom=sg.static_geom, static_pairs_list=sg.static_pairs_list,
                   static_pairs_set=sg.static_pairs_set,
                   _slot_cache=slot_cache, _slot_cache_sink=slot_cache_sink)


# ---------------------------------------------------------------------------
# Layout authority: the single owner of row ranges and the offset map
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LayoutAuthority:
    """Owner of the flattened row layout ``[depots | customers | routes | search]``.

    Built by :func:`collate` from the per-instance counts; every consumer maps LOCAL
    ids to global rows through it.
    """

    B: int
    n_b: tuple[int, ...]            # customers per instance
    R_b: tuple[int, ...]           # routes per instance
    cust_prefix: tuple[int, ...]   # exclusive prefix sum of n_b, len B+1
    route_prefix: tuple[int, ...]  # exclusive prefix sum of R_b, len B+1
    # Lazily built per-instance local->global tables: tensors keyed by
    # (instance, device) for :meth:`global_rows`, Python lists for
    # :meth:`global_row_list`. A layout lives for a whole decode, so each is built once.
    _lut: dict = field(default_factory=dict, compare=False, repr=False)
    _row_lut: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def total_cust(self) -> int:
        return self.cust_prefix[-1]

    @property
    def total_routes(self) -> int:
        return self.route_prefix[-1]

    @property
    def total_nodes(self) -> int:
        """Depots + customers (the entities of the static stream)."""
        return self.B + self.total_cust

    @property
    def n_entities(self) -> int:
        return self.total_nodes + self.total_routes + self.B

    # canonical contiguous row ranges in the full entity tensor
    def cust_rows(self) -> slice:
        return slice(self.B, self.total_nodes)

    def route_rows(self) -> slice:
        return slice(self.total_nodes, self.total_nodes + self.total_routes)

    def search_rows(self) -> slice:
        return slice(self.total_nodes + self.total_routes, self.n_entities)

    def global_row_list(self, b: int) -> list[int]:
        """``local -> global row`` as a Python list for instance ``b`` (host-side loops).

        Local ids: depot 0, customers 1..n, route tokens n+1..n+R, search token n+R+1.
        """
        lut = self._row_lut.get(b)
        if lut is None:
            n, R = self.n_b[b], self.R_b[b]
            cust_base = self.B + self.cust_prefix[b]
            route_base = self.total_nodes + self.route_prefix[b]
            lut = [b]                                              # depot (local 0)
            lut += [cust_base + i for i in range(n)]              # customers 1..n
            lut += [route_base + i for i in range(R)]             # route tokens n+1..n+R
            lut.append(self.total_nodes + self.total_routes + b)  # search token
            self._row_lut[b] = lut
        return lut

    def global_rows(self, b: int, local: Tensor) -> Tensor:
        """Map a tensor of LOCAL entity ids of instance ``b`` to global rows."""
        return self._local_to_global(b, local.device)[local.long()]

    def _local_to_global(self, b: int, device: torch.device) -> Tensor:
        """Cached ``[0..n+R+1] -> global row`` table for instance ``b`` (per device)."""
        lut = self._lut.get((b, device))
        if lut is None:
            n, R = self.n_b[b], self.R_b[b]
            lut = torch.empty(n + R + 2, dtype=torch.long, device=device)
            lut[0] = b                                            # depot
            if n:
                lut[1:n + 1] = self.B + self.cust_prefix[b] + torch.arange(n, device=device)
            if R:
                lut[n + 1:n + 1 + R] = (self.total_nodes + self.route_prefix[b]
                                        + torch.arange(R, device=device))
            lut[n + 1 + R] = self.total_nodes + self.total_routes + b   # search token
            self._lut[(b, device)] = lut
        return lut


# ---------------------------------------------------------------------------
# Batched flattened graph (offsets applied, alignment owned)
# ---------------------------------------------------------------------------
@dataclass
class BatchedGraph:
    """The flattened batch graph the encoders consume, produced by :func:`collate`.

    Raw features in canonical row order, both slot sets in global rows, the
    static<->dynamic slot alignment, and the segment (graph id) indices.
    """

    layout: LayoutAuthority

    # raw node/token features in canonical row order
    dep_x: Tensor        # (B, node_in_dim)
    cust_x: Tensor       # (total_cust, node_in_dim)
    dyn_feat: Tensor     # (total_nodes, dyn_feat_dim), order [depots, customers]
    route_x: Tensor      # (total_routes, route_feat_dim)
    search_x: Tensor     # (B, search_feat_dim)

    # slot sets in global rows
    static_slots: EdgeSlots   # A_s
    dyn_slots: EdgeSlots      # A(t): [cached slots in A_s order ; dynamic-only slots]

    # static <-> dynamic slot alignment
    n_static: int             # = static_slots.n_slots
    is_cached: Tensor         # (E_dyn,) bool, True on the leading n_static slots
    cache_to_dyn: Tensor      # (n_static,) long: static slot i -> its row in dyn_slots

    # segment indices
    node_batch: Tensor        # (total_nodes,) graph id per static-node row [depots, custs]
    route_batch: Tensor       # (total_routes,) graph id per route-token row


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------
def _solution_pairs(g: InstanceGraph) -> tuple[set, set]:
    """Routed-adjacent and same-route ordered local pair sets from ``g.routes``."""
    routed_adj: set[tuple[int, int]] = set()
    same_route: set[tuple[int, int]] = set()
    for members in g.routes:
        for a, b in zip(members[:-1], members[1:]):
            routed_adj |= {(a, b), (b, a)}
        for a in members:
            for b in members:
                if a != b:
                    same_route.add((a, b))
    return routed_adj, same_route


def _cached_rho(g: InstanceGraph, routed_adj: set, same_route: set) -> Tensor:
    """Relation sets of the cached A_s slots at iteration t (the first term of Eq. (3)).

    Routed-adjacent pairs gain RT and SR, other same-route pairs gain SR. Only the
    dynamic copy changes; ``g.static_rho`` stays as the static stream saw it.
    """
    rho = g.static_rho.clone()
    rt_rows: list[int] = []
    sr_rows: list[int] = []
    for i, uv in enumerate(g.static_pairs_list):
        if uv in routed_adj:
            rt_rows.append(i)
        elif uv in same_route:
            sr_rows.append(i)
    if rt_rows:
        rho[rt_rows, int(Relation.RT)] = 1.0
        rho[rt_rows, int(Relation.SR)] = 1.0
    if sr_rows:
        rho[sr_rows, int(Relation.SR)] = 1.0
    return rho


def _dynamic_only_slots(cfg: ArchConfig, g: InstanceGraph,
                        routed_adj: set) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Dynamic-only slots A(t) \\ A_s of one instance (Eq. (3)), in LOCAL indices.

    Order: new routed-adjacency NN pairs (sorted), then MEM (c, g_r), (g_r, c) per
    customer, then search-token CTX (z, u), (u, z), then the route-token clique.
    Returns (pairs (M, 2), cls (M,), rho (M, N_RELATIONS), geom (M, edge_geom_dim)).
    """
    n, R = g.n, g.n_routes
    device = g.static_pairs.device
    route_base = n + 1
    z_local = n + 1 + R
    dyn_nn_pairs = [uv for uv in sorted(routed_adj) if uv not in g.static_pairs_set]
    if dyn_nn_pairs:
        nn_pairs = torch.tensor(dyn_nn_pairs, dtype=torch.long, device=device)
    else:
        nn_pairs = torch.empty((0, 2), dtype=torch.long, device=device)
    n_nn = nn_pairs.size(0)

    # E_mem: per customer, (c, route token) then (route token, c).
    cust = torch.arange(1, n + 1, dtype=torch.long, device=device)
    mem_pairs = torch.empty((2 * n, 2), dtype=torch.long, device=device)
    if n:
        rt = route_base + g.route_of[1:n + 1].to(device=device, dtype=torch.long)
        mem_pairs[0::2, 0] = cust
        mem_pairs[0::2, 1] = rt
        mem_pairs[1::2, 0] = rt
        mem_pairs[1::2, 1] = cust
    n_mem = mem_pairs.size(0)

    # E_ctx: per entity u before z, (z, u) then (u, z).
    ctx_nodes = torch.arange(z_local, dtype=torch.long, device=device)
    node_ctx_pairs = torch.empty((2 * z_local, 2), dtype=torch.long, device=device)
    node_ctx_pairs[0::2, 0] = z_local
    node_ctx_pairs[0::2, 1] = ctx_nodes
    node_ctx_pairs[1::2, 0] = ctx_nodes
    node_ctx_pairs[1::2, 1] = z_local

    # E_ctx: route-token clique, row-major (a, b) with a != b.
    if R > 1:
        route_tokens = torch.arange(route_base, route_base + R,
                                    dtype=torch.long, device=device)
        q = route_tokens.repeat_interleave(R)
        k = route_tokens.repeat(R)
        keep = q != k
        route_ctx_pairs = torch.stack((q[keep], k[keep]), dim=1)
    else:
        route_ctx_pairs = torch.empty((0, 2), dtype=torch.long, device=device)

    local_pairs = torch.cat((nn_pairs, mem_pairs, node_ctx_pairs, route_ctx_pairs), dim=0)
    M = local_pairs.size(0)

    nn_end = n_nn
    mem_end = nn_end + n_mem
    cls_t = torch.empty(M, dtype=torch.long, device=device)
    cls_t[:nn_end] = int(EdgeClass.NN)
    cls_t[nn_end:mem_end] = int(EdgeClass.MEM)
    cls_t[mem_end:] = int(EdgeClass.CTX)

    rho_t = torch.zeros(M, N_RELATIONS, device=device)
    if n_nn:
        rho_t[:nn_end, int(Relation.RT)] = 1.0
        rho_t[:nn_end, int(Relation.SR)] = 1.0
    if n_mem:
        rho_t[nn_end:mem_end, int(Relation.MEM)] = 1.0
    if mem_end < M:
        rho_t[mem_end:, int(Relation.CTX)] = 1.0

    geom_t = torch.zeros(M, cfg.edge_geom_dim, device=device)
    if n_nn:
        geom_t[:nn_end] = edge_geom(g.all_coords, g.dist, local_pairs[:nn_end, 0],
                                    local_pairs[:nn_end, 1])
    return local_pairs, cls_t, rho_t, geom_t


def collate(cfg: ArchConfig, instances: Sequence[InstanceGraph]) -> BatchedGraph:
    """Stitch per-instance graphs into one flattened :class:`BatchedGraph`.

    ``dyn_slots`` starts with the cached slots in exactly the order of
    ``static_slots`` (so ``cache_to_dyn = arange(n_static)``), followed by every
    instance's dynamic-only slots.
    """
    assert len(instances) > 0, "collate needs at least one instance"
    B = len(instances)
    n_b = tuple(g.n for g in instances)
    R_b = tuple(g.n_routes for g in instances)
    cust_prefix = (0, *accumulate(n_b))
    route_prefix = (0, *accumulate(R_b))
    layout = LayoutAuthority(B=B, n_b=n_b, R_b=R_b,
                             cust_prefix=cust_prefix, route_prefix=route_prefix)
    device = instances[0].cust_x.device

    # --- features in canonical row order ---
    dep_x = torch.cat([g.dep_x for g in instances], dim=0)            # (B, *)
    cust_x = torch.cat([g.cust_x for g in instances], dim=0)          # (C, *)
    dep_dyn = torch.stack([g.dyn_feat[0] for g in instances], dim=0)  # (B, dyn)
    cust_dyn = torch.cat([g.dyn_feat[1:] for g in instances], dim=0)  # (C, dyn)
    dyn_feat = torch.cat([dep_dyn, cust_dyn], dim=0)
    if layout.total_routes:
        route_x = torch.cat([g.route_x for g in instances], dim=0)
    else:
        route_x = torch.zeros(0, cfg.route_feat_dim, device=device)
    search_x = torch.stack([g.search_x for g in instances], dim=0)    # (B, *)

    node_batch = torch.cat(
        [torch.arange(B, device=device)]
        + [torch.full((n_b[b],), b, device=device) for b in range(B)]
    ).long()
    if layout.total_routes:
        route_batch = torch.cat(
            [torch.full((R_b[b],), b, device=device) for b in range(B)]
        ).long()
    else:
        route_batch = torch.zeros(0, dtype=torch.long, device=device)

    # --- static slots A_s (instance order; defines the cache order) ---
    sq, sk, scls, srho, sgeom = [], [], [], [], []
    # --- dynamic cached slots (SAME order; RT/SR flips applied) ---
    cq, ck, ccls, crho, cgeom = [], [], [], [], []
    # --- dynamic-only slots (appended after all cached) ---
    dq, dk, dcls, drho, dgeom = [], [], [], [], []

    for b, g in enumerate(instances):
        lu, lv = g.static_pairs[:, 0], g.static_pairs[:, 1]
        gu, gv = layout.global_rows(b, lu), layout.global_rows(b, lv)
        geom = g.static_geom

        sc = g._slot_cache
        if sc is None:
            es = g.static_pairs.size(0)
            nn_cls = torch.full((es,), int(EdgeClass.NN), dtype=torch.long, device=device)
            routed_adj, same_route = _solution_pairs(g)
            cached_rho = _cached_rho(g, routed_adj, same_route)
            local_pairs, cls_t, rho_t, geom_t = _dynamic_only_slots(cfg, g, routed_adj)
            sc = _SlotCache(nn_cls=nn_cls, cached_rho=cached_rho, dyn_local_pairs=local_pairs,
                            dyn_cls=cls_t, dyn_rho=rho_t, dyn_geom=geom_t)
            g._slot_cache = sc
            if g._slot_cache_sink is not None:
                g._slot_cache_sink(sc)

        sq.append(gu); sk.append(gv); scls.append(sc.nn_cls)
        srho.append(g.static_rho); sgeom.append(geom)

        cq.append(gu); ck.append(gv); ccls.append(sc.nn_cls)
        crho.append(sc.cached_rho); cgeom.append(geom)

        dq.append(layout.global_rows(b, sc.dyn_local_pairs[:, 0]))
        dk.append(layout.global_rows(b, sc.dyn_local_pairs[:, 1]))
        dcls.append(sc.dyn_cls); drho.append(sc.dyn_rho); dgeom.append(sc.dyn_geom)

    static_slots = EdgeSlots(
        q_idx=torch.cat(sq), k_idx=torch.cat(sk), cls=torch.cat(scls),
        rho=torch.cat(srho), geom=torch.cat(sgeom),
    )
    n_static = static_slots.n_slots

    dyn_slots = EdgeSlots(
        q_idx=torch.cat(cq + dq), k_idx=torch.cat(ck + dk), cls=torch.cat(ccls + dcls),
        rho=torch.cat(crho + drho), geom=torch.cat(cgeom + dgeom),
    )
    n_dyn = dyn_slots.n_slots
    is_cached = torch.zeros(n_dyn, dtype=torch.bool, device=device)
    is_cached[:n_static] = True
    cache_to_dyn = torch.arange(n_static, device=device)

    return BatchedGraph(
        layout=layout, dep_x=dep_x, cust_x=cust_x, dyn_feat=dyn_feat,
        route_x=route_x, search_x=search_x,
        static_slots=static_slots, dyn_slots=dyn_slots,
        n_static=n_static, is_cached=is_cached, cache_to_dyn=cache_to_dyn,
        node_batch=node_batch, route_batch=route_batch,
    )


__all__ = [
    "EntityType", "Relation", "EdgeClass", "N_RELATIONS", "DYNAMIC_RELATIONS",
    "DecodeMode", "ArchConfig", "EdgeSlots", "edge_geom",
    "InstanceGraph", "LayoutAuthority", "BatchedGraph", "collate",
]
