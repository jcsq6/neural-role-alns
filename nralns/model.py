"""The network: typed sparse-attention backbone, destroy heads, repair head.

* :class:`TypedSparseAttentionLayer`: the layer of Eqs. (5)-(7) (Section 3.2), with
  the node update of Appendix A.3.
* :class:`Backbone`: the iteration-amortized two-stream encoder (Section
  3.3): a static stream run
  once per instance and cached, and a shallow dynamic stack run every iteration,
  producing the shared representation Z_t.
* :class:`DestroyHead`: the role-specific destroy heads (Eq. (9)); index 0 is the
  intensifier, 1 the diversifier, 2 an unused related head.
* :class:`RepairHead`: the repair head of Appendix C.1 (Eq. (C.1)), used in backbone
  pretraining; the solver repairs classically.
* :func:`plackett_luce_log_terms`: the Plackett-Luce likelihood of Eq. (10).

The modules consume the flattened graph built by :mod:`.graph` and never
compute a global row or slot ordering themselves; the search loop (removal
sampling, repair decode, acceptance) lives in :mod:`.search.alns` and :mod:`.search.repair`.
A batch is one flattened graph: entity tensors are ``(N_total, *)``, slot tensors
``(E_total, *)``, and ``softmax``/``scatter`` group by the query row.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import scatter, softmax

from .graph import (
    DYNAMIC_RELATIONS,
    N_RELATIONS,
    ArchConfig,
    BatchedGraph,
    EdgeClass,
    EdgeSlots,
    EntityType,
    LayoutAuthority,
)


# ---------------------------------------------------------------------------
# Small building blocks
# ---------------------------------------------------------------------------
def mlp(in_dim: int, hidden: int, out_dim: int, *, depth: int = 2) -> nn.Sequential:
    """GELU MLP with ``depth >= 2`` linear layers (``Sequential`` indices 0, 2, ...)."""
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.GELU()]
    for _ in range(depth - 2):
        layers += [nn.Linear(hidden, hidden), nn.GELU()]
    layers += [nn.Linear(hidden, out_dim)]
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Node / edge initialization (Eqs. (2), (4))
# ---------------------------------------------------------------------------
class NodeInputEmbedding(nn.Module):
    """Eq. (2): h^(0)_u = W^in_{nu(u)} x_u + t^node_{nu(u)}.

    One input projection per entity type (CUST and DEP share a layout but not a
    projection) plus a learned type embedding.
    """

    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.ModuleDict({
            EntityType.CUST.name: nn.Linear(cfg.node_in_dim, cfg.d),
            EntityType.DEP.name: nn.Linear(cfg.node_in_dim, cfg.d),
            EntityType.ROUTE.name: nn.Linear(cfg.route_feat_dim, cfg.d),
            EntityType.SRCH.name: nn.Linear(cfg.search_feat_dim, cfg.d),
        })
        self.type_emb = nn.Embedding(len(EntityType), cfg.d)

    def forward(self, etype: EntityType, x: Tensor) -> Tensor:
        # x: (N_type, raw_dim) -> (N_type, d)
        return self.proj[etype.name](x) + self.type_emb.weight[int(etype)]


class EdgeInit(nn.Module):
    """Eq. (4): e^(0)_uv = sum_{xi in rho(u, v)} t^rel_xi + phi_NN(x^edge_uv) [NN slots].

    Also the edge handoff of Eq. (8).
    """

    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.cfg = cfg
        self.rel_emb = nn.Embedding(N_RELATIONS, cfg.d_e)  # t^rel_r
        self.phi_nn = mlp(cfg.edge_geom_dim, cfg.d_e, cfg.d_e)

    def _relation_sum(self, rho: Tensor) -> Tensor:
        # rho: (E, N_RELATIONS) multi-hot -> (E, d_e)
        return rho.to(self.rel_emb.weight.dtype) @ self.rel_emb.weight

    def forward(self, slots: EdgeSlots) -> Tensor:
        """Initial edge state of every slot (Eq. (4)): (E, d_e)."""
        e = self._relation_sum(slots.rho)
        is_nn = (slots.cls == int(EdgeClass.NN)).unsqueeze(-1)
        e = e + torch.where(is_nn, self.phi_nn(slots.geom), e.new_zeros(()))
        return e

    def dynamic_handoff(self, slots: EdgeSlots, static_state: Tensor,
                        is_cached: Tensor) -> Tensor:
        """Eq. (8): initial edge states of the dynamic stack.

        Cached A_s slots enter with their static state plus the RT/SR embeddings
        active at iteration t; dynamic-only slots start from Eq. (4).

        Args:
            slots:        the dynamic slot set A(t).
            static_state: (E, d_e) cached static edge states aligned to ``slots``
                          (zeros on dynamic-only slots).
            is_cached:    (E,) bool, True where (u, v) is in A_s.
        """
        dyn_mask = torch.zeros(N_RELATIONS, dtype=slots.rho.dtype, device=slots.rho.device)
        for r in DYNAMIC_RELATIONS:
            dyn_mask[int(r)] = 1
        active = (slots.rho * dyn_mask).to(self.rel_emb.weight.dtype)
        cached = static_state + active @ self.rel_emb.weight
        fresh = self.forward(slots)
        return torch.where(is_cached.unsqueeze(-1), cached, fresh)


# ---------------------------------------------------------------------------
# Typed sparse attention layer (Eqs. (5)-(7))
# ---------------------------------------------------------------------------
class TypedSparseAttentionLayer(MessagePassing):
    """One pre-LN typed sparse-attention layer.

    Messages flow key (source) -> query (target) and are summed at the query, so
    the neighbourhood of u is {v : (u, v) in A(t)}:

      Eq. (5)  a_uv = <W_Q h_u, W_K h_v> / sqrt(d_h) + w_b^T phi_b(e_uv)
      Eq. (6)  m_u  = sum_v softmax_v(a_uv) (W_V h_v + W_E e_uv)
      node update (Appendix A.3): h' = h + W_O [m^1; ...; m^H],
               h^(l+1) = h' + FFN(LN(h'))
      Eq. (7)  e_uv += MLP_E([h^(l+1)_u (.) h^(l+1)_v ; e_uv])

    The parameters are shared across entity types; type enters only through the
    inputs, the slot topology and the relation embeddings.
    """

    def __init__(self, cfg: ArchConfig):
        super().__init__(aggr="add", node_dim=0)
        self.cfg = cfg
        d, de, h = cfg.d, cfg.d_e, cfg.n_heads

        self.ln_attn = nn.LayerNorm(d)
        self.ln_ffn = nn.LayerNorm(d)

        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, d, bias=False)
        self.W_v = nn.Linear(d, d, bias=False)
        self.W_e = nn.Linear(de, d, bias=False)   # edge -> value injection (per head)
        self.W_o = nn.Linear(d, d)

        self.phi_b = mlp(de, de, de)                 # shared bias encoder phi_b
        self.w_b = nn.Parameter(torch.empty(h, de))  # per-head edge read-out w_b^h
        nn.init.normal_(self.w_b, std=de ** -0.5)

        self.ffn = nn.Sequential(
            nn.Linear(d, cfg.ff_width), nn.GELU(), nn.Linear(cfg.ff_width, d)
        )
        self.edge_mlp = mlp(d + de, cfg.ff_width, de)

    def forward(self, h: Tensor, slots: EdgeSlots, *,
                skip_edge_update: bool = False) -> tuple[Tensor, Tensor]:
        """(h (N, d), slots with ``state`` (E, d_e)) -> (h^(l+1), e^(l+1)).

        ``skip_edge_update`` omits Eq. (7) and returns the input edge states: the
        destroy-head blocks read node states only, and h^(l+1) does not depend on
        e^(l+1).
        """
        cfg = self.cfg
        H, dh = cfg.n_heads, cfg.d_head
        e = slots.state
        assert e is not None, "EdgeSlots.state must be initialized before attention"
        N = h.size(0)

        hn = self.ln_attn(h)
        q = self.W_q(hn).view(N, H, dh)
        k = self.W_k(hn).view(N, H, dh)
        v = self.W_v(hn).view(N, H, dh)

        # key (source) -> query (target); propagate returns (N, H, dh). The ignore
        # covers PyG's generated propagate signature.
        edge_index = torch.stack([slots.k_idx, slots.q_idx], dim=0)
        agg = self.propagate(edge_index, q=q, k=k, v=v, e=e, size=(N, N))  # type: ignore

        # node update: output projection + residual, then pre-LN feed-forward residual
        h_prime = h + self.W_o(agg.reshape(N, cfg.d))
        h_next = h_prime + self.ffn(self.ln_ffn(h_prime))

        if skip_edge_update:
            return h_next, e
        # Eq. (7): edge update from the updated endpoint states
        had = h_next[slots.q_idx] * h_next[slots.k_idx]             # (E, d)
        e_next = e + self.edge_mlp(torch.cat([had, e], dim=-1))     # (E, d_e)
        return h_next, e_next

    def message(  # ty: ignore[invalid-method-override]  # PyG inspects custom arg names per-layer
        self, q_i: Tensor, k_j: Tensor, v_j: Tensor, e: Tensor,
        index: Tensor, ptr, size_i,
    ) -> Tensor:
        # q_i: query (target) projection; k_j, v_j: key/value (source). All (E, H, dh).
        dh, H = self.cfg.d_head, self.cfg.n_heads
        # Eq. (5): scaled dot product + per-head edge bias
        dot = (q_i * k_j).sum(-1) / math.sqrt(dh)            # (E, H)
        bias = self.phi_b(e) @ self.w_b.t()                 # (E, H)
        alpha = softmax(dot + bias, index, ptr, size_i)     # softmax over N(u), per head
        # Eq. (6): value + edge injection
        e_val = self.W_e(e).view(-1, H, dh)                 # (E, H, dh)
        return alpha.unsqueeze(-1) * (v_j + e_val)          # (E, H, dh)


class Encoder(nn.Module):
    """A stack of ``n_layers`` typed sparse-attention layers (Enc_s or Enc_d)."""

    def __init__(self, cfg: ArchConfig, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList(TypedSparseAttentionLayer(cfg) for _ in range(n_layers))

    def forward(self, h: Tensor, slots: EdgeSlots) -> tuple[Tensor, Tensor]:
        e = slots.state
        assert e is not None, "EdgeSlots.state must be initialized before encoding"
        for layer in self.layers:
            slots.state = e
            h, e = layer(h, slots)
        slots.state = e
        return h, e


# ---------------------------------------------------------------------------
# Two-stream backbone
# ---------------------------------------------------------------------------
@dataclass
class StaticCache:
    """Static-stream output (X^s, E^s), computed once per instance."""

    node_state: Tensor   # (N_nodes, d) X^s, rows [depots ; customers]
    edge_state: Tensor   # (E_static, d_e) E^s, in static slot order


@dataclass
class SharedRepr:
    """Dynamic-stack output Z_t, shared by every head in the iteration.

    Flattened over the batch: ``node_state`` is ``(N_entities, d)`` in the layout of
    ``layout``, ``edge_state`` is ``(E_dyn, d_e)`` aligned with ``slots``; the B
    search tokens sit at rows ``z_index`` and ``batch`` gives each row's graph id.
    """

    node_state: Tensor   # (N_entities, d)
    edge_state: Tensor   # (E_dyn, d_e)
    slots: EdgeSlots
    z_index: Tensor      # (B,) rows of the search tokens z
    batch: Tensor        # (N_entities,) graph id of each row
    layout: LayoutAuthority
    _edge_row: dict[int, int] | None = field(default=None, init=False,
                                             compare=False, repr=False)

    @property
    def edge_stride(self) -> int:
        """Key stride: ``q_row * edge_stride + k_row`` is unique per ordered row pair."""
        return self.node_state.size(0)

    def edge_row_lookup(self) -> dict[int, int]:
        """``q_row * edge_stride + k_row -> slot index`` over A(t), built once per Z_t.

        Lets a decode read the dynamic edge state of a slot from its endpoint rows.
        """
        if self._edge_row is None:
            stride = self.node_state.size(0)
            keys = torch.add(
                self.slots.k_idx.to(dtype=torch.long),
                self.slots.q_idx.to(dtype=torch.long),
                alpha=stride,
            ).tolist()
            self._edge_row = dict(zip(keys, range(len(keys))))
        return self._edge_row

    def search_tokens(self) -> Tensor:
        """(B, d) search-token outputs z_t."""
        return self.node_state[self.z_index]

    def pooled_nodes(self) -> Tensor:
        """(B, d) per-graph segment mean over depot+customer rows."""
        L = self.layout
        rows = self.node_state[: L.total_nodes]
        return scatter(rows, self.batch[: L.total_nodes], dim=0, dim_size=L.B, reduce="mean")

    def pooled_routes(self) -> Tensor:
        """(B, d) per-graph segment mean over route-token rows (zero-route safe)."""
        L = self.layout
        sl = L.route_rows()
        return scatter(self.node_state[sl], self.batch[sl], dim=0, dim_size=L.B, reduce="mean")


class Backbone(nn.Module):
    """Iteration-amortized two-stream encoder.

    :meth:`encode_static` runs Enc_s (L_s layers) on V and A_s once per instance;
    :meth:`encode_dynamic` runs Enc_d (L_d layers) on U(t) and A(t) every iteration,
    starting from the cached static states (Section 3.3, Eq. (8)).
    The module order below fixes the parameter-initialization order.
    """

    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.cfg = cfg
        self.node_emb = NodeInputEmbedding(cfg)
        self.edge_init = EdgeInit(cfg)
        self.W_u = nn.Linear(cfg.dyn_feat_dim, cfg.d)  # projection of u_i(t)
        # learned empty-route token of the repair head's route-opening slot (Eq. (C.1))
        self.empty_route_token = nn.Parameter(torch.zeros(cfg.d))
        self.static_stream = Encoder(cfg, cfg.L_s)
        self.dynamic_stack = Encoder(cfg, cfg.L_d)

    def encode_static(self, batch: BatchedGraph) -> StaticCache:
        """Run Enc_s over V and A_s; rows are ``[depots ; customers]``."""
        h_dep = self.node_emb(EntityType.DEP, batch.dep_x)
        h_cust = self.node_emb(EntityType.CUST, batch.cust_x)
        h = torch.cat([h_dep, h_cust], dim=0)  # convention: depot rows first, then customers
        slots = batch.static_slots
        slots.state = self.edge_init(slots)
        h, e = self.static_stream(h, slots)
        return StaticCache(node_state=h, edge_state=e)

    def encode_dynamic(self, cache: StaticCache, batch: BatchedGraph) -> SharedRepr:
        """Run Enc_d for iteration t and return Z_t.

        Rows are ``[depots ; customers ; route tokens ; search tokens]``. Only the
        dynamic features, route/search features and slots of ``batch`` are read;
        its customer/depot features are not (they entered through ``cache``).
        No batch index is needed: slots never cross graphs.
        """
        L = batch.layout
        device = cache.node_state.device

        # node handoff: h_i = X^s_i + W_u u_i(t); tokens start from Eq. (2)
        h_nodes = cache.node_state + self.W_u(batch.dyn_feat)
        h_route = self.node_emb(EntityType.ROUTE, batch.route_x)
        h_srch = self.node_emb(EntityType.SRCH, batch.search_x)  # (B, d): one token per graph
        h = torch.cat([h_nodes, h_route, h_srch], dim=0)

        # the B search tokens occupy the final rows
        z_index = torch.arange(L.total_nodes + L.total_routes, L.n_entities, device=device)
        srch_batch = torch.arange(L.B, device=device)
        full_batch = torch.cat([batch.node_batch, batch.route_batch, srch_batch])

        # edge handoff (Eq. (8)): cached static edge states to their dynamic slot rows
        slots = batch.dyn_slots
        aligned = cache.edge_state.new_zeros(slots.n_slots, self.cfg.d_e)
        aligned[batch.cache_to_dyn] = cache.edge_state
        slots.state = self.edge_init.dynamic_handoff(slots, aligned, batch.is_cached)
        h, e = self.dynamic_stack(h, slots)
        return SharedRepr(node_state=h, edge_state=e, slots=slots,
                          z_index=z_index, batch=full_batch, layout=L)


# ---------------------------------------------------------------------------
# Operator heads
# ---------------------------------------------------------------------------
class DestroyHead(nn.Module):
    """Destroy head of Eq. (9): a role-specific attention block over Z_t and a
    two-layer GELU scorer giving one logit per customer.

    Roles differ only by training objective and role temperature (applied by the
    search loop). The related head (``related=True``) also carries the
    relatedness scorer ``rel_mlp``; the solver fills that slot with Shaw removal.
    """

    def __init__(self, cfg: ArchConfig, role_temp: float, related: bool = False):
        super().__init__()
        self.cfg = cfg
        self.role_temp = role_temp
        self.related = related
        self.block = TypedSparseAttentionLayer(cfg)
        self.scorer = mlp(cfg.d, cfg.d, 1)
        if related:
            # rel(D, j) = MLP([mean_{i in D} h_i (.) h_j ; max_{i in D} e_ij])
            self.rel_mlp = mlp(cfg.d + cfg.d_e, cfg.d, 1)

    def forward(self, z: SharedRepr) -> Tensor:
        """Per-customer logits l_i, (total_cust,).

        The block runs on a shallow copy of the shared slots, so the ``state`` the
        other heads read is never touched.
        """
        slots = replace(z.slots, state=z.edge_state)
        h, _ = self.block(z.node_state, slots, skip_edge_update=True)
        return self.scorer(h[z.layout.cust_rows()]).squeeze(-1)

    def relatedness(self, h_set_mean: Tensor, h_cand: Tensor, edge_max: Tensor) -> Tensor:
        """Relatedness of candidates j to the removal set D (related head only).

        Args:
            h_set_mean: (d,) or (M, d) mean embedding of D.
            h_cand:     (M, d) candidate embeddings h_j.
            edge_max:   (M, d_e) componentwise max of the edge states e_ij, i in D.
        """
        assert self.related, "relatedness() is only defined for the related head"
        feat = torch.cat([h_set_mean * h_cand, edge_max], dim=-1)
        return self.rel_mlp(feat).squeeze(-1)


class RepairHead(nn.Module):
    """Repair head of Eq. (C.1) (Appendix C.1), trained in backbone pretraining.

      psi_ab  = MLP_psi([h_a; h_b; e_ab; g_r(ab)])
      S(i,ab) = s_max * tanh(MLP_S([h_i; psi_ab; Delta(i,ab); v_t(i,ab); z_t; a_t; h_U]))

    ``s_max = cfg.score_clip`` bounds a decode step's logits to a range of
    ``2 s_max / temp``. The sequential decode (:mod:`.search.repair`) supplies the
    candidates and the refreshed state v_t; every embedding stays frozen at the
    pre-destroy encode.
    """

    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.cfg = cfg
        # a_t: embedding of the partial arm (destroy head x bucket), so one score
        # matrix serves every decode mode
        n_partial_arms = cfg.n_destroy_heads * len(cfg.destruction_buckets)
        self.arm_emb = nn.Embedding(n_partial_arms, cfg.d)
        # psi_ab inputs: h_a, h_b, e_ab, g_r(ab)
        self.mlp_psi = mlp(2 * cfg.d + cfg.d_e + cfg.d, cfg.d, cfg.d)
        # S inputs: h_i, psi_ab, Delta, v_t, z_t, a_t, h_U
        self.mlp_s = mlp(
            cfg.d + cfg.d + 1 + cfg.repair_state_dim + cfg.d + cfg.d + cfg.d,
            cfg.d, 1)

    def slot_embed(self, h_a: Tensor, h_b: Tensor, e_ab: Tensor, g_route: Tensor) -> Tensor:
        """psi_ab for a batch of insertion slots; all arguments (S, *)."""
        return self.mlp_psi(torch.cat([h_a, h_b, e_ab, g_route], dim=-1))

    def forward(self, h_c: Tensor, psi_ab: Tensor, delta: Tensor, repair_state: Tensor,
                z_t: Tensor, arm_idx: Tensor, pooled_uninserted: Tensor,
                batch: Tensor) -> Tensor:
        """Scores S of P (customer, slot) candidate pairs, (P,).

        Args:
            h_c:               (P, d) customer embeddings h_i.
            psi_ab:            (P, d) slot embeddings from :meth:`slot_embed`.
            delta:             (P, 1) exact insertion delta c_ai + c_ib - c_ab.
            repair_state:      (P, repair_state_dim) refreshed state v_t.
            z_t:               (B, d) search-token outputs, one per rollout.
            arm_idx:           (P,) partial-arm index; negative = arm dropout (zero a_t).
            pooled_uninserted: (B, d) mean embedding h_U of the not-yet-inserted customers.
            batch:             (P,) rollout of each pair; per-rollout inputs are gathered.
        """
        a_bar = self.arm_emb(arm_idx.clamp_min(0))
        a_bar = a_bar.masked_fill((arm_idx < 0).unsqueeze(-1), 0.0)
        z_rep = z_t[batch]
        u_rep = pooled_uninserted[batch]
        feat = torch.cat([h_c, psi_ab, delta, repair_state, z_rep, a_bar, u_rep], dim=-1)
        return self.cfg.score_clip * torch.tanh(self.mlp_s(feat).squeeze(-1))


# ---------------------------------------------------------------------------
# Controller and full model
# ---------------------------------------------------------------------------
# Its parameters are part of the released checkpoints; the paper's solver selects arms
# uniformly and never evaluates it.
class Controller(nn.Module):
    """Value-based selector: Q-values over the arms from pooled Z_t.

    Its parameters also fix the seeded initialization order of the policy.
    """

    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.cfg = cfg
        self.q_net = mlp(cfg.d * 3, cfg.d, cfg.n_arms, depth=3)

    def forward(self, pooled_nodes: Tensor, pooled_routes: Tensor, z_t: Tensor) -> Tensor:
        """(B, n_arms) Q-values from (B, d) pooled nodes, pooled routes and z_t."""
        return self.q_net(torch.cat([pooled_nodes, pooled_routes, z_t], dim=-1))


class ALNSPolicy(nn.Module):
    """All learned parameters: backbone, three destroy heads, repair head, controller.

    The construction order is the parameter-initialization order under a seeded
    global RNG, and the state-dict layout is that of the released checkpoints; a
    freshly seeded policy therefore reproduces the training runs' initial weights,
    including those of modules the solver never runs.
    """

    def __init__(self, cfg: ArchConfig | None = None):
        super().__init__()
        self.cfg = cfg or ArchConfig()
        self.backbone = Backbone(self.cfg)
        self.destroy_heads = nn.ModuleList(
            DestroyHead(self.cfg, role_temp=self.cfg.role_temps[i], related=(i == 2))
            for i in range(self.cfg.n_destroy_heads)
        )
        self.repair_head = RepairHead(self.cfg)
        self.controller = Controller(self.cfg)


# ---------------------------------------------------------------------------
# Plackett-Luce likelihood and segmented decode primitives
# ---------------------------------------------------------------------------
def _segment_logsumexp(x: Tensor, index: Tensor, num_segments: int) -> Tensor:
    """Per-segment log-sum-exp of ``x`` grouped by ``index``; all ``-inf`` gives ``-inf``."""
    m = scatter(x, index, dim=0, dim_size=num_segments, reduce="max")  # (num_segments,)
    m_safe = m.masked_fill(m == float("-inf"), 0.0)                    # avoid -inf - -inf
    z = scatter((x - m_safe[index]).exp(), index, dim=0, dim_size=num_segments, reduce="sum")
    return m_safe + torch.log(z)


def plackett_luce_log_terms(logits: Tensor, order: Tensor, temp: float = 1.0) -> Tensor:
    """Per-pick log-probabilities of a removal order under Eq. (10), (q,).

    Args:
        logits: (n,) one instance's customer logits l_i.
        order:  (q,) the sampled removal order, as indices into ``logits``.
        temp:   role temperature tau_role.

    Their sum is the log-likelihood of the order; each denominator runs over the
    customers not yet picked.
    """
    scaled = logits / temp
    picked = torch.zeros_like(scaled, dtype=torch.bool)
    picked = picked.index_fill(0, order, True)
    tail_lse = torch.logsumexp(scaled.masked_fill(picked, float("-inf")), dim=0)
    chosen = scaled[order]
    future_lse = torch.logcumsumexp(chosen.flip(0), dim=0).flip(0)
    denom = torch.logaddexp(future_lse, tail_lse)
    return chosen - denom


# A lockstep decode (the batched repair decode) flattens every active rollout's
# candidates into one (P,) vector with a per-candidate segment index ``seg`` (its
# rollout), then picks one winner per segment and scores its log-probability.
def segment_argmax(values: Tensor, seg: Tensor, num_segments: int) -> Tensor:
    """(num_segments,) flat index of each segment's first maximum (ties: earliest).

    Every segment must be non-empty.
    """
    seg_max = scatter(values, seg, dim=0, dim_size=num_segments, reduce="max")
    is_max = values == seg_max[seg]
    # int32: a min-scatter every backend supports; candidate counts fit easily
    ar = torch.arange(values.size(0), device=values.device, dtype=torch.int32)
    return scatter(torch.where(is_max, ar, ar.new_full(ar.shape, values.size(0))),
                   seg, dim=0, dim_size=num_segments, reduce="min").long()


def segment_select(logits: Tensor, seg: Tensor, num_segments: int, *,
                   kind: Literal["greedy", "sampling"],
                   generator: torch.Generator | None = None) -> Tensor:
    """One winner per segment: argmax (greedy) or a Gumbel-max draw from the softmax.

    The caller folds any temperature into ``logits``.
    """
    if kind == "greedy":
        sel = logits
    elif kind == "sampling":
        u = torch.rand(logits.size(0), generator=generator, device=logits.device).clamp_min(1e-12)
        sel = logits + (-torch.log(-torch.log(u)))         # Gumbel(0,1) perturbation
    else:
        raise ValueError(f"unknown repair decode kind {kind!r}")
    return segment_argmax(sel, seg, num_segments)


def segment_log_prob(logits: Tensor, winner: Tensor, seg: Tensor, num_segments: int) -> Tensor:
    """(num_segments,) log-softmax of each segment's ``winner`` under ``logits`` (the caller folds any
    temperature into ``logits``)."""
    return logits[winner] - _segment_logsumexp(logits, seg, num_segments)


__all__ = [
    "StaticCache", "SharedRepr",
    "NodeInputEmbedding", "EdgeInit", "TypedSparseAttentionLayer", "Encoder",
    "Backbone", "DestroyHead", "RepairHead", "Controller", "ALNSPolicy",
    "plackett_luce_log_terms", "mlp",
    "segment_argmax", "segment_select", "segment_log_prob",
]
