"""Shape/plumbing smoke test of the network and the flattened batch graph.

Builds a deliberately *ragged* batch of small CVRP instances (different customer
and route counts), collates it into one flattened graph and runs every module on
it: static stream, dynamic stack, the three destroy heads and the related head's
relatedness scorer, the repair head, the controller and the Plackett-Luce
likelihood. Checks shapes and finiteness and runs one backward pass to confirm
gradients reach the backbone; it does not test the math. Runs under pytest, or on its
own (printing one summary line)::

    python tests/test_smoke.py
"""

from __future__ import annotations

from typing import cast

import torch

from nralns.graph import ArchConfig, InstanceGraph, collate
from nralns.instance import CVRPInstance
from nralns.model import ALNSPolicy, DestroyHead, plackett_luce_log_terms

# Per-instance (n_customers, n_routes); ragged so batching is exercised.
BATCH_SPEC: list[tuple[int, int]] = [(20, 2), (20, 3), (50, 4)]


def toy_config() -> ArchConfig:
    """A small config so the test runs fast on CPU."""
    return ArchConfig(
        d=32, n_heads=4, d_e=8, ff_width=64, L_s=2, L_d=2, k=2, lap_dim=4,
    )


def build_instance(cfg: ArchConfig, n: int, n_routes: int, seed: int) -> InstanceGraph:
    """One random instance with contiguous routes and random feature fixtures."""
    torch.manual_seed(seed)
    inst = CVRPInstance.random(n, device=torch.device("cpu"))

    # split customers (local ids 1..n) into n_routes contiguous routes
    cust_ids = list(range(1, n + 1))
    chunk = -(-n // n_routes)                                  # ceil division
    routes = [grp for grp in (cust_ids[r * chunk:(r + 1) * chunk] for r in range(n_routes)) if grp]
    R = len(routes)                                           # trailing empty chunk dropped
    route_of = torch.zeros(n + 1, dtype=torch.long)
    for rid, members in enumerate(routes):
        route_of[members] = rid

    dyn_feat = torch.rand(n + 1, cfg.dyn_feat_dim)            # local order [depot, cust1..n]
    route_x = torch.rand(R, cfg.route_feat_dim)
    search_x = torch.rand(cfg.search_feat_dim)
    lap_pe = torch.rand(n + 1, cfg.lap_dim)                   # stands in for the Laplacian encoding

    return InstanceGraph.from_cvrp(
        cfg, inst, routes=routes, route_of=route_of, dyn_feat=dyn_feat,
        route_x=route_x, search_x=search_x, lap_pe=lap_pe,
    )


def smoke(cfg: ArchConfig | None = None) -> str:
    """Run every module on the ragged batch; returns (and prints) the summary line."""
    cfg = cfg or toy_config()
    instances = [build_instance(cfg, n, r, seed=s) for s, (n, r) in enumerate(BATCH_SPEC)]
    batch = collate(cfg, instances)
    L = batch.layout
    policy = ALNSPolicy(cfg)
    d = cfg.d
    B = L.B

    # --- static stream (once per instance, batched) ------------------------
    cache = policy.backbone.encode_static(batch)
    assert cache.node_state.shape == (L.total_nodes, d), cache.node_state.shape
    assert cache.edge_state.shape == (batch.n_static, cfg.d_e), cache.edge_state.shape

    # --- dynamic stack (once per iteration, batched) -----------------------
    z = policy.backbone.encode_dynamic(cache, batch)
    n_dyn = batch.dyn_slots.n_slots
    assert z.node_state.shape == (L.n_entities, d), z.node_state.shape
    assert z.edge_state.shape == (n_dyn, cfg.d_e), z.edge_state.shape
    assert z.z_index.tolist() == list(range(*L.search_rows().indices(L.n_entities)))
    assert z.batch.shape == (L.n_entities,), z.batch.shape

    z_t = z.search_tokens()                                # (B, d)
    assert z_t.shape == (B, d), z_t.shape

    def rows(b: int, local: torch.Tensor) -> torch.Tensor:
        """Z_t rows of LOCAL entity ids of graph ``b``."""
        return z.node_state[L.global_rows(b, local)]

    # --- destroy heads (flattened over all graphs) -------------------------
    destroy_logits = []
    for i, head in enumerate(policy.destroy_heads):
        logits = head(z)
        assert logits.shape == (L.total_cust,), (i, logits.shape)
        destroy_logits.append(logits)

    # related head (index 2) relatedness scoring, on graph 0's customers
    related = cast(DestroyHead, policy.destroy_heads[2])
    g0 = torch.arange(L.B, L.total_nodes)[: instances[0].n]
    D, cand = g0[:2], g0[2:]
    rel = related.relatedness(
        z.node_state[D].mean(0), z.node_state[cand], z.edge_state.new_zeros(len(cand), cfg.d_e)
    )
    assert rel.shape == (len(cand),), rel.shape

    # --- repair head (batched: per-pair context gathered by pair_batch) ----
    h_c_l, psi_l, arm_l, pair_batch_l, pooled_l = [], [], [], [], []
    for b, ig in enumerate(instances):
        route_base = ig.n + 1
        slot_pairs: list[tuple[int, int]] = []
        for members in ig.routes:
            slot_pairs.append((0, members[0]))                  # route-opening (depot) slot
            slot_pairs += list(zip(members[:-1], members[1:]))  # routed adjacencies
        a_local = torch.tensor([u for u, _ in slot_pairs])
        b_local = torch.tensor([v for _, v in slot_pairs])
        rt_local = torch.tensor([route_base + int(ig.route_of[v]) for _, v in slot_pairs])
        S = len(slot_pairs)
        psi = policy.repair_head.slot_embed(
            rows(b, a_local), rows(b, b_local),
            z.edge_state.new_zeros(S, cfg.d_e), rows(b, rt_local),
        )
        assert psi.shape == (S, d), (b, psi.shape)
        removed_local = torch.tensor([members[1] for members in ig.routes])  # one per route
        h_c_l.append(rows(b, removed_local).repeat_interleave(S, dim=0))
        psi_l.append(psi.repeat(len(removed_local), 1))
        arm_l.append(torch.full((len(removed_local) * S,), b))   # one partial arm per graph
        pair_batch_l.append(torch.full((len(removed_local) * S,), b))
        pooled_l.append(rows(b, removed_local).mean(0))           # h_U for this graph

    pair_batch = torch.cat(pair_batch_l)
    P = pair_batch.numel()
    scores = policy.repair_head(
        h_c=torch.cat(h_c_l, dim=0),
        psi_ab=torch.cat(psi_l, dim=0),
        delta=torch.rand(P, 1),
        repair_state=torch.rand(P, cfg.repair_state_dim),
        z_t=z_t,
        arm_idx=torch.cat(arm_l),
        pooled_uninserted=torch.stack(pooled_l, dim=0),        # (B, d)
        batch=pair_batch,
    )
    assert scores.shape == (P,), scores.shape

    # --- controller (batched: segment pooling per graph) -------------------
    q_values = policy.controller(z.pooled_nodes(), z.pooled_routes(), z_t)
    assert q_values.shape == (B, cfg.n_arms), q_values.shape

    # --- Plackett-Luce likelihood of a ragged removal order per graph -------
    n_b = [ig.n for ig in instances]
    q_b = [3, 4, 2]
    assert len(q_b) == B and all(q <= n for q, n in zip(q_b, n_b))
    ll_b = []
    for b in range(B):
        logits_b = destroy_logits[0][L.cust_prefix[b]:L.cust_prefix[b + 1]]
        order = torch.randperm(n_b[b])[: q_b[b]]
        terms = plackett_luce_log_terms(logits_b, order, temp=cfg.role_temps[0])
        assert terms.shape == (q_b[b],), terms.shape
        ll_b.append(terms.sum())
    ll = torch.stack(ll_b)

    # --- finiteness + single backward pass ---------------------------------
    loss = (
        torch.stack(destroy_logits).sum()
        + rel.sum()
        + scores.sum()
        + q_values.sum()
        + ll.sum()
    )
    assert torch.isfinite(loss), loss
    loss.backward()
    grads = [p.grad for p in policy.backbone.parameters() if p.grad is not None]
    assert grads, "backbone received no gradient"
    assert all(torch.isfinite(grad).all() for grad in grads), "non-finite backbone gradient"

    line = (
        f"OK (eager): B={B}, entities={L.n_entities}, custs={L.total_cust}, "
        f"static_slots={batch.n_static}, dyn_slots={n_dyn}, pairs={P}, arms={cfg.n_arms}, "
        f"loss={loss.item():.4f}"
    )
    print(line)
    return line


def test_ragged_batch_shapes_and_backward() -> None:
    line = smoke()
    # Entity and slot counts of BATCH_SPEC under toy_config(): the layout is
    # [depots | customers | route tokens | search tokens] = 3 + 90 + 9 + 3.
    assert line.startswith(
        "OK (eager): B=3, entities=105, custs=90, static_slots=412, dyn_slots=964, "
        "pairs=300, arms=27, loss="), line


if __name__ == "__main__":
    smoke()
