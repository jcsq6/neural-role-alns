"""Search loops that put classical operators in the destroy and repair slots.

Each class here is an :class:`~nralns.search.alns.ALNSInstance` with one or both halves of
the destroy/repair pair replaced, everything else (dynamic encode, arm draw, SA
acceptance, best-so-far bookkeeping, search token) unchanged, so every evaluation
cell is the same loop on the same instances and initial solutions:

* the final solver: learned intensifier and diversifier, classical Shaw removal in
  the related slot (the Shaw slot), classical repair (:class:`ClassicalSlotRelatedALNS`);
* the role swaps, one learned head beside two classical operators
  (:class:`ClassicalSlotIntRelALNS`, :class:`ClassicalSlotDivRelALNS`);
* the classical portfolio, worst / random / Shaw removal with cheapest or regret-2
  insertion (:class:`ClassicalALNS`), and the strongest classical solver, the same
  portfolio with regret-2 repair only (:class:`ClassicalRegret2ALNS`);
* the learned-repair comparison: the classical portfolio's destroy or the final
  solver's destroy with the learned repair head of Appendix C.1 (:class:`ClassicalDestroyALNS`,
  :class:`ClassicalSlotRelatedLearnedRepairALNS`).

A classical operator replaces the head of the same role: intensifier -> worst
removal, diversifier -> random removal, related -> Shaw removal. The decode-mode
component of the arm is still drawn by the selector and ignored by classical repair.
With one shared generator a classical operator consumes a different number of draws
than the decode it replaces, so later draws shift: the cells are paired complete
algorithms, not exact component substitutions.

Classical operators run on CPU copies of the instances (their per-step tensors are
tiny, so launch overhead dominates on a GPU); the learned half stays on the policy's
device.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import torch
from torch import Tensor

from ..graph import ArchConfig
from ..instance import CVRPInstance
from ..model import ALNSPolicy, SharedRepr
from ..rng import randint
from .alns import ALNSInstance, RepairWork
from .operators import ROLE_OPS, cheapest_insertion, regret2_insertion

__all__ = ["ClassicalDestroyALNS", "ClassicalRepairALNS", "ClassicalALNS",
           "ClassicalRegret2ALNS", "ClassicalSlotALNS", "ClassicalSlotRelatedALNS",
           "ClassicalSlotIntRelALNS", "ClassicalSlotDivRelALNS",
           "ClassicalSlotRelatedLearnedRepairALNS"]

def _cpu_copy(inst: CVRPInstance) -> CVRPInstance:
    """A CPU-tensor copy for the per-step classical operators (own metric cache)."""
    if inst.device.type == "cpu":
        return inst
    return CVRPInstance(depot=inst.depot.cpu(), coords=inst.coords.cpu(),
                        demand=inst.demand.cpu(), distance=inst.distance.cpu())


def _check_role_heads(cfg: ArchConfig) -> None:
    if cfg.n_destroy_heads != len(ROLE_OPS):
        raise ValueError(
            f"role-matched operator map expects {len(ROLE_OPS)} destroy heads "
            f"(got {cfg.n_destroy_heads})")


class _HybridALNS(ALNSInstance):
    """Shared scaffolding: CPU instance copies for the classical half."""

    def __init__(self, inst: list[CVRPInstance], policy: ALNSPolicy, *,
                 initial_capacity_slack: Sequence[float] | None = None):
        super().__init__(inst, policy, initial_capacity_slack=initial_capacity_slack)
        self._cpu_insts = [_cpu_copy(i) for i in inst]


class ClassicalDestroyALNS(_HybridALNS):
    """Classical portfolio destroy: every head is replaced by its role's operator.

    Repair is inherited (the learned decode) unless a subclass also replaces it.
    """

    def __init__(self, inst: list[CVRPInstance], policy: ALNSPolicy, *,
                 initial_capacity_slack: Sequence[float] | None = None):
        super().__init__(inst, policy, initial_capacity_slack=initial_capacity_slack)
        _check_role_heads(self.cfg)

    def _destroy(self, rep: SharedRepr, head: Tensor, bucket: Tensor,
                 generator: torch.Generator | None) -> list[list[int]]:
        removed_b: list[list[int]] = []
        for b, snap in enumerate(self.snaps):
            q = self.cfg.num_to_remove(snap.inst.n_nodes, int(bucket[b]))
            op = ROLE_OPS[int(head[b])]
            removed_b.append(op(self._cpu_insts[b], snap.routes, q,
                                generator=generator))
        return removed_b


class ClassicalRepairALNS(_HybridALNS):
    """Classical repair: cheapest or regret-2 insertion, drawn uniformly per rollout.

    One pool index is drawn for every rollout with a non-empty removal set, also for
    a one-operator pool, so all pools consume the repair stream identically. The
    capacity tolerance :attr:`~nralns.search.alns.ALNSInstance.capacity_slack` is
    passed to rollout ``b``'s insertion call.
    """

    _REPAIR_OPS = (cheapest_insertion, regret2_insertion)

    def _repair(self, rep: SharedRepr, partial_arm: Tensor, mode: Tensor,
                removed_b: list[list[int]], *,
                generator: torch.Generator | None, count_work: bool = False,
                ) -> tuple[list[list[list[int]] | None], list[float | None], list[RepairWork]]:
        B = len(self.snaps)
        out_routes: list[list[list[int]] | None] = [None] * B
        out_costs: list[float | None] = [None] * B
        for b, snap in enumerate(self.snaps):
            order = removed_b[b]
            if not order:
                continue
            removed = set(order)
            partial = [kept for r in snap.routes
                       if (kept := [c for c in r if c not in removed])]
            op = self._REPAIR_OPS[randint(len(self._REPAIR_OPS), generator)]
            inst_cpu = self._cpu_insts[b]
            proposal = (op(inst_cpu, partial, order) if self.capacity_slack is None
                        else op(inst_cpu, partial, order,
                                capacity_slack=self.capacity_slack[b]))
            out_routes[b] = proposal
            out_costs[b] = float(inst_cpu.solution_cost(proposal))
        return out_routes, out_costs, [None] * B


class ClassicalALNS(ClassicalDestroyALNS, ClassicalRepairALNS):
    """The classical portfolio: worst / random / Shaw removal x cheapest / regret-2
    insertion, run through the shared loop (its encode is computed and unused)."""


class ClassicalRegret2ALNS(ClassicalALNS):
    """The strongest classical solver: the classical portfolio with regret-2 repair only."""

    _REPAIR_OPS = (regret2_insertion,)


class _ClassicalSlotDestroyALNS(_HybridALNS):
    """Destroy with the heads in :attr:`CLASSICAL_SLOTS` replaced by their role's operator.

    Dispatches per rollout on the drawn head: a classical slot runs its operator on
    the same ``(head, bucket)`` arm, any other head its learned decode. Both draw on
    the step's destroy generator in rollout order. The repair half is whatever the
    concrete class composes this with.
    """

    CLASSICAL_SLOTS: ClassVar[frozenset[int]] = frozenset()

    def __init__(self, inst: list[CVRPInstance], policy: ALNSPolicy, *,
                 initial_capacity_slack: Sequence[float] | None = None):
        super().__init__(inst, policy, initial_capacity_slack=initial_capacity_slack)
        _check_role_heads(self.cfg)

    def _destroy(self, rep: SharedRepr, head: Tensor, bucket: Tensor,
                 generator: torch.Generator | None) -> list[list[int]]:
        head_logits: dict[int, Tensor] = {}
        removed_b: list[list[int]] = []
        for b, snap in enumerate(self.snaps):
            h = int(head[b])
            q = self.cfg.num_to_remove(snap.inst.n_nodes, int(bucket[b]))
            if h in self.CLASSICAL_SLOTS:
                removed_b.append(ROLE_OPS[h](self._cpu_insts[b], snap.routes, q,
                                              generator=generator))
            else:
                removed_b.append(self._learned_removal(rep, head_logits, b, h, q,
                                                       generator))
        return removed_b


class ClassicalSlotALNS(_ClassicalSlotDestroyALNS, ClassicalRepairALNS):
    """Classical-slot destroy x classical repair (cheapest / regret-2)."""


class ClassicalSlotRelatedALNS(ClassicalSlotALNS):
    """The final solver: learned intensifier and diversifier, Shaw slot, classical repair."""

    CLASSICAL_SLOTS = frozenset({2})


class ClassicalSlotIntRelALNS(ClassicalSlotALNS):
    """Worst and Shaw removal in slots 0 and 2, the learned diversifier in slot 1."""

    CLASSICAL_SLOTS = frozenset({0, 2})


class ClassicalSlotDivRelALNS(ClassicalSlotALNS):
    """Random and Shaw removal in slots 1 and 2, the learned intensifier in slot 0."""

    CLASSICAL_SLOTS = frozenset({1, 2})


class ClassicalSlotRelatedLearnedRepairALNS(_ClassicalSlotDestroyALNS):
    """The final solver's destroy (learned intensifier and diversifier, Shaw slot) x the
    learned repair decode (decode mode from the arm)."""

    CLASSICAL_SLOTS = frozenset({2})
