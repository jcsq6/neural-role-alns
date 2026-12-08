"""Per-role destroy-head training (Section 3.7): ``nralns train-head``.

One destroy role is trained at a time, on rewards read from the same search state,
with the shared backbone frozen at the ``--init-from`` checkpoint (only
``backbone.*`` is loaded; ``--init-owned-head`` also continues the parent's owned
head). Two roles:

* ``intensifier``: head 0 at its role temperature, on states drawn uniformly from
  the training bank.
* ``diversifier``: head 1, on a ``--plateau-frac`` mixture of plateau states (no
  best-so-far improvement in the previous ``--plateau-window`` iterations) and
  ordinary bank states. Requires ``--horizon-reward``.

The estimator (Eq. (16)) is K samples per state (one destruction bucket drawn per state
and shared by its K samples), the leave-one-out advantage A_k = r_k - mean_{j != k} r_j
and the loss -sum_k A_k log pi(full removal order a_k), averaged over the update's
states; Adam at ``--lr`` on the owned head with grad-clip ``--grad-clip``.

Rewards (all costs normalized by C_init, the trajectory's initial construction cost):

* ``--horizon-reward H``: the acceptance-aware H-step return (Eqs. (14)-(15)).
  Iteration 1 is a_k repaired by each classical repair r (cheapest insertion,
  regret-2) and accepted or rejected by the solver's SA rule at the state's own
  iteration fraction; iterations 2..H continue with the partner operators (worst /
  random / Shaw drawn uniformly x cheapest / regret-2). ``--horizon-score best``: R = 1/2 sum_r (B(s) - B_H,r)
  with B the best-so-far; ``incumbent``: R = 1/2 sum_r (C(s) - min(C_acc,r,
  window_min,r))^+ with C the working cost. One CRN key per state is shared by its
  K samples, both repair branches and a no-kick control branch (logged only), so the
  samples SA rejects are exchangeable.
* without it (intensifier only): the one-step repair reward
  g = (C(s) - 1/2 sum_r C_r(repair(s \\ a))) / C_init, the exact expectation over
  the two classical repairs.

The training bank is policy-free (classical random/worst/Shaw x cheapest/regret-2
repair, uniform arms, SA 0.02 -> 0.001 over ``--sa-horizon`` iterations) at ``--depths``;
the held-out probe bank is ``--probe-states`` independent trajectories at ``--probe-depths``.
Both ride in ``ckpt_last.pt`` with the optimizer and training-generator state, so
``--resume`` is exact. Held-out probes run at update 0, every ``--probe-every``
updates and at the end; each writes ``ckpt_update<u>.pt``, and the intensifier's
one-step probe statistic picks ``ckpt_best.pt``.

Checkpoints are full ``ALNSPolicy`` state dicts + ``ArchConfig`` (``policy`` /
``config`` keys) plus a ``stage`` block recording the trained parameters and the
parent checkpoint's SHA-256; :mod:`.assemble` builds the solver checkpoint from them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor

from ..cli import Refusal
from ..evaluation.checkpoint import CKPT_SUBDIR, checkpoints_dir, has_checkpoints
from ..evaluation.execution import (
    cpu_affinity_count,
    output_dir,
    project_root,
    sha256_file,
)
from ..graph import ArchConfig, collate
from ..instance import CVRPInstance
from ..model import ALNSPolicy, DestroyHead, SharedRepr, plackett_luce_log_terms
from ..search.alns import _sample_removal_order
from ..search.operators import CLASSICAL_DESTROY_OPS, ROLE_OPS
from ..search.state import Snapshot
from ..search.variants import _cpu_copy
from .config import _rehome_optimizer_step_counts, default_device
from .head_rollouts import (
    InstPayload,
    RecoverySpec,
    RecoveryTrace,
    StartState,
    TrajectoryState,
    WorkerPool,
    arch_config_from_dict,
    classical_orders_task,
    classical_task,
    harvest_task,
    recovery_task,
)

__all__ = ["HeadTrainingConfig", "HeadTrainer", "ProbeBank", "build_parser", "main"]

MODES = ("intensifier", "diversifier")
ROLE_HEAD = {"intensifier": 0, "diversifier": 1}
DEFAULT_STATES = {"intensifier": 24, "diversifier": 32}
# Classical destroy op -> its role-matched destroy-head index (worst -> 0, random -> 1,
# Shaw -> 2): the head a classical probe reference's kick carries in the search
# token's previous-arm channel.
CLASSICAL_OP_HEAD = {name: ROLE_OPS.index(fn) for name, fn in CLASSICAL_DESTROY_OPS.items()}
# Held-out probe: per state one bucket shared by every comparator; the head's reading
# is the mean over 8 samples at its role temperature, classical worst one fixed-seed
# draw, classical random the mean over 8 draws; all instance-paired.
PROBE_HEAD_SAMPLES = 8
PROBE_RANDOM_DRAWS = 8
VALIDITY_T = 3.0               # stratum valid iff g_worst - g_rand paired t >= 3
HEAD_TAG = {0: "int", 1: "div"}
NEWBEST_REL_TOL = 1e-9         # new best-so-far: strictly below best by > 1e-9 relative
PROBE_ENCODE_CHUNK = 64        # probe encode batch (fixed for reproducibility)
HORIZON_SCORES = ("best", "incumbent")
# The H-step continuation policy, recorded in the probe rows.
HORIZON_CONTINUATION = "classical"
HORIZON_PROBE_H = 8            # the probe also reads R_8 from the same branches
HORIZON_PROBE_SEEDS = 2        # CRN continuation seeds shared by a state's candidates
HORIZON_LIVE_T = 3.0           # H-live: two-sided |t(R_H worst - random)| >= 3
HORIZON_CELLS_KIND = "rH_cells"   # probe_cells.jsonl rows of the H-step probe
# Written to config.json / the checkpoints' stage_config only when set.
_OMIT_AT_DEFAULT = {"init_owned_head": False}
# Format id of a head-training checkpoint's ``stage`` block (released run directories
# carry it, so the recorded names keep "stage").
CKPT_FORMAT = "p2-stage-checkpoint"
CKPT_VERSION = 1


def _output_root() -> Path:
    return output_dir() / "heads"


def _derive_seed(*parts: object) -> int:
    """Stable 63-bit seed from a key tuple (sha256; never Python's salted hash).

    The leading tag namespaces the head-training seeds; it is part of every derived seed.
    """
    payload = json.dumps(["p2-stage-v1", *[str(p) for p in parts]],
                         separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _tensor_digest(sd: dict[str, Tensor]) -> str:
    """SHA-256 over a state-dict slice (sorted names + raw tensor bytes)."""
    h = hashlib.sha256()
    for name in sorted(sd):
        h.update(name.encode())
        h.update(sd[name].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _sem(xs: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    m = _mean(xs)
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return math.sqrt(var / n)


def _t_stat(diffs: list[float]) -> float | None:
    """One-sample t of ``diffs`` against 0 (paired t when diffs are paired)."""
    se = _sem(diffs)
    if se is None or se == 0.0:
        return None
    return _mean(diffs) / se


def _paired_t(a: list[float], b: list[float]) -> float | None:
    return _t_stat([x - y for x, y in zip(a, b)])


def _ranks01(vals: list[float]) -> list[float]:
    """Within-group ranks (ties averaged), scaled to [0, 1]."""
    k = len(vals)
    order = sorted(range(k), key=lambda i: vals[i])
    ranks = [0.0] * k
    i = 0
    while i < k:
        j = i
        while j + 1 < k and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for m in range(i, j + 1):
            ranks[order[m]] = avg
        i = j + 1
    return [r / max(1, k - 1) for r in ranks]


def _spearman(x: list[float], y: list[float]) -> float:
    """Spearman rho (average ranks for ties); NaN when either side is constant."""
    rx, ry = _ranks01(x), _ranks01(y)
    mx, my = _mean(rx), _mean(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx <= 0.0 or syy <= 0.0:
        return math.nan
    return sxy / math.sqrt(sxx * syy)


def _is_new_best(cost: float, best: float) -> bool:
    """Strict improvement of the best-so-far, beyond a 1e-9 relative tolerance."""
    return cost < best - NEWBEST_REL_TOL * abs(best)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class HeadTrainingConfig:
    """The scientific configuration of one head-training run (saved in ``config.json``)."""

    mode: str
    init_from: str | None = None
    seed: int = 0
    probe_seed: int = 1
    n_customers: int = 100
    updates: int = 0
    states_per_update: int | None = None
    samples: int = 8
    lr: float = 1e-4
    grad_clip: float = 1.0
    bank_trajectories: int = 0
    depths: list[int] = field(default_factory=lambda: [0, 50, 200, 500, 1000, 2000])
    plateau_window: int = 50
    probe_states: int = 256
    probe_depths: list[int] = field(default_factory=lambda: [0, 500, 2000])
    probe_every: int = 1000
    plateau_frac: float = 0.5
    sa_tau0: float = 0.02
    sa_tau_end: float = 1e-3
    sa_horizon: int = 2000
    ckpt_every: int = 200
    # None = the one-step repair reward; H >= 1 = the H-step return.
    horizon_reward: int | None = None
    horizon_score: str = "best"
    # Also load the parent's ``destroy_heads.<h>.*`` and continue training it.
    init_owned_head: bool = False

    @property
    def head(self) -> int:
        return ROLE_HEAD[self.mode]

    @property
    def n_states(self) -> int:
        return (self.states_per_update if self.states_per_update is not None
                else DEFAULT_STATES[self.mode])

    @property
    def horizon(self) -> bool:
        return self.horizon_reward is not None

    @property
    def horizon_probe_hs(self) -> list[int]:
        """The probe's H' reads: 8 (when within the window) and the run's H."""
        H = int(cast(int, self.horizon_reward))
        return sorted({h for h in (HORIZON_PROBE_H, H) if 1 <= h <= H})

    def errors(self) -> list[str]:
        e: list[str] = []
        if self.mode not in MODES:
            return [f"--mode must be one of {MODES}"]
        if self.init_from is None:
            e.append("--init-from <ckpt> is required (the frozen backbone)")
        if self.n_customers < 1:
            e.append("--n-customers must be positive")
        if self.updates < 1:
            e.append("--updates is required (>= 1)")
        if self.bank_trajectories < 1:
            e.append("--bank-trajectories is required (>= 1)")
        if self.samples < 2:
            e.append("--samples (K) must be >= 2 for the leave-one-out baseline")
        if self.n_states < 1:
            e.append("--states-per-update must be >= 1")
        if not self.depths or any(d < 0 for d in self.depths):
            e.append("--depths must be non-negative")
        if not self.probe_depths or any(d < 0 for d in self.probe_depths):
            e.append("--probe-depths must be non-negative")
        if self.probe_states < 2:
            e.append("--probe-states must be >= 2")
        if self.probe_every < 1 or self.ckpt_every < 1:
            e.append("--probe-every and --ckpt-every must be >= 1")
        if self.plateau_window < 1:
            e.append("--plateau-window must be >= 1")
        if not 0.0 <= self.plateau_frac <= 1.0:
            e.append("--plateau-frac must lie in [0, 1]")
        if self.horizon_score not in HORIZON_SCORES:
            e.append(f"--horizon-score must be one of {HORIZON_SCORES}")
        if self.horizon:
            if int(cast(int, self.horizon_reward)) < 1:
                e.append("--horizon-reward H must be >= 1")
        else:
            if self.mode == "diversifier":
                e.append("the diversifier needs --horizon-reward H")
            if self.horizon_score != "best":
                e.append("--horizon-score only applies with --horizon-reward")
        return e


def head_config_dict(sc: HeadTrainingConfig) -> dict[str, Any]:
    """``asdict(sc)`` as persisted: ``_OMIT_AT_DEFAULT`` fields only when set."""
    out = asdict(sc)
    for key, default in _OMIT_AT_DEFAULT.items():
        if out.get(key) == default:
            out.pop(key, None)
    return out


# Fields a --resume may override (runtime cadence / extension); everything else
# must match the saved config.
_RESUME_OVERRIDABLE = {"updates", "ckpt_every", "probe_every"}


@dataclass
class ProbeBank:
    """Held-out probe panel + its policy-independent reference readings.

    ``strata`` are ``probe_states`` independent classical trajectories captured at
    every probe depth, each with one bucket drawn once and shared by every
    comparator. ``classical`` (intensifier) holds the per-state one-step g of
    classical worst (``worst``: one fixed-seed draw) and random (``rand``: mean
    over 8 draws) at those buckets; ``u0_strata`` the head's update-0 reading.
    ``horizon`` (``--horizon-reward`` only) holds the H-step probe's classical
    references and the head's update-0 cells (:meth:`HeadTrainer.horizon_probe`).
    """

    probe_seed: int
    strata: list[TrajectoryState]
    strata_buckets: list[int]
    classical: dict[str, list[float]]
    u0_strata: list[float] | None = None
    horizon: dict[str, Any] | None = None


@dataclass
class HorizonReads:
    """Raw H-step branch readings of a batch of states: per state the no-kick control
    branch and, per sample, the two classical-repair branches' traces (slot 0 = the
    sample's SA-decided kick) and their kicked (proposal) costs."""

    control: list[RecoveryTrace]
    branches: list[list[tuple[RecoveryTrace, RecoveryTrace]]]
    kicked: list[list[tuple[float, float]]]


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class HeadTrainer:
    """One head-training run: banks, probes, the RLOO update loop, checkpoints."""

    def __init__(self, sc: HeadTrainingConfig, cfg: ArchConfig, policy: ALNSPolicy, *,
                 device: torch.device, pool: WorkerPool, meta: dict[str, Any]):
        self.sc = sc
        self.cfg = cfg
        self.device = device
        self.pool = pool
        self.setup_timings: dict[str, float] = {}
        self._dev_insts: dict[int, tuple[CVRPInstance, CVRPInstance]] = {}
        self._payloads: dict[int, tuple[CVRPInstance, InstPayload]] = {}
        self.policy = policy
        self.meta = meta
        self.head_idx = sc.head
        self.owned_prefixes = [f"destroy_heads.{self.head_idx}."]
        self.owned_names: list[str] = []
        params: list[torch.nn.Parameter] = []
        for name, p in policy.named_parameters():
            owned = any(name.startswith(pre) for pre in self.owned_prefixes)
            p.requires_grad_(owned)
            if owned:
                self.owned_names.append(name)
                params.append(p)
        self.params = params
        self.opt = torch.optim.Adam(params, lr=sc.lr)
        self.gen = torch.Generator().manual_seed(_derive_seed("train", sc.seed))
        self.update = 0
        self.bank: list[TrajectoryState] = []
        self.bank_special: list[int] = []      # plateau states (diversifier)
        self.probe: ProbeBank | None = None
        self.best = -math.inf
        self.best_update: int | None = None
        self._frozen_digest = self._digest_frozen()

    # -- instances / encode / sample ---------------------------------------
    def _dev_inst(self, inst: CVRPInstance) -> CVRPInstance:
        hit = self._dev_insts.get(id(inst))
        if hit is not None and hit[0] is inst:
            return hit[1]
        if self.device.type == "cpu":
            dev = _cpu_copy(inst)
        else:
            dev = CVRPInstance(depot=inst.depot.to(self.device),
                               coords=inst.coords.to(self.device),
                               demand=inst.demand.to(self.device),
                               distance=inst.distance.to(self.device))
        self._dev_insts[id(inst)] = (inst, dev)
        return dev

    def _payload(self, inst: CVRPInstance) -> InstPayload:
        hit = self._payloads.get(id(inst))
        if hit is not None and hit[0] is inst:
            return hit[1]
        payload = InstPayload.of(inst)
        self._payloads[id(inst)] = (inst, payload)
        return payload

    def _encode(self, policy: ALNSPolicy, states: list[TrajectoryState], *,
                graph_gen: torch.Generator | None) -> tuple[list[Snapshot], SharedRepr]:
        """Frozen-backbone encode of ``states`` (no autograd graph); ``graph_gen``
        draws the LapPE sign flips (None = unflipped, the deterministic probe encode)."""
        snaps = [Snapshot(policy.cfg, self._dev_inst(s.inst), [list(r) for r in s.routes])
                 for s in states]
        graphs = [snap.instance_graph(search_x=s.search_x.to(self.device),
                                      generator=graph_gen)
                  for snap, s in zip(snaps, states)]
        batch = collate(policy.cfg, graphs)
        with torch.no_grad():
            cache = policy.backbone.encode_static(batch)
            rep = policy.backbone.encode_dynamic(cache, batch)
        return snaps, rep

    def _sample_orders(self, head_idx: int, rep: SharedRepr, snaps: list[Snapshot],
                       logits: Tensor, buckets: list[list[int]],
                       gens: list[torch.Generator]) -> list[list[list[int]]]:
        """``len(buckets[b])`` Gumbel-top-q removal orders per state at the head's
        role temperature (the ``ALNSInstance._destroy`` sampler)."""
        temp = self.cfg.role_temps[head_idx]
        out: list[list[list[int]]] = []
        with torch.no_grad():
            flat = logits.detach()
            for b, snap in enumerate(snaps):
                n = snap.inst.n_nodes
                base = rep.layout.cust_prefix[b]
                logits_b = flat[base:base + n]
                out.append([_sample_removal_order(logits_b, self.cfg.num_to_remove(n, bucket),
                                                  temp, gens[b])
                            for bucket in buckets[b]])
        return out

    def _order_logps(self, rep: SharedRepr, snaps: list[Snapshot], logits: Tensor,
                     orders: list[list[list[int]]]) -> Tensor:
        """``(B, K)`` gradient-carrying log pi(full order) of every sampled order."""
        temp = self.cfg.role_temps[self.head_idx]
        rows: list[Tensor] = []
        for b, snap in enumerate(snaps):
            n = snap.inst.n_nodes
            base = rep.layout.cust_prefix[b]
            logits_b = logits[base:base + n]
            terms = [plackett_luce_log_terms(
                logits_b, torch.tensor([c - 1 for c in o], device=logits.device),
                temp=temp).sum() for o in orders[b]]
            rows.append(torch.stack(terms))
        return torch.stack(rows)

    def _head_orders(self, states: list[TrajectoryState], buckets: list[int], k: int,
                     ) -> list[list[list[int]]]:
        """``k`` orders per probe state at its bucket, each state from its own
        generator (batching-independent draws), unflipped LapPE."""
        out: list[list[list[int]]] = []
        key = ("probe-head", self.sc.probe_seed, "strata", self.head_idx)
        for lo in range(0, len(states), PROBE_ENCODE_CHUNK):
            chunk = states[lo:lo + PROBE_ENCODE_CHUNK]
            snaps, rep = self._encode(self.policy, chunk, graph_gen=None)
            with torch.no_grad():
                logits = cast(DestroyHead, self.policy.destroy_heads[self.head_idx])(rep)
            gens = [torch.Generator(device=self.device).manual_seed(
                _derive_seed(*key, lo + b)) for b in range(len(chunk))]
            out.extend(self._sample_orders(
                self.head_idx, rep, snaps, logits,
                [[bk] * k for bk in buckets[lo:lo + len(chunk)]], gens))
        return out

    # -- one-step reward ---------------------------------------------------
    def _one_step_g(self, states: list[TrajectoryState],
                    orders: list[list[list[int]]]) -> list[list[float]]:
        """g = (C(s) - mean_op C_op(repair(s \\ a))) / C_init for every order."""
        costs = self.pool.pool_repair_costs(
            [(self._payload(s.inst), s.routes, o) for s, o in zip(states, orders)])
        return [[(s.cost - sum(c) / len(c)) / s.init_cost for c in cs]
                for s, cs in zip(states, costs)]

    def _classical_tasks(self, states: list[TrajectoryState], buckets: list[int],
                         op: str, draws: int) -> list[tuple]:
        """Per probe state: ``draws`` classical ``op`` removals at its bucket from a
        fixed per-state seed (the identical draws for every reader)."""
        return [(self._payload(s.inst), s.routes, op,
                 self.cfg.num_to_remove(s.inst.n_nodes, bucket),
                 _derive_seed(self.sc.probe_seed, "classical", op, "strata", i), draws)
                for i, (s, bucket) in enumerate(zip(states, buckets))]

    def _classical_g(self, states: list[TrajectoryState], buckets: list[int],
                     op: str, draws: int = 1) -> list[float]:
        """Mean one-step g of the classical ``op`` probe removals per state."""
        tasks = self._classical_tasks(states, buckets, op, draws)
        return [_mean([(s.cost - sum(c) / len(c)) / s.init_cost for c in costs])
                for s, costs in zip(states, self.pool.map(classical_task, tasks))]

    # -- H-step reward -----------------------------------------------------
    def _horizon_spec(self, s: TrajectoryState, kick: list[int] | None, repair: int,
                      bucket: int, crn: tuple[str, int, int], kick_head: int,
                      ) -> RecoverySpec:
        """One H-iteration branch from ``s``: a kicked branch is the kick (slot 0)
        + H - 1 continuation moves; the no-kick control is H moves from slot 0 (the
        same slots, the same CRN)."""
        sc = self.sc
        H = int(cast(int, sc.horizon_reward))
        return RecoverySpec(
            payload=self._payload(s.inst), start=StartState.of(s),
            kick_order=None if kick is None else list(kick), kick_repair=repair,
            kick_bucket=bucket, moves=H if kick is None else H - 1, crn=crn,
            sa_tau0=sc.sa_tau0, sa_tau_end=sc.sa_tau_end, horizon=sc.sa_horizon,
            kick_head=kick_head)

    def _horizon_reads(self, states: list[TrajectoryState], orders: list[list[list[int]]],
                       buckets: list[int], crns: list[tuple[str, int, int]], *,
                       kick_heads: list[int], control: bool = True) -> HorizonReads:
        """Every sample's two classical-repair H-step branches (+ the state's no-kick control
        when ``control``), one CRN key and one bucket per state."""
        specs: list[RecoverySpec] = []
        for s, ks, bucket, crn, head in zip(states, orders, buckets, crns, kick_heads):
            if control:
                specs.append(self._horizon_spec(s, None, 0, bucket, crn, head))
            for order in ks:
                for r in range(2):                 # both classical repairs of the sample
                    specs.append(self._horizon_spec(s, order, r, bucket, crn, head))
        results = self.pool.map(recovery_task, [(spec, self.cfg) for spec in specs])
        reads = HorizonReads([], [], [])
        i = 0
        for ks in orders:
            if control:
                reads.control.append(results[i][1])
                i += 1
            br: list[tuple[RecoveryTrace, RecoveryTrace]] = []
            kc: list[tuple[float, float]] = []
            for _ in ks:
                a, b = results[i], results[i + 1]
                i += 2
                br.append((a[1], b[1]))
                kc.append((a[0], b[0]))
            reads.branches.append(br)
            reads.kicked.append(kc)
        return reads

    def _horizon_value(self, s: TrajectoryState, trace: RecoveryTrace, slots: int) -> float:
        """One branch's score over its first ``slots`` iterations: "best" =
        (B(s) - best-so-far) / C_init; "incumbent" = (C(s) - min working cost over
        slots 0..slots-1)^+ / C_init (slot 0 is the working cost after the kick's
        acceptance decision)."""
        if self.sc.horizon_score == "best":
            return (s.best_cost - trace.best_at(slots)) / s.init_cost
        return max(0.0, s.cost - trace.work_min(slots)) / s.init_cost

    def _horizon_rewards(self, states: list[TrajectoryState], reads: HorizonReads,
                         slots: int) -> tuple[list[list[float]], list[list[float]]]:
        """``(R, R_imm)`` per sample: the mean over the two repair branches of the score
        over ``slots`` iterations, and over the kick iteration alone."""
        R: list[list[float]] = []
        imm: list[list[float]] = []
        for s, rows in zip(states, reads.branches):
            R.append([0.5 * (self._horizon_value(s, a, slots) + self._horizon_value(s, b, slots))
                      for a, b in rows])
            imm.append([0.5 * (self._horizon_value(s, a, 1) + self._horizon_value(s, b, 1))
                        for a, b in rows])
        return R, imm

    def horizon_fields(self) -> list[str]:
        """Field order of one H-step probe cell (per state, candidate, CRN seed):
        R_H' for every probe H', R_cont,H' = R_H' - R_imm, R_imm (the kick iteration
        alone), the kick's acceptance rate over the two repair branches, and the
        candidate's one-step g."""
        hs = self.sc.horizon_probe_hs
        return [f"rH{h}" for h in hs] + [f"rcont{h}" for h in hs] + ["rimm", "accepted", "g1"]

    def _horizon_cells(self, states: list[TrajectoryState], buckets: list[int],
                       orders: list[list[list[int]]], kick_heads: list[int],
                       ) -> list[list[list[list[float]]]]:
        """H-step probe cells ``[state][candidate][seed] -> horizon_fields()``.

        Every candidate removal of state i is scored over ``HORIZON_PROBE_SEEDS`` CRN
        continuation seeds shared by all of the state's candidates (head, classical
        worst, classical random) and by every probe of the run; every H' < H is read
        from the first H' iterations of the same branches.
        """
        hs = self.sc.horizon_probe_hs
        n, R = len(states), HORIZON_PROBE_SEEDS
        rep = [s for _ in range(R) for s in states]
        crns = [(f"stage-probe-rH-strata-r{r}", i, int(self.sc.probe_seed))
                for r in range(R) for i in range(n)]
        reads = self._horizon_reads(rep, [o for _ in range(R) for o in orders],
                                    [b for _ in range(R) for b in buckets], crns,
                                    kick_heads=[h for _ in range(R) for h in kick_heads],
                                    control=False)
        out: list[list[list[list[float]]]] = []
        for i, s in enumerate(states):
            per_cand: list[list[list[float]]] = []
            for k in range(len(orders[i])):
                per_seed: list[list[float]] = []
                for r in range(R):
                    a, b = reads.branches[r * n + i][k]
                    ka, kb = reads.kicked[r * n + i][k]
                    rh = [0.5 * (self._horizon_value(s, a, h) + self._horizon_value(s, b, h))
                          for h in hs]
                    rimm = 0.5 * (self._horizon_value(s, a, 1) + self._horizon_value(s, b, 1))
                    acc = 0.5 * (float(bool(a.kick_accepted)) + float(bool(b.kick_accepted)))
                    g1 = (s.cost - sum((ka, kb)) / 2) / s.init_cost
                    per_seed.append(rh + [x - rimm for x in rh] + [rimm, acc, g1])
                per_cand.append(per_seed)
            out.append(per_cand)
        return out

    def _build_horizon_refs(self, strata: list[TrajectoryState], strata_buckets: list[int],
                            ) -> dict[str, Any]:
        """The H-step probe's policy-free references: the cells of classical worst
        (1 draw) and classical random (8 draws) at each state's shared bucket -- the
        removals the one-step references repair -- each kick carrying its
        role-matched head in the previous-arm channel."""
        sc = self.sc
        entry: dict[str, Any] = {"kind": "strata"}
        for cand, op, draws in (("worst", "worst", 1), ("rand", "random", PROBE_RANDOM_DRAWS)):
            orders = self.pool.map(classical_orders_task,
                                   self._classical_tasks(strata, strata_buckets, op, draws))
            entry[cand] = self._horizon_cells(strata, strata_buckets, orders,
                                              [CLASSICAL_OP_HEAD[op]] * len(strata))
        return {"H": int(cast(int, sc.horizon_reward)), "hs": sc.horizon_probe_hs,
                "score": sc.horizon_score, "continuation": HORIZON_CONTINUATION,
                "fields": self.horizon_fields(), "sets": {"strata": entry}, "u0": None}

    # -- banks / probe panel -----------------------------------------------
    def _harvest_classical(self, n_traj: int, depths: list[int], domain: str,
                           ) -> list[TrajectoryState]:
        sc = self.sc
        tasks = [(self.cfg, sc.n_customers, _derive_seed(domain, i), list(depths),
                  sc.sa_tau0, sc.sa_tau_end, sc.sa_horizon, sc.plateau_window, i)
                 for i in range(n_traj)]
        states: list[TrajectoryState] = []
        for chunk in self.pool.map(harvest_task, tasks):
            states.extend(chunk)
        return states

    def _build_probe(self) -> ProbeBank:
        sc = self.sc
        strata = self._harvest_classical(sc.probe_states, sc.probe_depths,
                                         f"probe:{sc.probe_seed}")
        strata_buckets = [_derive_seed(sc.probe_seed, "bucket", "strata", i)
                          % len(self.cfg.destruction_buckets) for i in range(len(strata))]
        classical: dict[str, list[float]] = {}
        if sc.mode == "intensifier":
            classical["worst"] = self._classical_g(strata, strata_buckets, "worst")
            classical["rand"] = self._classical_g(strata, strata_buckets, "random",
                                                  draws=PROBE_RANDOM_DRAWS)
        bank = ProbeBank(probe_seed=sc.probe_seed, strata=strata,
                         strata_buckets=strata_buckets, classical=classical)
        if sc.horizon:
            t0 = time.perf_counter()
            bank.horizon = self._build_horizon_refs(strata, strata_buckets)
            self.setup_timings["probe_horizon_refs"] = time.perf_counter() - t0
        return bank

    def setup_fresh(self) -> None:
        sc = self.sc
        t0 = time.perf_counter()
        self.bank = self._harvest_classical(sc.bank_trajectories, sc.depths, f"bank:{sc.seed}")
        self.setup_timings["harvest_bank"] = time.perf_counter() - t0
        print(f"bank: {len(self.bank)} states ({sc.bank_trajectories} trajectories x "
              f"depths {sorted(set(sc.depths))}) in {self.setup_timings['harvest_bank']:.1f}s")
        if sc.mode == "diversifier":
            self.bank_special = [i for i, s in enumerate(self.bank) if s.plateau]
            print(f"bank: {len(self.bank_special)}/{len(self.bank)} plateau states")
        self.probe = self._build_probe()
        print(f"probe: {len(self.probe.strata)} strata states")

    # -- bookkeeping -------------------------------------------------------
    def _digest_frozen(self) -> str:
        h = hashlib.sha256()
        for name, t in sorted(self.policy.state_dict().items()):
            if any(name.startswith(pre) for pre in self.owned_prefixes):
                continue
            h.update(name.encode())
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def assert_frozen(self) -> None:
        if self._digest_frozen() != self._frozen_digest:
            raise RuntimeError("a frozen (non-owned) parameter changed "
                               f"(owned prefixes: {self.owned_prefixes})")

    def _dev_generator(self) -> torch.Generator:
        """A device generator seeded from the (checkpointed) CPU training stream."""
        seed = int(torch.randint(0, 2 ** 62, (1,), generator=self.gen))
        return torch.Generator(device=self.device).manual_seed(seed)

    # -- probes ------------------------------------------------------------
    def probe_values(self) -> list[float]:
        """The intensifier's one-step probe reading per strata state: the mean g over
        ``PROBE_HEAD_SAMPLES`` samples (empty for the diversifier)."""
        if self.sc.mode != "intensifier":
            return []
        probe = cast(ProbeBank, self.probe)
        was_training = self.policy.training
        self.policy.eval()
        try:
            orders = self._head_orders(probe.strata, probe.strata_buckets, PROBE_HEAD_SAMPLES)
            return [_mean(row) for row in self._one_step_g(probe.strata, orders)]
        finally:
            self.policy.train(was_training)

    def probe_metrics(self, strata_g: list[float]) -> tuple[dict[str, Any], float]:
        """Per-stratum one-step metrics + the checkpoint-selection statistic.

        Per stratum ``d{depth}`` (and pooled ``all``), with ``h`` the head's tag:
        ``g_h`` (mean over 8 head samples per state), ``g_worst`` (one fixed-seed
        draw), ``g_rand`` (mean over 8 draws); ``g_h_u0`` (the head's update-0
        reading on the same states); paired t's ``t_h_vs_rand``, ``t_h_vs_worst``,
        ``t_h_vs_u0``, ``t_worst_vs_rand`` (the probe's positive control) and the
        gap fraction ``phi = (g_h - g_rand) / (g_worst - g_rand)`` of the stratum
        means. A stratum is ``valid`` iff ``t_worst_vs_rand >= 3``. The intensifier's
        selection statistic is the mean of ``g_h`` over valid strata (every stratum
        when none is valid); the diversifier has none (-inf).
        """
        probe = cast(ProbeBank, self.probe)
        h = HEAD_TAG[self.head_idx]
        m: dict[str, Any] = {}
        valid_means: list[float] = []
        if strata_g:
            groups: dict[str, list[int]] = {"all": list(range(len(probe.strata)))}
            for depth in sorted({s.depth for s in probe.strata}):
                groups[f"d{depth}"] = [i for i, s in enumerate(probe.strata)
                                       if s.depth == depth]
            for tag, idx in groups.items():
                pre = f"probe_{tag}_"
                head = [strata_g[i] for i in idx]
                worst = [probe.classical["worst"][i] for i in idx]
                rand = [probe.classical["rand"][i] for i in idx]
                m[pre + "n"] = len(idx)
                m[pre + f"g_{h}_mean"] = _mean(head)
                m[pre + f"g_{h}_sem"] = _sem(head)
                m[pre + "g_worst_mean"] = _mean(worst)
                m[pre + "g_rand_mean"] = _mean(rand)
                m[pre + f"t_{h}_vs_rand"] = _paired_t(head, rand)
                m[pre + f"t_{h}_vs_worst"] = _paired_t(head, worst)
                t_ctrl = _paired_t(worst, rand)
                m[pre + "t_worst_vs_rand"] = t_ctrl
                gap = _mean(worst) - _mean(rand)
                m[pre + "phi"] = (_mean(head) - _mean(rand)) / gap if gap != 0.0 else None
                if probe.u0_strata is not None:
                    u0 = [probe.u0_strata[i] for i in idx]
                    diff = [a - b for a, b in zip(head, u0)]
                    m[pre + f"g_{h}_u0_mean"] = _mean(u0)
                    m[pre + f"g_{h}_minus_u0_mean"] = _mean(diff)
                    m[pre + f"g_{h}_minus_u0_sem"] = _sem(diff)
                    m[pre + f"t_{h}_vs_u0"] = _t_stat(diff)
                if tag != "all":
                    valid = t_ctrl is not None and t_ctrl >= VALIDITY_T
                    m[pre + "valid"] = valid
                    if valid:
                        valid_means.append(_mean(head))
            m["probe_valid_strata"] = len(valid_means)
        if self.sc.mode == "intensifier":
            if valid_means:
                selection = _mean(valid_means)
            else:
                depths = sorted({s.depth for s in probe.strata})
                selection = _mean([_mean([strata_g[i] for i, s in enumerate(probe.strata)
                                          if s.depth == d]) for d in depths])
        else:
            selection = -math.inf
        m["selection"] = selection
        return m, selection

    def horizon_probe(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """The H-step probe: the head's cells on the probe strata -- the same K = 8
        samples per state the one-step probe reads, each scored by R_H' over the
        probe's CRN seeds -- the metrics against the classical references and the
        update-0 head reads, and the ``rH_cells`` rows for probe_cells.jsonl (the
        classical references' rows with the first, update-0 probe)."""
        probe = cast(ProbeBank, self.probe)
        hz = cast(dict[str, Any], probe.horizon)
        was_training = self.policy.training
        self.policy.eval()
        try:
            orders = self._head_orders(probe.strata, probe.strata_buckets, PROBE_HEAD_SAMPLES)
            head_cells = {"strata": self._horizon_cells(
                probe.strata, probe.strata_buckets, orders, [self.head_idx] * len(probe.strata))}
        finally:
            self.policy.train(was_training)
        first = hz["u0"] is None and self.update == 0
        if first:
            hz["u0"] = head_cells
        metrics = self._horizon_metrics(head_cells)
        cands = [("head", head_cells["strata"])]
        if first:
            cands += [(c, hz["sets"]["strata"][c]) for c in ("worst", "rand")]
        rows = [{"kind": HORIZON_CELLS_KIND, "update": self.update, "set": "strata",
                 "cand": cand, "H": hz["H"], "hs": hz["hs"], "score": hz["score"],
                 "continuation": hz["continuation"], "fields": hz["fields"],
                 "depth": [s.depth for s in probe.strata],
                 "bucket": list(probe.strata_buckets), "cells": cells}
                for cand, cells in cands]
        return metrics, rows

    def _horizon_metrics(self, head_cells: dict[str, list[list[list[list[float]]]]],
                         ) -> dict[str, Any]:
        """H-step probe fields per stratum ``d{depth}`` (+ pooled ``all``) at every
        H' in ``hs``: per-state means (over candidates x CRN seeds) of R_H' for the
        head / classical worst / random (``probe_{tag}_rH{h}_{head,worst,rand}_mean``),
        paired t's ``t_rH{h}_worst_vs_rand`` (the H-step positive control),
        ``t_rH{h}_head_vs_rand`` / ``_head_vs_worst`` / ``_head_vs_u0``, the head's
        split-half (CRN seed 0 vs 1) Spearman over its 8 samples -- ``rH{h}_defined_frac``
        (states where it is defined) and the medians ``rH{h}_rho_rep_median`` (R_H') /
        ``rH{h}_rho_cont_median`` (R_cont) over defined states -- and at H' = H the
        per-stratum flag ``probe_{tag}_rH{H}_live`` := |t(R_H worst - random)| >= 3."""
        probe = cast(ProbeBank, self.probe)
        hz = cast(dict[str, Any], probe.horizon)
        H, hs = int(hz["H"]), list(hz["hs"])
        col = {f: j for j, f in enumerate(hz["fields"])}
        u0 = hz["u0"]
        m: dict[str, Any] = {"probe_rH_H": H, "probe_rH_score": hz["score"],
                             "probe_rH_continuation": hz["continuation"]}
        live_n = 0

        def state_mean(cells: list[list[list[float]]], f: int) -> float:
            return _mean([seed[f] for cand in cells for seed in cand])

        states = probe.strata
        ref = hz["sets"]["strata"]
        groups: dict[str, list[int]] = {"all": list(range(len(states)))}
        for depth in sorted({s.depth for s in states}):
            groups[f"d{depth}"] = [i for i, s in enumerate(states) if s.depth == depth]
        head_all = head_cells["strata"]
        for tag, idx in groups.items():
            pre = f"probe_{tag}_"
            m[pre + "rH_n"] = len(idx)
            for cand, cells in (("head", head_all), ("worst", ref["worst"]),
                                ("rand", ref["rand"])):
                m[pre + f"rimm_{cand}_mean"] = _mean(
                    [state_mean(cells[i], col["rimm"]) for i in idx])
                m[pre + f"accept_frac_{cand}"] = _mean(
                    [state_mean(cells[i], col["accepted"]) for i in idx])
            for h in hs:
                f, fc = col[f"rH{h}"], col[f"rcont{h}"]
                head = [state_mean(head_all[i], f) for i in idx]
                worst = [state_mean(ref["worst"][i], f) for i in idx]
                rand = [state_mean(ref["rand"][i], f) for i in idx]
                m[pre + f"rH{h}_head_mean"] = _mean(head)
                m[pre + f"rH{h}_head_sem"] = _sem(head)
                m[pre + f"rH{h}_worst_mean"] = _mean(worst)
                m[pre + f"rH{h}_rand_mean"] = _mean(rand)
                m[pre + f"rcont{h}_head_mean"] = _mean(
                    [state_mean(head_all[i], fc) for i in idx])
                t_ctrl = _paired_t(worst, rand)
                m[pre + f"t_rH{h}_worst_vs_rand"] = t_ctrl
                m[pre + f"t_rH{h}_head_vs_rand"] = _paired_t(head, rand)
                m[pre + f"t_rH{h}_head_vs_worst"] = _paired_t(head, worst)
                if u0 is not None:
                    base = [state_mean(u0["strata"][i], f) for i in idx]
                    diff = [a - b for a, b in zip(head, base)]
                    m[pre + f"rH{h}_head_u0_mean"] = _mean(base)
                    m[pre + f"rH{h}_head_minus_u0_mean"] = _mean(diff)
                    m[pre + f"t_rH{h}_head_vs_u0"] = _t_stat(diff)
                rho_rep = [_spearman([c[0][f] for c in head_all[i]],
                                     [c[1][f] for c in head_all[i]]) for i in idx]
                rho_cont = [_spearman([c[0][fc] for c in head_all[i]],
                                      [c[1][fc] for c in head_all[i]]) for i in idx]
                rep_ok = [x for x in rho_rep if not math.isnan(x)]
                cont_ok = [x for x in rho_cont if not math.isnan(x)]
                m[pre + f"rH{h}_defined_frac"] = len(rep_ok) / max(1, len(idx))
                m[pre + f"rH{h}_rho_rep_median"] = (statistics.median(rep_ok)
                                                   if rep_ok else None)
                m[pre + f"rH{h}_rho_cont_median"] = (statistics.median(cont_ok)
                                                    if cont_ok else None)
                if tag != "all" and h == H:
                    live = t_ctrl is not None and abs(t_ctrl) >= HORIZON_LIVE_T
                    m[pre + f"rH{H}_live"] = live
                    live_n += int(live)
        m[f"probe_rH{H}_live_n"] = live_n
        return m

    # -- updates -----------------------------------------------------------
    def _draw_states(self, B: int) -> tuple[list[int], int]:
        """``round(plateau_frac * B)`` plateau states (diversifier) + the rest from
        the whole bank, uniformly with replacement."""
        frac = self.sc.plateau_frac if self.sc.mode == "diversifier" else 0.0
        n_sp = int(round(frac * B)) if frac > 0 else 0
        if n_sp and not self.bank_special:
            raise RuntimeError("the diversifier bank has no plateau states to draw from")
        idx: list[int] = []
        if n_sp:
            pick = torch.randint(len(self.bank_special), (n_sp,), generator=self.gen)
            idx.extend(self.bank_special[i] for i in pick.tolist())
        rest = torch.randint(len(self.bank), (B - n_sp,), generator=self.gen)
        idx.extend(rest.tolist())
        return idx, n_sp

    @staticmethod
    def _advantages(rewards: list[list[float]]) -> list[list[float]]:
        """Leave-one-out advantage r_k - mean_{j != k} r_j within each state."""
        out: list[list[float]] = []
        for row in rewards:
            total, K = sum(row), len(row)
            out.append([r - (total - r) / (K - 1) for r in row])
        return out

    def _backward(self, loss: Tensor) -> float:
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.sc.grad_clip)
        self.opt.step()
        return float(grad_norm)

    def step(self) -> dict[str, Any]:
        """One optimizer update; returns the stats row (timings included)."""
        sc = self.sc
        horizon = sc.horizon
        t_start = time.perf_counter()
        B, K = sc.n_states, sc.samples
        idx, n_sp = self._draw_states(B)
        states = [self.bank[i] for i in idx]
        nb = len(self.cfg.destruction_buckets)
        buckets = torch.randint(nb, (B,), generator=self.gen).tolist()
        crns: list[tuple[str, int, int]] = []
        if horizon:
            # One CRN key per state, shared by its K samples, both repair branches and
            # the control.
            crns = [("stage-train-horizon", b,
                     int(torch.randint(0, 2 ** 62, (1,), generator=self.gen)))
                    for b in range(B)]
        dev_gen = self._dev_generator()
        snaps, rep = self._encode(self.policy, states, graph_gen=self.gen)
        head = cast(DestroyHead, self.policy.destroy_heads[self.head_idx])
        logits = head(rep)
        orders = self._sample_orders(self.head_idx, rep, snaps, logits,
                                     [[bk] * K for bk in buckets], [dev_gen] * B)
        t_sample = time.perf_counter()
        extra: dict[str, Any] = {}
        if horizon:
            hreads = self._horizon_reads(states, orders, buckets, crns,
                                         kick_heads=[self.head_idx] * B)
            rewards, imm = self._horizon_rewards(states, hreads,
                                                 int(cast(int, sc.horizon_reward)))
            extra.update(self._horizon_step_stats(states, hreads, rewards, imm))
        else:
            rewards = self._one_step_g(states, orders)
        t_eval = time.perf_counter()
        adv = self._advantages(rewards)
        logp = self._order_logps(rep, snaps, logits, orders)
        adv_t = torch.tensor(adv, dtype=logp.dtype, device=logp.device)
        loss = -(adv_t * logp).sum(dim=1).mean()
        grad_norm = self._backward(loss)
        t_end = time.perf_counter()
        flat = [g for row in rewards for g in row]
        key = "rH" if horizon else "g"
        # ``"phase": "rl"`` is the step-row tag of the released stats.jsonl files.
        row = {
            "kind": "step", "update": self.update, "phase": "rl",
            "loss": float(loss.detach()), "grad_norm": grad_norm,
            f"{key}_mean": _mean(flat),
            f"{key}_best_mean": _mean([max(row) for row in rewards]),
            f"{key}_pos_frac": sum(g > 0 for g in flat) / max(1, len(flat)),
            "adv_abs_mean": _mean([abs(a) for row in adv for a in row]),
            "logp_mean": float(logp.detach().mean()),
            "special_frac": n_sp / B,
            "mean_depth": _mean([float(s.depth) for s in states]),
            "t_sampling": t_sample - t_start, "t_evaluator": t_eval - t_sample,
            "t_backward": t_end - t_eval, "t_total": t_end - t_start,
            **extra,
        }
        self.update += 1
        return row

    def _horizon_step_stats(self, states: list[TrajectoryState], reads: HorizonReads,
                            rewards: list[list[float]], imm: list[list[float]],
                            ) -> dict[str, Any]:
        """Step-row diagnostics: R_imm / R_cont means, the kick acceptance rate (over
        samples x repair branches), the new-best rate of the sample branches, the
        fraction of states with any nonzero R (overall and per bank depth) and with a
        non-constant R across the K samples (the states that carry an RLOO signal),
        and the no-kick control branch's score / new-best rate."""
        H = int(cast(int, self.sc.horizon_reward))
        flat_r = [r for row in rewards for r in row]
        flat_imm = [x for row in imm for x in row]
        branches = [t for row in reads.branches for pair in row for t in pair]
        out: dict[str, Any] = {
            "rH_H": H,
            "rH_imm_mean": _mean(flat_imm),
            "rH_cont_mean": _mean([r - x for r, x in zip(flat_r, flat_imm)]),
            "accept_frac": _mean([float(bool(t.kick_accepted)) for t in branches]),
            "rH_newbest_frac": _mean([float(_is_new_best(t.best_after, t.start_best))
                                      for t in branches]),
            "rH_nonzero_state_frac": _mean([float(any(r != 0.0 for r in row))
                                            for row in rewards]),
            "rH_varying_state_frac": _mean([float(max(row) != min(row)) for row in rewards]),
            "control_rH_mean": _mean([self._horizon_value(s, c, H)
                                      for s, c in zip(states, reads.control)]),
            "control_newbest_frac": _mean([float(_is_new_best(c.best_after, s.best_cost))
                                           for s, c in zip(states, reads.control)]),
        }
        for depth in sorted(set(self.sc.depths)):
            rows = [row for s, row in zip(states, rewards) if s.depth == depth]
            out[f"rH_nonzero_state_frac_d{depth}"] = (
                _mean([float(any(r != 0.0 for r in row)) for row in rows]) if rows else None)
        return out

    # -- checkpoints -------------------------------------------------------
    def checkpoint_block(self) -> dict[str, Any]:
        return {**self.meta, "format": CKPT_FORMAT, "version": CKPT_VERSION,
                "mode": self.sc.mode, "role": self.sc.mode, "owned_head": self.head_idx,
                "trained_prefixes": list(self.owned_prefixes),
                "trained_params": list(self.owned_names), "update": self.update,
                "frozen_sha256": self._frozen_digest}

    def policy_state(self) -> dict[str, Any]:
        # ``epoch`` repeats the update: the checkpoint readers key a policy by its epoch.
        return {"epoch": self.update, "update": self.update, "config": asdict(self.cfg),
                "policy": self.policy.state_dict(), "stage": self.checkpoint_block(),
                "stage_config": head_config_dict(self.sc)}

    def resume_state(self) -> dict[str, Any]:
        return {**self.policy_state(), "optimizer": self.opt.state_dict(),
                "train_generator_state": self.gen.get_state(), "bank": self.bank,
                "bank_special": self.bank_special, "probe": self.probe,
                "best": self.best, "best_update": self.best_update}

    def load_resume(self, state: dict[str, Any]) -> None:
        self.policy.load_state_dict(state["policy"])
        self.opt.load_state_dict(state["optimizer"])
        _rehome_optimizer_step_counts(self.opt)
        self.gen.set_state(state["train_generator_state"])
        self.update = int(state["update"])
        self.bank = state["bank"]
        self.bank_special = list(state["bank_special"])
        self.probe = state["probe"]
        self.best = float(state["best"])
        self.best_update = state.get("best_update")
        self._frozen_digest = self._digest_frozen()
        if state["stage"]["frozen_sha256"] != self._frozen_digest:
            raise RuntimeError("resumed checkpoint's frozen parameters do not match its "
                               "own frozen-parameter record")


class HeadTrainingLogger:
    """``stats.jsonl`` stream + checkpoint files under ``<run>/checkpoints``."""

    def __init__(self, out_dir: Path, *, append: bool, resume_update: int | None):
        self.out_dir = out_dir
        self.ckpt_dir = checkpoints_dir(out_dir, create=True)
        path = out_dir / "stats.jsonl"
        if append and resume_update is not None:
            # A resume re-runs every update after the checkpoint: drop the rows an
            # interrupted session wrote past it (torn lines too).
            self._prune(path, resume_update)
            self._prune(out_dir / "probe_cells.jsonl", resume_update)
        elif not append:
            (out_dir / "probe_cells.jsonl").unlink(missing_ok=True)
        self._fh = path.open("a" if append else "w")

    @staticmethod
    def _prune(path: Path, resume_update: int) -> None:
        if not path.exists():
            return
        kept: list[str] = []
        for line in path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            u = rec.get("update")
            kind = rec.get("kind", "probe")          # probe_cells rows carry no kind
            if kind == "step" and isinstance(u, int) and u >= resume_update:
                continue
            if kind in ("probe", HORIZON_CELLS_KIND) and isinstance(u, int) \
                    and u > resume_update:
                continue
            kept.append(line)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(line + "\n" for line in kept))
        tmp.replace(path)

    def retag_best(self, best_update: int | None) -> None:
        """Point ``ckpt_best.pt`` at the resumed run's best probe (a discarded
        post-checkpoint probe may have re-tagged it)."""
        if best_update is None:
            return
        src = self.ckpt_dir / f"ckpt_update{best_update}.pt"
        if src.exists():
            shutil.copy2(src, self.ckpt_dir / "ckpt_best.pt")

    def write(self, record: dict[str, Any]) -> None:
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()

    def save(self, state: dict[str, Any], name: str) -> Path:
        path = self.ckpt_dir / name
        fd, tmp = tempfile.mkstemp(dir=self.ckpt_dir, prefix=f".{name}.")
        os.close(fd)
        torch.save(state, tmp)
        os.replace(tmp, path)
        return path

    def close(self) -> None:
        self._fh.close()


def _probe_and_log(trainer: HeadTrainer, logger: HeadTrainingLogger) -> None:
    t0 = time.perf_counter()
    strata_g = trainer.probe_values()
    probe = cast(ProbeBank, trainer.probe)
    if probe.u0_strata is None and trainer.update == 0:
        probe.u0_strata = list(strata_g) if strata_g else None
    metrics, selection = trainer.probe_metrics(strata_g)
    hz_rows: list[dict[str, Any]] = []
    if trainer.sc.horizon:
        t_h = time.perf_counter()
        hz_metrics, hz_rows = trainer.horizon_probe()
        metrics = {**metrics, **hz_metrics, "t_probe_rH": time.perf_counter() - t_h}
        H = int(cast(int, trainer.sc.horizon_reward))
        live = [k[len("probe_"):-len(f"_rH{H}_live")] for k, v in hz_metrics.items()
                if k.endswith(f"_rH{H}_live") and v]
        print(f"probe rH @ update {trainer.update}: H = {H}, H-live {live or 'none'}, "
              f"head R_H (all strata) {hz_metrics.get(f'probe_all_rH{H}_head_mean', math.nan):.6f} "
              f"({metrics['t_probe_rH']:.1f}s)")
    row = {"kind": "probe", "update": trainer.update, **metrics,
           "t_probe": time.perf_counter() - t0}
    logger.write(row)
    with (logger.out_dir / "probe_cells.jsonl").open("a") as fh:
        fh.write(json.dumps({"update": trainer.update, "strata_g": strata_g}) + "\n")
        for hz_row in hz_rows:
            fh.write(json.dumps(hz_row) + "\n")
    ckpt = logger.save(trainer.policy_state(), f"ckpt_update{trainer.update}.pt")
    if selection > trainer.best:
        trainer.best = selection
        trainer.best_update = trainer.update
        shutil.copy2(ckpt, logger.ckpt_dir / "ckpt_best.pt")
    print(f"probe @ update {trainer.update}: selection {selection:.6f} "
          f"({time.perf_counter() - t0:.1f}s)")


def train_loop(trainer: HeadTrainer, logger: HeadTrainingLogger) -> None:
    """Run to ``sc.updates``, probing and checkpointing on the configured cadence."""
    sc = trainer.sc
    total = sc.updates
    probe = cast(ProbeBank, trainer.probe)
    # The diversifier has no one-step reads, so its update-0 probe is marked by the
    # H-step head cells.
    if trainer.update == 0 and probe.u0_strata is None \
            and (probe.horizon is None or probe.horizon["u0"] is None):
        _probe_and_log(trainer, logger)
        trainer.assert_frozen()
        # Re-save the probe panel now that it carries the update-0 per-state reads.
        torch.save(trainer.probe, logger.ckpt_dir / "probe_bank.pt")
        logger.save(trainer.resume_state(), "ckpt_last.pt")
    while trainer.update < total:
        row = trainer.step()
        logger.write(row)
        u = trainer.update
        if u % 50 == 0 or u == total:
            key = "rH_mean" if sc.horizon else "g_mean"
            print(f"update {u}/{total}: {key} {row[key]:.6f} "
                  f"({row['t_total']:.2f}s/update)")
        probed = u % sc.probe_every == 0 or u == total
        if probed:
            _probe_and_log(trainer, logger)
        if probed or u % sc.ckpt_every == 0 or u == total:
            trainer.assert_frozen()
            logger.save(trainer.resume_state(), "ckpt_last.pt")


def _write_summary(trainer: HeadTrainer, out_dir: Path) -> None:
    last: dict[str, Any] | None = None
    for line in (out_dir / "stats.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec.get("kind") == "probe":
            last = rec
    summary = {"mode": trainer.sc.mode, "role": trainer.sc.mode,
               "updates": trainer.update, "best_selection": trainer.best,
               "best_update": trainer.best_update, "last_probe": last}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------
def _load_ckpt(path: str | Path) -> dict[str, Any]:
    # weights_only=False: ckpt_last.pt and probe_bank.pt hold pickled training state (TrajectoryState).
    return torch.load(Path(path).expanduser(), map_location="cpu", weights_only=False)


def _resolve_ckpt_file(token: str | Path) -> Path:
    """A checkpoint file, or a run dir (-> its ``ckpt_best.pt``, else last)."""
    path = Path(token).expanduser()
    if path.is_dir():
        ckpt_dir = checkpoints_dir(path)
        for name in ("ckpt_best.pt", "ckpt_last.pt"):
            if (ckpt_dir / name).exists():
                return ckpt_dir / name
        raise Refusal(f"{path} holds no ckpt_best.pt / ckpt_last.pt")
    if not path.exists():
        raise Refusal(f"checkpoint {path} does not exist")
    return path


# ``stage``-block entries that describe the run's parent: a resume keeps the recorded ones.
_PARENT_KEYS = ("parent_ckpt", "parent_sha256", "loaded_modules", "backbone_source",
                "owned_head_source", "owned_head_sha256", "owned_head_params_sha256")


def build_trainer(sc: HeadTrainingConfig, *, device: str, eval_workers: int,
                  resume_state: dict[str, Any] | None = None) -> HeadTrainer:
    """Load the parent, seed the global RNG, build the policy, pool and trainer."""
    dev = torch.device(device)
    parent_path = _resolve_ckpt_file(cast(str, sc.init_from))
    parent = _load_ckpt(parent_path)
    meta: dict[str, Any] = {"seed": sc.seed, "parent_ckpt": str(parent_path.resolve()),
                            "parent_sha256": sha256_file(parent_path)}
    cfg = arch_config_from_dict((resume_state or parent)["config"])

    # nn.Module init draws from the global RNG: pin it so every non-loaded head
    # starts from the seed's weights.
    torch.manual_seed(sc.seed)
    torch.cuda.manual_seed_all(sc.seed)
    policy = ALNSPolicy(cfg).to(dev)
    if resume_state is None:
        prefix = "backbone."
        sub = {k[len(prefix):]: v for k, v in parent["policy"].items() if k.startswith(prefix)}
        if not sub:
            raise Refusal(f"{sc.init_from} has no backbone weights")
        policy.backbone.load_state_dict(sub, strict=True)
        meta["loaded_modules"] = ["backbone"]
        meta["backbone_source"] = meta["parent_ckpt"]
        if sc.init_owned_head:
            hprefix = f"destroy_heads.{sc.head}."
            hsub = {k[len(hprefix):]: v for k, v in parent["policy"].items()
                    if k.startswith(hprefix)}
            if not hsub:
                raise Refusal(f"{sc.init_from} has no {hprefix}* weights "
                              "(--init-owned-head)")
            policy.destroy_heads[sc.head].load_state_dict(hsub, strict=True)
            meta["loaded_modules"] = list(meta["loaded_modules"]) + [f"destroy_heads.{sc.head}"]
            meta["owned_head_source"] = meta["parent_ckpt"]
            meta["owned_head_sha256"] = meta["parent_sha256"]
            meta["owned_head_params_sha256"] = _tensor_digest(
                {k: parent["policy"][k] for k in parent["policy"] if k.startswith(hprefix)})
    else:
        for key in _PARENT_KEYS:
            if key in resume_state["stage"]:
                meta[key] = resume_state["stage"][key]

    trainer = HeadTrainer(sc, cfg, policy, device=dev, pool=WorkerPool(eval_workers),
                          meta=meta)
    if resume_state is not None:
        trainer.load_resume(resume_state)
        # The frozen backbone must still be the parent's bytes.
        current = trainer.policy.state_dict()
        bad = [k for k, v in parent["policy"].items()
               if k.startswith("backbone.") and not torch.equal(current[k].cpu(), v.cpu())]
        if bad:
            raise RuntimeError(f"resumed frozen parameters differ from the parent "
                               f"checkpoint {sc.init_from}: {bad[:3]}")
    return trainer


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="nralns train-head",
        description=(
            "Train one destroy head, the intensifier or the diversifier, on the frozen backbone of "
            "--init-from (Section 3.7). Each update draws search states from a bank of policy-free "
            "classical trajectories, samples K removal orders per state from the head (Plackett-Luce "
            "sampling at its role temperature), scores each by its reward and takes a same-state "
            "leave-one-out policy-gradient step (Eq. (16)). With --horizon-reward H the reward runs the "
            "search on for H iterations, with classical repair and the partner operators (Eqs. (14)-(15)); "
            "without it the intensifier trains on the one-step repair reward (the warm-start scheme of "
            "Table 7, whose checkpoint `nralns select-head` selects). Held-out probes run every "
            "--probe-every updates; the final scheme assembles each head's last checkpoint "
            "(ckpt_last.pt). --mode, --init-from, --updates and --bank-trajectories are required for a "
            "fresh run; `nralns reproduce training` prints the paper's commands."))
    g = p.add_argument_group("head")
    g.add_argument("--mode", choices=MODES, default=None,
                   help="the owned role: intensifier (head 0) or diversifier (head 1)")
    g.add_argument("--init-from", default=None,
                   help="checkpoint (or run directory) whose backbone is loaded and frozen (the "
                        "paper: the pretraining run's ckpt_best.pt)")
    g.add_argument("--init-owned-head", action="store_true",
                   help="also load the owned head destroy_heads.<h>.* from --init-from and "
                        "continue training it (default: a freshly seeded head)")
    g.add_argument("--seed", type=int, default=0,
                   help="seed of the head's initial weights, the training stream and the training "
                        "bank (default: %(default)s; the paper: the training run's id, 41-46)")
    g.add_argument("--probe-seed", type=int, default=1,
                   help="seed of the held-out probe bank; the same seed gives every run the same "
                        "probe states (default: %(default)s)")
    g.add_argument("--n-customers", type=int, default=100,
                   help="instance size n of the training and probe states (default: %(default)s)")

    o = p.add_argument_group("estimator / optimization")
    o.add_argument("--updates", type=int, default=0, help="optimizer updates (required)")
    o.add_argument("--states-per-update", type=int, default=None,
                   help="states per update (default: intensifier 24, diversifier 32)")
    o.add_argument("--samples", type=int, default=8,
                   help="K removal orders sampled per state (leave-one-out baseline; default: %(default)s)")
    o.add_argument("--lr", type=float, default=1e-4,
                   help="Adam learning rate of the head, constant (default: %(default)s)")
    o.add_argument("--grad-clip", type=float, default=1.0,
                   help="gradient-norm clipping threshold (default: %(default)s)")
    o.add_argument("--horizon-reward", type=int, default=None, metavar="H",
                   help="train on the acceptance-aware H-step window reward, Eq. (14) (the paper: "
                        "16; 1 in the H = 1 ablation; required for the diversifier); unset = the "
                        "one-step repair reward (intensifier only)")
    o.add_argument("--horizon-score", choices=HORIZON_SCORES, default="best",
                   help="window score of the H-step reward, Eq. (15): 'incumbent' = the lowest "
                        "incumbent cost reached in the window below the starting incumbent (the "
                        "intensifier's), 'best' = the decrease of the best-so-far cost over the "
                        "window (the diversifier's) (default: %(default)s)")

    b = p.add_argument_group("state bank / probes")
    b.add_argument("--bank-trajectories", type=int, default=0,
                   help="policy-free trajectories harvested into the training bank "
                        "(required; one state per --depths entry each)")
    b.add_argument("--depths", type=int, nargs="+", default=[0, 50, 200, 500, 1000, 2000],
                   help="search depths (iterations) at which each bank trajectory contributes a "
                        "state (default: 0 50 200 500 1000 2000)")
    b.add_argument("--plateau-window", type=int, default=50, metavar="W",
                   help="a plateau state has no new best solution in the previous W iterations "
                        "(default: %(default)s)")
    b.add_argument("--plateau-frac", type=float, default=0.5,
                   help="diversifier: share of each update's states drawn from plateau states "
                        "(default: %(default)s)")
    b.add_argument("--probe-states", type=int, default=256,
                   help="held-out probe trajectories, i.e. probe states per depth (default: %(default)s)")
    b.add_argument("--probe-depths", type=int, nargs="+", default=[0, 500, 2000],
                   help="search depths of the held-out probe states (default: 0 500 2000)")
    b.add_argument("--probe-every", type=int, default=1000,
                   help="updates between held-out probes, each saving ckpt_update<u>.pt (also at "
                        "update 0 and the end; default: %(default)s)")
    b.add_argument("--sa-tau0", type=float, default=0.02,
                   help="initial simulated-annealing temperature tau_0, Eq. (12) (default: %(default)s)")
    b.add_argument("--sa-tau-end", type=float, default=1e-3,
                   help="final simulated-annealing temperature tau_end, Eq. (12) (default: %(default)s)")
    b.add_argument("--sa-horizon", type=int, default=2000,
                   help="annealing horizon T_cool in iterations, of the bank and probe trajectories "
                        "and of every H-step window (default: %(default)s)")

    rt = p.add_argument_group("runtime")
    rt.add_argument("--device", default=default_device(),
                    help="torch device of the network (default: cuda, else mps, else cpu; the paper: cpu)")
    rt.add_argument("--eval-workers", type=int, default=None,
                    help="CPU evaluator processes (default: every CPU in this process's "
                         "affinity; 0 = in-process)")
    rt.add_argument("-o", "--out-dir", default=None,
                    help="run directory (default: a timestamped directory under ./runs/heads, where "
                         "bare names are also placed)")
    rt.add_argument("--resume", default=None,
                    help="run directory or ckpt_last.pt to continue; the bank, optimizer and generator "
                         "state are restored, so the result equals an uninterrupted run")
    rt.add_argument("--ckpt-every", type=int, default=200,
                    help="updates between ckpt_last.pt saves (also at every probe; default: %(default)s)")
    return p


def config_from_args(args: argparse.Namespace) -> HeadTrainingConfig:
    return HeadTrainingConfig(
        mode=args.mode, init_from=args.init_from, seed=args.seed,
        probe_seed=args.probe_seed, n_customers=args.n_customers, updates=args.updates,
        states_per_update=args.states_per_update, samples=args.samples, lr=args.lr,
        grad_clip=args.grad_clip, bank_trajectories=args.bank_trajectories,
        depths=list(args.depths), plateau_window=args.plateau_window,
        probe_states=args.probe_states, probe_depths=list(args.probe_depths),
        probe_every=args.probe_every, plateau_frac=args.plateau_frac, sa_tau0=args.sa_tau0,
        sa_tau_end=args.sa_tau_end, sa_horizon=args.sa_horizon, ckpt_every=args.ckpt_every,
        horizon_reward=args.horizon_reward, horizon_score=args.horizon_score,
        init_owned_head=bool(args.init_owned_head))


def _provided_dests(parser: argparse.ArgumentParser, argv: list[str]) -> set[str]:
    opt_to_dest = {opt: a.dest for a in parser._actions for opt in a.option_strings}
    return {opt_to_dest[t.split("=", 1)[0]] for t in argv
            if t.split("=", 1)[0] in opt_to_dest}


def _default_workers() -> int:
    return cpu_affinity_count() or os.cpu_count() or 1


def _resolve_run_dir(token: str | None) -> Path:
    if token is None:
        return _output_root() / time.strftime("%Y-%m-%d_%H-%M")
    path = Path(token).expanduser()
    if path.is_absolute():
        return path
    if len(path.parts) == 1:
        return _output_root() / path
    return project_root() / path


def _resume_paths(token: str) -> tuple[Path, Path]:
    """``(ckpt_last, run_dir)`` of a ``--resume`` run dir / name / checkpoint."""
    path = Path(token).expanduser()
    candidates = [path] if path.is_absolute() else [
        project_root() / path, _output_root() / path]
    for cand in candidates:
        if cand.is_dir():
            return checkpoints_dir(cand) / "ckpt_last.pt", cand
        if cand.is_file():
            run = cand.parent.parent if cand.parent.name == CKPT_SUBDIR \
                else cand.parent
            return cand, run
    raise Refusal(f"cannot resolve --resume {token}")


def _start_fresh(sc: HeadTrainingConfig, out_dir: Path, *, device: str, workers: int,
                 cli: str | None) -> tuple[HeadTrainer, HeadTrainingLogger]:
    """Build, harvest and open the logs of a fresh run in ``out_dir``.

    ``stats.jsonl`` is only created once the (long, policy-free) setup is done, so
    a run that dies mid-setup leaves no half-run behind for ``--resume``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer = build_trainer(sc, device=device, eval_workers=workers)
    # ``"phase": "stage"`` is the recorded format id of a head-training run's config.json.
    (out_dir / "config.json").write_text(json.dumps(
        {"phase": "stage", "stage_config": head_config_dict(sc),
         "arch_config": asdict(trainer.cfg), "cli": cli}, indent=2))
    try:
        trainer.setup_fresh()
    except BaseException:
        trainer.pool.close()
        raise
    torch.save(trainer.probe, checkpoints_dir(out_dir, create=True)
               / "probe_bank.pt")
    logger = HeadTrainingLogger(out_dir, append=False, resume_update=None)
    logger.write({"kind": "setup", **trainer.setup_timings,
                  "bank_states": len(trainer.bank),
                  "bank_special": len(trainer.bank_special),
                  "probe_strata": len(cast(ProbeBank, trainer.probe).strata)})
    return trainer, logger


def main(argv: list[str] | None = None) -> None:
    raw = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    args = parser.parse_args(raw)
    # The policy-free harvest is minutes of silent host work: keep redirected
    # progress lines flowing.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(line_buffering=True)
    workers = _default_workers() if args.eval_workers is None else args.eval_workers
    if args.resume is not None:
        ckpt_path, run_dir = _resume_paths(args.resume)
        saved = json.loads((run_dir / "config.json").read_text())
        sc = HeadTrainingConfig(**saved["stage_config"])
        provided = _provided_dests(parser, raw)
        cli_sc = asdict(config_from_args(args)) if args.mode is not None else {}
        for key, value in cli_sc.items():
            if key in provided and key not in _RESUME_OVERRIDABLE and value != getattr(sc, key):
                parser.error(f"--resume: --{key.replace('_', '-')} {value!r} differs from "
                             f"the saved {getattr(sc, key)!r}")
        for key in _RESUME_OVERRIDABLE:
            if key in provided:
                setattr(sc, key, getattr(args, key))
        errs = sc.errors()
        if errs:
            parser.error("; ".join(errs))
        out_dir = run_dir
        if not ckpt_path.exists():
            # Died before the first checkpoint (during setup or the update-0 probe):
            # nothing to continue -- restart the same configuration from scratch.
            print(f"warning: {ckpt_path} missing; restarting {run_dir} fresh from its "
                  "saved config")
            trainer, logger = _start_fresh(sc, out_dir, device=args.device,
                                           workers=workers, cli=saved.get("cli"))
        else:
            state = _load_ckpt(ckpt_path)
            trainer = build_trainer(sc, device=args.device, eval_workers=workers,
                                    resume_state=state)
            print(f"resumed {run_dir} at update {trainer.update}")
            (out_dir / "config.json").write_text(json.dumps(
                {**saved, "stage_config": head_config_dict(sc)}, indent=2))
            logger = HeadTrainingLogger(out_dir, append=True, resume_update=trainer.update)
            logger.retag_best(trainer.best_update)
    else:
        if args.mode is None:
            parser.error("--mode is required")
        sc = config_from_args(args)
        errs = sc.errors()
        if errs:
            parser.error("; ".join(errs))
        out_dir = _resolve_run_dir(args.out_dir)
        if (out_dir / "stats.jsonl").exists() or has_checkpoints(out_dir):
            parser.error(f"{out_dir} already holds a run; --resume it or pick a new name")
        cli = "nralns train-head " + " ".join(shlex.quote(t) for t in raw)
        trainer, logger = _start_fresh(sc, out_dir, device=args.device, workers=workers,
                                       cli=cli)
    print(f"persisting checkpoints + stats to {out_dir}")
    try:
        train_loop(trainer, logger)
    finally:
        logger.close()
        trainer.pool.close()
    _write_summary(trainer, out_dir)
    print(f"head training complete: {trainer.update} updates; best selection "
          f"{trainer.best:.6f} at update {trainer.best_update}")
