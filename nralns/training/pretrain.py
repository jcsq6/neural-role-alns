"""Backbone pretraining: backbone and repair head against hand-crafted destroy operators.

Each step draws a batch of CVRP instances, builds a nearest-neighbour solution sigma_0, encodes
it once (the repair head reads embeddings frozen at this pre-destroy encode), and destroys it
with a hand-crafted operator (worst / random / Shaw, standing in for the intensifier /
diversifier / related heads) at a sampled destruction bucket; operator and bucket form the
partial arm fed to the repair head. The same partial solution is repaired K times by sampling
decodes. Each sample's REINFORCE baseline is the mean cost of the other K-1 samples (RLOO), and
advantages are scaled by ``|D|`` times the mean edge length of sigma_0 (Eq. (C.3)) so they are comparable
across instance sizes. A cost anchor (Eq. (C.2)) regresses the scores S(c, ab) onto ``-Delta(c, ab)`` with a
weight that decays to zero: it fixes the score scale the decode temperatures are expressed in,
then leaves the policy gradient alone. Only the backbone and the repair head are trained.

Every epoch a fixed held-out panel is repaired by every ``cfg.decode_modes`` entry on fixed
removal sets (greedy is the checkpoint-selection metric) and read against exact cheapest
insertion and random repair.

``nralns pretrain`` (:func:`main`) parses its flags into a :class:`~.config.RunConfig`. A fresh
run writes to ``--out-dir`` and refuses a directory that already holds a run; ``--resume``
continues one from its saved ``config.json``, rejecting overrides that would change the resumed
session.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from pydantic import BaseModel
from torch import Tensor

from .. import rng
from ..evaluation.checkpoint import (
    PolicyHolder,
    _available_checkpoint_epochs,
    _locate_checkpoint,
    checkpoints_dir,
)
from ..graph import BatchedGraph, collate
from ..instance import CVRPInstance
from ..model import ALNSPolicy, ArchConfig, SharedRepr
from ..rng import enable_determinism
from ..search.operators import ROLE_OPS
from ..search.repair import (
    BatchedRepairDecoder,
    _repair_baseline_cost,
    _Rollout,
    build_rollout_blocks,
)
from ..search.state import Snapshot
from .config import (
    _SIZE_SPECS,
    ArchRunConfig,
    OptimizationConfig,
    RunConfig,
    SavedRunConfig,
    SizeSpec,
    TrainingConfig,
    _rehome_optimizer_step_counts,
    _resolve_output_dir,
    _resume_paths,
    _with_runtime_paths,
    config_dump,
    default_device,
    draw_size_specs,
)


def _mean(xs: list[float]) -> float:
    """Mean of a possibly-empty list (0.0 when empty)."""
    return sum(xs) / max(len(xs), 1)


# The validation panel: snapshots, their collated graph, and a fixed destroy plan and
# removal set per instance.
ValPanel = tuple[list[Snapshot], BatchedGraph, list["DestroyPlan"], list[list[int]]]


@dataclass
class DestroyPlan:
    """A hand-crafted destroy operator + destruction bucket, the pretraining stand-in
    for one selected destroy arm."""

    op: Callable               # the handcrafted removal callable
    head_id: int               # destroy-head role index
    bucket: int                # index into cfg.destruction_buckets

    @classmethod
    def sample(cls, cfg: ArchConfig, generator: torch.Generator | None) -> DestroyPlan:
        head_id = rng.randint(len(ROLE_OPS), generator)
        bucket = rng.randint(len(cfg.destruction_buckets), generator)
        return cls(op=ROLE_OPS[head_id], head_id=head_id, bucket=bucket)

    def arm_idx(self, cfg: ArchConfig) -> int:
        """Partial arm bar a_t = head identity x destruction bucket (Appendix C.1, Eq. (C.1))."""
        return cfg.partial_arm(self.head_id, self.bucket)

    def apply(self, cfg: ArchConfig, snap: Snapshot,
              generator: torch.Generator | None) -> list[int]:
        """Tear out a removal set from ``snap`` (the destroy half of the iteration)."""
        q = cfg.num_to_remove(snap.inst.n_nodes, self.bucket)
        return self.op(snap.inst, snap.routes, q, generator=generator)


def _decayed_coef(global_step: int, *, coef: float, decay_steps: float) -> float:
    """``coef * exp(-global_step / decay_steps)``: the cost-anchor weight at a step.

    The time constant is in absolute steps, independent of the run length, so the
    schedule is unchanged by a longer run or a resume, and the weight decays to zero
    rather than to a floor. ``coef = 0`` disables the anchor.
    """
    if decay_steps <= 0.0:
        return coef
    return coef * math.exp(-global_step / decay_steps)


# ---------------------------------------------------------------------------
# Run persistence: config.json, checkpoints, the stats.jsonl stream, summary.json
# ---------------------------------------------------------------------------
_SUMMARY_STEP_KEYS = ("loss", "sample_cost", "best_cost", "grad_norm", "entropy",
                      "score_spearman", "top1_cheapest_agreement", "calibration_alpha",
                      "calibration_beta", "score_delta_std_ratio", "regret_gap_corr",
                      "anchor_affine_mse")
_SUMMARY_VAL_KEYS = ("val_true_cheapest_insertion_cost", "val_random_repair_cost")


def _present(value) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def _last_value(rows: list[dict], key: str) -> float:
    return float(rows[-1][key]) if _present(rows[-1].get(key)) else math.nan


def write_pretrain_summary(stats_path: Path, summary_path: Path) -> None:
    """Distil ``stats.jsonl`` into ``summary.json``: best/last validation cost and the
    final step's training diagnostics."""
    records: list[dict] = []
    if stats_path.exists():
        for line in stats_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:            # a half-flushed trailing line
                continue
    steps = [r for r in records if r.get("kind") == "step"]
    vals = sorted((r for r in records if r.get("kind") == "val"), key=lambda r: r["epoch"])
    summary: dict = {}
    costs = [(r["val_cost"], i) for i, r in enumerate(vals) if _present(r.get("val_cost"))]
    if costs:
        best = vals[min(costs)[1]]                  # earliest epoch among equal minima
        summary["epochs"] = int(max(r["epoch"] for r in vals)) + 1
        summary["best_val_cost"] = float(best["val_cost"])
        summary["best_val_epoch"] = int(best["epoch"])
        summary["last_val_cost"] = float(vals[-1]["val_cost"])
        for key in _SUMMARY_VAL_KEYS:
            if any(_present(r.get(key)) for r in vals):
                summary[f"last_{key}"] = _last_value(vals, key)
    if steps:
        steps_per_epoch = max(r["step"] for r in steps) + 1
        steps.sort(key=lambda r: r["epoch"] * steps_per_epoch + r["step"])
        summary["total_logged_steps"] = len(steps)
        for key in _SUMMARY_STEP_KEYS:
            if any(_present(r.get(key)) for r in steps):
                summary[f"last_{key}"] = _last_value(steps, key)
    summary_path.write_text(json.dumps(summary, indent=2))


@dataclass
class RunLogger:
    """``config.json``, the ``stats.jsonl`` stream (step and validation rows), the
    checkpoints (per-epoch, last, best by validation cost) and ``summary.json``."""

    out_dir: Path
    cfg: ArchConfig
    run_config: RunConfig
    append: bool = False
    # On a resume, training re-enters at (last checkpointed epoch + 1); rows at/after it
    # are pruned from stats.jsonl before appending (see :meth:`_prune_stale_rows`).
    prune_from_epoch: int | None = None
    _best: float = field(default=math.inf, init=False)

    def __post_init__(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "config.json").write_text(
            json.dumps(config_dump(self.run_config), indent=2))
        if self.append and self.prune_from_epoch is not None:
            self._prune_stale_rows(self.prune_from_epoch)
        if self.append:
            self._restore_best_state()
        mode = "a" if self.append else "w"
        self._stats = (self.out_dir / "stats.jsonl").open(mode)

    def _restore_best_state(self) -> None:
        """Rebuild best-checkpoint tracking from the surviving stats rows on a resume.

        Without this ``_best`` restarts at +inf and the first post-resume epoch would
        overwrite ``ckpt_best.pt`` even when an earlier epoch was better. Only epochs that
        still have a checkpoint are eligible; a ``ckpt_best.pt`` naming another epoch than
        the best surviving row is re-copied from that epoch's checkpoint.
        """
        stats_path = self.out_dir / "stats.jsonl"
        if not stats_path.exists():
            return
        eligible = set(_available_checkpoint_epochs(self.out_dir))
        best_epoch: int | None = None
        for line in stats_path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("kind") != "val":
                continue
            epoch, cost = rec.get("epoch"), rec.get("val_cost")
            if not isinstance(epoch, int) or epoch < 0 or epoch not in eligible:
                continue
            if isinstance(cost, (int, float)) and float(cost) < self._best:
                self._best = float(cost)
                best_epoch = epoch
        if best_epoch is None:
            return
        print(f"resume: best checkpointed epoch so far is {best_epoch} "
              f"(val_cost {self._best:.6f})")
        best_path = checkpoints_dir(self.out_dir, create=True) / "ckpt_best.pt"
        tagged: int | None = None
        if best_path.exists():
            try:
                tagged = int(torch.load(best_path, map_location="cpu",
                                        weights_only=True)["epoch"])
            except Exception as exc:      # unreadable/foreign file: repair it below
                print(f"warning: could not read ckpt_best.pt's epoch: {exc}")
        if tagged == best_epoch:
            return
        shutil.copy2(_locate_checkpoint(self.out_dir, best_epoch), best_path)
        was = f"was epoch {tagged}" if tagged is not None else "was missing/unreadable"
        print(f"re-tagged ckpt_best.pt to epoch {best_epoch} ({was})")

    def _prune_stale_rows(self, start_epoch: int) -> None:
        """Drop stats rows an interrupted run left at/after the resume epoch.

        Checkpoints are saved at epoch boundaries, so a resume re-runs ``start_epoch``
        onward and any row at or past it would be duplicated. Undecodable lines (a torn
        tail) are dropped too. The rewrite goes through a temp file and an atomic replace.
        """
        path = self.out_dir / "stats.jsonl"
        if not path.exists():
            return
        kept: list[str] = []
        dropped = 0
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                epoch = record.get("epoch")
            except json.JSONDecodeError:
                dropped += 1
                continue
            if isinstance(epoch, (int, float)) and epoch >= start_epoch:
                dropped += 1
                continue
            kept.append(line)
        if not dropped:
            return
        tmp = path.with_name("stats.jsonl.tmp")
        tmp.write_text("".join(line + "\n" for line in kept))
        tmp.replace(path)
        print(f"pruned {dropped} stale stats row(s) at/after resume epoch {start_epoch}")

    def _write(self, record: dict) -> None:
        self._stats.write(json.dumps(record) + "\n")
        self._stats.flush()

    def log_step(self, epoch: int, step: int, loss: float,
                 sample_costs: list[float], best_costs: list[float],
                 metrics: dict[str, float] | None = None) -> None:
        if not sample_costs:                       # skip steps where nothing was removed
            return
        record = {
            "kind": "step", "epoch": epoch, "step": step, "loss": loss,
            "sample_cost": sum(sample_costs) / len(sample_costs),
            "best_cost": sum(best_costs) / len(best_costs),
        }
        record.update(metrics or {})               # gap, entropy, probabilities, deltas, ...
        self._write(record)

    def log_epoch(self, epoch: int, val_cost: float,
                  metrics: dict[str, float] | None = None) -> None:
        record = {"kind": "val", "epoch": epoch, "val_cost": val_cost}
        record.update(metrics or {})
        self._write(record)

    def save_checkpoint(self, policy: ALNSPolicy, opt: torch.optim.Optimizer,
                        epoch: int, val_cost: float) -> None:
        """Write the epoch/last checkpoints, and ``ckpt_best.pt`` when ``val_cost`` is the
        best so far."""
        state = {
            "epoch": epoch,
            "config": asdict(self.cfg),
            "run_config": config_dump(self.run_config, with_cli=False),
            "policy": policy.state_dict(),
            "optimizer": opt.state_dict(),
        }
        ckpt_dir = checkpoints_dir(self.out_dir, create=True)
        torch.save(state, ckpt_dir / f"ckpt_epoch{epoch}.pt")
        torch.save(state, ckpt_dir / "ckpt_last.pt")
        if val_cost < self._best:
            self._best = val_cost
            torch.save(state, ckpt_dir / "ckpt_best.pt")

    def write_summary(self) -> None:
        write_pretrain_summary(self.out_dir / "stats.jsonl", self.out_dir / "summary.json")

    def close(self) -> None:
        self._stats.close()
        self.write_summary()


# ---------------------------------------------------------------------------
# Backbone pretraining
# ---------------------------------------------------------------------------
class Pretrainer(PolicyHolder):
    """Trains the backbone and the repair head of a freshly initialised policy."""

    # -- batch / encode helpers ----------------------------------------------
    def _random_instance(self, n_nodes: int, capacity: float | None,
                         generator: torch.Generator) -> CVRPInstance:
        return CVRPInstance.random(n_nodes, self.device, capacity=capacity,
                                   generator=generator)

    def _make_batch(self, specs, generator) -> tuple[list[Snapshot], BatchedGraph]:
        snaps = [Snapshot.initial(self.cfg, self._random_instance(n, cap, generator))
                 for n, cap in specs]
        batch = collate(self.cfg, [s.instance_graph(generator=generator) for s in snaps])
        return snaps, batch

    def _encode(self, model: ALNSPolicy, batch) -> SharedRepr:
        cache = model.backbone.encode_static(batch)
        return model.backbone.encode_dynamic(cache, batch)

    def _rollout_group(self, snaps: list[Snapshot], removed_b: list[list[int]], plans: list[DestroyPlan], z_train: SharedRepr, *,
                       n_samples: int, sample_temp: float, arm_dropout: float, anchor_lambda: float, generator: torch.Generator) -> tuple[Tensor, list[float], list[float], dict[str, int | float]]:
        """RLOO policy-gradient loss plus the decayed cost anchor over the batch.

        Each destroyed instance gets ``n_samples`` (K) sampling repairs; sample i's
        baseline is the mean cost of the other K-1 (unbiased), and the advantage is
        scaled by ``|D|`` times the mean edge length of sigma_0 instead of a per-group
        std, which would bias the estimator. The per-instance loss is
        ``pg_loss + anchor_lambda * anchor``; all K x B rollouts decode in one lockstep
        group.

        Returns ``(loss, mean_costs, best_costs, metrics)``: per-instance mean and min
        cost over the K samples, and the pooled decode diagnostics plus ``gap`` (mean
        ``(mean_k - min_k) / min_k``), ``anchor_mse`` (undecayed), ``pg_loss`` and
        ``n_decisions``.
        """
        # The K sampling repairs of an instance occupy a contiguous block of rollout rows.
        dec = BatchedRepairDecoder(self.policy, z_train)

        def entries():
            for b, snap in enumerate(snaps):
                removed = removed_b[b]
                if not removed:
                    continue
                arm = plans[b].arm_idx(self.cfg)
                if arm_dropout > 0.0 and rng.rand(generator) < arm_dropout:
                    arm = -1
                yield b, snap, arm, removed

        rollouts, blocks = build_rollout_blocks(entries(), n_samples)

        if not rollouts:                                  # nothing removed this step
            zero = self.policy.repair_head.arm_emb.weight.new_zeros(())
            return zero, [], [], {"gap": 0.0, "anchor_mse": 0.0,
                                  "pg_loss": 0.0, "n_decisions": 0,
                                  "score_spearman": 0.0,
                                  "top1_cheapest_agreement": 0.0,
                                  "calibration_alpha": 0.0,
                                  "calibration_beta": 0.0,
                                  "score_delta_std_ratio": 0.0,
                                  "regret_gap_corr": 0.0,
                                  "anchor_affine_mse": 0.0}

        costs, log_prob, anchor, metrics, n_decisions = dec.rollout_group(
            rollouts, kind="sampling", temp=sample_temp, generator=generator)
        costs_all = torch.tensor(costs, device=self.device)               # (R,)

        loss = self.policy.repair_head.arm_emb.weight.new_zeros(())
        mean_costs, best_costs, gaps, anchor_mses, pg_terms = [], [], [], [], []
        for b, rows in blocks:
            idx = torch.tensor(rows, device=self.device)
            snap = snaps[b]
            q_size = len(removed_b[b])                   # |D| repair decisions per rollout
            inv_q = 1.0 / q_size
            costs_t = costs_all[idx]                                       # (K,)
            loo = (costs_t.sum() - costs_t) / (n_samples - 1)             # leave-one-out baseline
            adv = loo - costs_t                                           # >0 when a sample beats its peers
            mean_edge = snap.sigma0_mean_edge          # set: pretraining states are Snapshot.initial
            assert mean_edge is not None
            adv = adv / (q_size * mean_edge + 1e-8)                       # fixed instance scale
            pg_loss = -(adv * (log_prob[idx] * inv_q)).mean()            # REINFORCE leave-one-out (RLOO) baseline
            anchor_term = anchor[idx].mean()                             # cost anchor over the K repairs
            loss += pg_loss + anchor_lambda * anchor_term          # REINFORCE + decayed cost anchor
            mean_costs.append(float(costs_t.mean()))
            best_costs.append(float(costs_t.min()))
            gaps.append((float(costs_t.mean()) - float(costs_t.min())) / max(float(costs_t.min()), 1e-9))
            anchor_mses.append(float(anchor_term.detach()))
            pg_terms.append(float(pg_loss.detach()))
        # Split the scalar loss into its two reported parts: the REINFORCE term and
        # the (undecayed) cost-anchor MSE, so the curves show how each side moves.
        metrics["gap"] = sum(gaps) / max(len(gaps), 1)
        metrics["anchor_mse"] = sum(anchor_mses) / max(len(anchor_mses), 1)
        metrics["pg_loss"] = sum(pg_terms) / max(len(pg_terms), 1)
        metrics["n_decisions"] = n_decisions               # repair insertions this step (K x B x |D|)
        return loss / max(len(blocks), 1), mean_costs, best_costs, metrics

    def _train_step(self, opt: torch.optim.Optimizer, params: list[torch.nn.Parameter], *,
                    samples: list, batch_size: int, n_samples: int,
                    sample_temp: float, grad_clip: float, arm_dropout: float,
                    anchor_lambda: float, generator: torch.Generator,
                    ) -> tuple[float, list[float], list[float], dict[str, int | float]]:
        """One pretraining optimization step.

        Draws a batch, destroys each instance with a sampled hand-crafted plan, encodes
        once, decodes K sampling repairs per destroyed instance and takes a clipped Adam
        step on the RLOO + cost-anchor loss. Returns ``(loss, mean_costs, best_costs,
        metrics)``; ``metrics`` adds the pre-clip ``grad_norm``, ``step_time`` and
        ``decisions_per_sec``.
        """
        t0 = time.perf_counter()
        specs = draw_size_specs(samples, batch_size, generator)
        snaps, batch = self._make_batch(specs, generator)
        plans = [DestroyPlan.sample(self.cfg, generator) for _ in snaps]
        removed_b = [plan.apply(self.cfg, snap, generator) for snap, plan in zip(snaps, plans)]

        z_train = self._encode(self.policy, batch)
        loss, mean_costs, best_costs, metrics = self._rollout_group(
            snaps, removed_b, plans, z_train, n_samples=n_samples,
            sample_temp=sample_temp, arm_dropout=arm_dropout,
            anchor_lambda=anchor_lambda, generator=generator)

        opt.zero_grad()
        loss.backward()
        # clip_grad_norm_ returns the total norm before clipping.
        grad_norm = torch.nn.utils.clip_grad_norm_(params, grad_clip)
        opt.step()

        step_time = time.perf_counter() - t0
        n_decisions = int(metrics.get("n_decisions", 0))
        metrics["grad_norm"] = float(grad_norm)
        metrics["step_time"] = step_time
        metrics["decisions_per_sec"] = n_decisions / step_time if step_time > 0 else 0.0
        return float(loss.detach()), mean_costs, best_costs, metrics

    def _resume(self, ckpt_path: Path, opt: torch.optim.Optimizer) -> int:
        """Restore the policy and the optimizer from a checkpoint; returns its epoch."""
        state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(state["policy"])
        opt.load_state_dict(state["optimizer"])
        _rehome_optimizer_step_counts(opt)
        return int(state["epoch"])

    def train(self, run_config: RunConfig) -> None:
        """Run the pretraining schedule described in ``run_config``.

        Only the backbone and the repair head are in the optimizer; every other module
        (the destroy heads included) keeps its initial weights.
        """
        training = run_config.training
        optimization = run_config.optimization
        runtime = run_config.runtime

        if training.n_samples < 2:
            raise ValueError(
                f"n_samples must be >= 2 for a leave-one-out baseline (got {training.n_samples})"
            )
        params = list(self.policy.backbone.parameters()) + list(self.policy.repair_head.parameters())
        opt = torch.optim.Adam(params, lr=optimization.lr)
        gen = torch.Generator(device=self.device).manual_seed(training.seed)
        resume_path = _resume_paths(runtime.resume)[0] if runtime.resume is not None else None
        out_dir_path = _resolve_output_dir(runtime.out_dir)
        start_epoch = self._resume(resume_path, opt) + 1 if resume_path is not None else 0
        if resume_path is not None:
            # The checkpoint restored its param-group lr; re-apply the configured one so a
            # resume-time ``--lr`` override takes effect.
            for group in opt.param_groups:
                group["lr"] = optimization.lr

        val_seed = training.val_seed
        assert val_seed is not None                  # filled by TrainingConfig._fill_val_seed
        val = self._build_validation(training.samples, training.val_size, val_seed)
        run_config = _with_runtime_paths(run_config, out_dir_path, resume_path)
        logger = RunLogger(
            out_dir_path, self.cfg, run_config=run_config, append=resume_path is not None,
            prune_from_epoch=start_epoch if resume_path is not None else None)
        print(f"persisting checkpoints + stats to {logger.out_dir}")

        baselines: dict[str, float] | None = None
        for epoch in range(start_epoch, training.epochs):
            self.policy.train()
            for step in range(training.steps_per_epoch):
                # Absolute-step decay, so the schedule is unchanged by run length or a resume.
                anchor_lambda = _decayed_coef(
                    epoch * training.steps_per_epoch + step,
                    coef=optimization.anchor_coef,
                    decay_steps=optimization.anchor_decay_steps,
                )
                loss, mean_costs, best_costs, metrics = self._train_step(
                    opt, params, samples=training.samples, batch_size=training.batch_size,
                    n_samples=training.n_samples, sample_temp=optimization.sample_temp,
                    arm_dropout=optimization.arm_dropout, grad_clip=optimization.grad_clip,
                    anchor_lambda=anchor_lambda, generator=gen)
                metrics["anchor_lambda"] = anchor_lambda
                metrics["lr"] = optimization.lr

                if mean_costs:
                    print(f"  epoch {epoch} step {step}: loss={loss:+.4f} "
                          f"sample={sum(mean_costs) / len(mean_costs):.3f} "
                          f"best={sum(best_costs) / len(best_costs):.3f} "
                          f"gap={metrics['gap']:+.4f} entropy={metrics['entropy']:.3f} "
                          f"logp/dec={metrics['logp_per_decision']:.3f} "
                          f"anchor={metrics['anchor_mse']:.3f}(λ={anchor_lambda:.3f}) "
                          f"rho={metrics['score_spearman']:+.3f} "
                          f"top1={metrics['top1_cheapest_agreement']:.3f} "
                          f"affMSE={metrics['anchor_affine_mse']:.3f}")
                logger.log_step(epoch, step, loss, mean_costs, best_costs, metrics)

            val_t0 = time.perf_counter()
            if baselines is None:                      # policy-independent: once per run
                baselines = self._val_baselines(val)
            val_cost, val_metrics = self._validate(val, epoch, baselines)
            val_metrics["val_time_s"] = time.perf_counter() - val_t0
            logger.log_epoch(epoch, val_cost, val_metrics)
            if (epoch + 1) % runtime.ckpt_every == 0:
                logger.save_checkpoint(self.policy, opt, epoch, val_cost)
            logger.write_summary()

        logger.close()

    # -- held-out validation panel --------------------------------------------
    def _val_group(self, snaps: list[Snapshot], removed_b: list[list[int]],
                   plans: list[DestroyPlan], n_per: int,
                   ) -> tuple[list[_Rollout], list[tuple[int, list[int]]]]:
        """``n_per`` rollouts per destroyed instance as one lockstep group (as in
        :meth:`_rollout_group`, without arm dropout); blocks are ``(b, rows)``."""
        return build_rollout_blocks(
            ((b, snap, plans[b].arm_idx(self.cfg), removed_b[b])
             for b, snap in enumerate(snaps) if removed_b[b]),
            n_per)

    def _build_validation(self, samples, val_size, val_seed) -> ValPanel:
        gen = torch.Generator(device=self.device).manual_seed(val_seed)
        specs = draw_size_specs(samples, val_size, gen)
        snaps, batch = self._make_batch(specs, gen)
        plans = [DestroyPlan.sample(self.cfg, gen) for _ in snaps]
        removed_b = [plan.apply(self.cfg, snap, gen) for snap, plan in zip(snaps, plans)]
        return snaps, batch, plans, removed_b

    def _val_baselines(self, val: ValPanel) -> dict[str, float]:
        """Initial cost and the exact-cheapest / random-repair baselines of the panel.

        They depend only on the fixed panel (the random repair reseeds).
        """
        snaps, _, _, removed_b = val
        random_gen = torch.Generator(device=self.device).manual_seed(1729)
        initial, cheapest, rnd = [], [], []
        for b, snap in enumerate(snaps):
            if not removed_b[b]:
                continue
            removed = removed_b[b]
            initial.append(snap.inst.solution_cost(snap.routes))
            cheapest.append(_repair_baseline_cost(snap, removed, mode="true_cheapest"))
            rnd.append(_repair_baseline_cost(snap, removed, mode="random", generator=random_gen))

        return {
            "initial_cost": _mean(initial),
            "val_true_cheapest_insertion_cost": _mean(cheapest),  # classical greedy
            "val_random_repair_cost": _mean(rnd),
        }

    @torch.no_grad()
    def _validate(self, val: ValPanel, epoch: int,
                  baselines: dict[str, float]) -> tuple[float, dict[str, float]]:
        """Repair the fixed held-out removal sets with every ``cfg.decode_modes`` entry.

        Returns ``(mean_cost, metrics)``; ``mean_cost`` is the greedy decode's mean
        repair cost, the checkpoint-selection metric. ``metrics`` holds every decode
        mode's cost (``val_model_<name>_cost``), the exact-cheapest and random-repair
        baselines and the greedy decode's calibration diagnostics.
        """
        snaps, batch, plans, removed_b = val
        self.policy.eval()
        z = self._encode(self.policy, batch)
        dec = BatchedRepairDecoder(self.policy, z)          # every decode_modes entry, in lockstep
        sample_gen = torch.Generator(device=self.device).manual_seed(2718)

        model_costs: dict[str, float] = {}
        mean_cost: float | None = None
        greedy_means: dict[str, float] | None = None
        for dm in self.cfg.decode_modes:
            # Fresh rollouts per mode: decoding consumes a rollout's partial solution.
            rollouts, blocks = self._val_group(snaps, removed_b, plans, 1)
            decode_kind = "greedy" if dm.kind == "greedy" else "sampling"
            costs, _, _, means, _ = dec.rollout_group(
                rollouts, kind=decode_kind, temp=dm.temp if dm.temp is not None else 1.0,
                generator=sample_gen, collect_stats=(dm.kind == "greedy"))
            avg_cost = _mean([costs[rows[0]] for _, rows in blocks])
            model_costs[dm.name] = avg_cost
            if dm.kind == "greedy":
                mean_cost = avg_cost
                greedy_means = means
        assert mean_cost is not None and greedy_means is not None  # exactly one greedy entry (ArchConfig invariant)

        initial_cost = baselines["initial_cost"]
        means = greedy_means
        metrics = {
            "val_initial_cost": initial_cost,
            "val_true_cheapest_insertion_cost": baselines["val_true_cheapest_insertion_cost"],
            "val_random_repair_cost": baselines["val_random_repair_cost"],
            "val_cost_delta": mean_cost - initial_cost,
            "val_cost_ratio": mean_cost / max(initial_cost, 1e-9),
            "open_route_rate": means["open_route_rate"],
            "chosen_delta": means["chosen_delta"],
            "best_delta": means["best_delta"],
            "score_spearman": means["score_spearman"],
            "top1_cheapest_agreement": means["top1_cheapest_agreement"],
            "calibration_alpha": means["calibration_alpha"],
            "calibration_beta": means["calibration_beta"],
            "score_delta_std_ratio": means["score_delta_std_ratio"],
            "regret_gap_corr": means["regret_gap_corr"],
            "anchor_affine_mse": means["anchor_affine_mse"],
        }
        for name, cost in model_costs.items():
            metrics[f"val_model_{name}_cost"] = cost
        model_str = "model[" + " ".join(f"{name}={cost:.4f}" for name, cost in model_costs.items()) + "]"
        print(f"epoch {epoch}: val chosen_delta={metrics['chosen_delta']:.4f} "
              f"best_delta={metrics['best_delta']:.4f} "
              f"open_route_rate={metrics['open_route_rate']:.4f} "
              f"rho={metrics['score_spearman']:+.3f} "
              f"top1={metrics['top1_cheapest_agreement']:.3f} "
              f"affMSE={metrics['anchor_affine_mse']:.3f} "
              f"{model_str} "
              f"classical[greedy={metrics['val_true_cheapest_insertion_cost']:.4f}] "
              f"random={metrics['val_random_repair_cost']:.4f} "
              f"delta={metrics['val_cost_delta']:+.4f} "
              f"ratio={metrics['val_cost_ratio']:.4f}")
        return mean_cost, metrics


def _cfg_default(model: type[BaseModel], field: str):
    """Argparse default taken from the config model, so each default is defined once."""
    return model.model_fields[field].default


def _parse_sample(token: str) -> SizeSpec:
    """Parse one ``--samples`` token: ``n:weight`` or ``n:weight:capacity``."""
    parts = token.split(":")
    if len(parts) == 2:
        return (int(parts[0]), float(parts[1]))
    if len(parts) == 3:
        return (int(parts[0]), float(parts[1]), float(parts[2]))
    raise argparse.ArgumentTypeError(
        f"sample {token!r} must be 'n:weight' or 'n:weight:capacity'")


def _provided_cli_dests(parser: argparse.ArgumentParser, argv: list[str]) -> set[str]:
    """Return argparse dest names explicitly present on the command line."""
    option_to_dest = {
        opt: action.dest
        for action in parser._actions
        for opt in action.option_strings
    }
    provided: set[str] = set()
    for token in argv:
        option = token.split("=", 1)[0]
        if option in option_to_dest:
            provided.add(option_to_dest[option])
    return provided


def _config_field_paths(model: type[BaseModel], prefix: tuple[str, ...] = ()
                        ) -> dict[str, tuple[str, ...]]:
    paths: dict[str, tuple[str, ...]] = {}
    for name, info in model.model_fields.items():
        annotation = info.annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            for leaf, path in _config_field_paths(annotation, prefix + (name,)).items():
                assert leaf not in paths, f"duplicate config field name {leaf!r}"
                paths[leaf] = path
        else:
            paths[name] = prefix + (name,)
    return paths


_RUN_CONFIG_PATHS = _config_field_paths(RunConfig)
# Settings a --resume may change: schedule length, validation size, lr and persistence.
# Anything else would invalidate the resumed session.
_RESUME_MUTABLE = {"epochs", "device", "out_dir", "ckpt_every", "resume", "val_size", "lr"}


def _run_config_value(config: RunConfig, key: str):
    value = config
    for part in _RUN_CONFIG_PATHS[key]:
        value = getattr(value, part)
    return value


def _set_run_config_value(config: RunConfig, key: str, value) -> None:
    path = _RUN_CONFIG_PATHS[key]
    target = config
    for part in path[:-1]:
        target = getattr(target, part)
    setattr(target, path[-1], value)


def _same_resume_value(key: str, cli_value, saved_value) -> bool:
    """Compare saved and CLI values after normalizing JSON round-trip shapes."""
    if key == "samples":
        return _SIZE_SPECS.validate_python(cli_value) == _SIZE_SPECS.validate_python(saved_value)
    return cli_value == saved_value


def _reject_breaking_resume_overrides(
    parser: argparse.ArgumentParser,
    cli_config: RunConfig,
    provided: set[str],
    saved_config: RunConfig,
) -> None:
    """Fail fast on explicit resume overrides that would change the saved session."""
    conflicts = []
    for key in sorted((provided & _RUN_CONFIG_PATHS.keys()) - _RESUME_MUTABLE):
        cli_value = _run_config_value(cli_config, key)
        saved_value = _run_config_value(saved_config, key)
        if not _same_resume_value(key, cli_value, saved_value):
            conflicts.append(f"--{key.replace('_', '-')} (saved {saved_value!r})")
    if conflicts:
        parser.error(
            "refusing resume with CLI overrides that would invalidate the training "
            f"session: {', '.join(conflicts)}"
        )


def _load_resume_config(resume: str | Path | None
                        ) -> tuple[RunConfig | None, Path | None, Path | None]:
    """Load the saved run config next to the ``resume`` checkpoint when present."""
    if resume is None:
        return None, None, None
    ckpt_path, config_path = _resume_paths(resume)
    if not config_path.exists():
        return None, ckpt_path, None
    config = SavedRunConfig.model_validate_json(config_path.read_text()).config
    return config, ckpt_path, config_path.parent


def _make_run_config(args: argparse.Namespace) -> RunConfig:
    data: dict = {}
    for leaf, path in _RUN_CONFIG_PATHS.items():
        if not hasattr(args, leaf):                 # e.g. derived fields like val_seed
            continue
        target = data
        for part in path[:-1]:
            target = target.setdefault(part, {})
        target[path[-1]] = getattr(args, leaf)
    return RunConfig.model_validate(data)


def _resume_run_config(
    saved_config: RunConfig,
    cli_config: RunConfig,
    provided: set[str],
    resume_ckpt: Path | None,
    resume_out_dir: Path | None,
) -> RunConfig:
    run_config = saved_config.model_copy(deep=True)
    for key in sorted(provided & _RUN_CONFIG_PATHS.keys()):
        _set_run_config_value(run_config, key, _run_config_value(cli_config, key))
    if resume_ckpt is not None:
        run_config.runtime.resume = resume_ckpt
    if "out_dir" not in provided and resume_out_dir is not None:
        run_config.runtime.out_dir = resume_out_dir
    return run_config


def _prepare_fresh_out_dir(run_config: RunConfig) -> RunConfig:
    """Pin a fresh run's output directory, refusing to clobber an existing run (the
    logger opens ``stats.jsonl`` in write mode)."""
    run_config = run_config.model_copy(deep=True)
    out_dir = _resolve_output_dir(run_config.runtime.out_dir)
    if (out_dir / "stats.jsonl").exists() or (out_dir / "config.json").exists():
        raise ValueError(
            f"{out_dir} already holds a run; --resume it or pick another --out-dir")
    run_config.runtime.out_dir = out_dir
    return run_config


def _add_pretrain_arguments(p: argparse.ArgumentParser) -> None:
    """The pretraining flags: schedule, optimization, persistence, backbone widths."""
    sched = p.add_argument_group("schedule")
    sched.add_argument("--epochs", type=int, default=100,
                       help="epochs; each ends with greedy validation and a checkpoint (default: %(default)s; "
                            "the paper: 300, i.e. 30,000 steps)")
    sched.add_argument("--steps-per-epoch", type=int, default=100,
                       help="training steps per epoch (default: %(default)s)")
    sched.add_argument("--batch-size", type=int, default=24,
                       help="instances per training step (default: %(default)s)")
    sched.add_argument("--samples", type=_parse_sample, nargs="+",
                       default=[(20, 0.5), (50, 0.3), (100, 0.2)], metavar="N:W[:CAP]",
                       help="instance-size mixture as 'n:weight' or 'n:weight:capacity' tokens (default: "
                            "20:0.5 50:0.3 100:0.2; without a capacity, Q(n) of Eq. (17))")
    sched.add_argument("--val-size", type=int, default=512,
                       help="held-out validation instances (default: %(default)s)")
    sched.add_argument("--seed", type=int, default=0,
                       help="seed of the initial weights and the training stream (default: %(default)s)")
    sched.add_argument("--val-seed", type=int, default=_cfg_default(TrainingConfig, "val_seed"),
                       help="validation instance seed (default: seed + 1)")
    sched.add_argument("--n-samples", type=int,
                       default=_cfg_default(TrainingConfig, "n_samples"),
                       help="K sampling repairs per destroyed instance (RLOO baseline; default: %(default)s)")

    opt = p.add_argument_group("optimization")
    opt.add_argument("--lr", type=float, default=_cfg_default(OptimizationConfig, "lr"),
                     help="Adam learning rate, constant (default: %(default)s)")
    opt.add_argument("--arm-dropout", type=float,
                     default=_cfg_default(OptimizationConfig, "arm_dropout"),
                     help="probability of zeroing a destroyed instance's arm embedding (default: %(default)s)")
    opt.add_argument("--grad-clip", type=float,
                     default=_cfg_default(OptimizationConfig, "grad_clip"),
                     help="gradient-norm clipping threshold (default: %(default)s)")
    opt.add_argument("--sample-temp", type=float,
                     default=_cfg_default(OptimizationConfig, "sample_temp"),
                     help="temperature of the sampling repairs (default: %(default)s)")
    opt.add_argument("--anchor-coef", type=float,
                     default=_cfg_default(OptimizationConfig, "anchor_coef"),
                     help="initial weight lambda_0 of the S -> -Delta cost anchor, Eq. (C.2) (0 disables it; "
                          "default: %(default)s)")
    opt.add_argument("--anchor-decay-steps", type=float,
                     default=_cfg_default(OptimizationConfig, "anchor_decay_steps"),
                     help="time constant eta_lambda, in training steps, of the cost anchor's decay to 0 "
                          "(default: %(default)s)")

    run = p.add_argument_group("runtime / persistence")
    run.add_argument("--device", default=default_device(),
                     help="torch device string (default: cuda, else mps, else cpu)")
    run.add_argument("-o", "--out-dir", dest="out_dir", default=None,
                     help="output directory for a fresh run (default: a timestamped "
                          "directory under ./runs/pretrain, where bare names are also "
                          "placed). Refuses a directory that already holds a run. "
                          "Ignored on --resume.")
    run.add_argument("--ckpt-every", type=int, default=1,
                     help="epochs between checkpoints (ckpt_epoch<N>.pt, ckpt_last.pt; ckpt_best.pt when "
                          "the validation cost improves; default: %(default)s)")
    run.add_argument("--resume", default=None,
                     help="checkpoint path or run directory to resume from; the policy and optimizer are "
                          "restored, the training stream restarts from --seed at the resumed epoch")
    run.add_argument("--deterministic", action="store_true",
                     help="torch deterministic algorithms (and the cuBLAS workspace setting "
                          "they need): bit-identical reruns on one machine, slower on GPU")

    arch = p.add_argument_group("architecture (Table 2)")
    arch.add_argument("--d", type=int, default=128, help="embedding width d (default: %(default)s)")
    arch.add_argument("--n-heads", type=int, default=8, help="attention heads N_h (default: %(default)s)")
    arch.add_argument("--d-e", type=int, default=32, help="edge-state width d_e (default: %(default)s)")
    arch.add_argument("--ff-width", type=int, default=512, help="feed-forward width (default: %(default)s)")
    arch.add_argument("--L-s", type=int, default=4, help="static stream depth L_s (default: %(default)s)")
    arch.add_argument("--L-d", type=int, default=2, help="dynamic stack depth L_d (default: %(default)s)")
    arch.add_argument("--k", type=int, default=12,
                      help="k of the symmetrized k-nearest-neighbour attention slots (default: %(default)s)")
    arch.add_argument("--lap-dim", type=int, default=16,
                      help="Laplacian positional-encoding eigenvectors (default: %(default)s)")
    arch.add_argument("--repair-exact-topk", type=int,
                      default=_cfg_default(ArchRunConfig, "repair_exact_topk"), metavar="M",
                      help="add the M cheapest capacity-feasible routed gaps per pending "
                           "customer to the sparse repair candidate set (default: %(default)s)")
    p.set_defaults(phase=0)


def build_parser() -> argparse.ArgumentParser:
    """The ``nralns pretrain`` command line."""
    parser = argparse.ArgumentParser(
        prog="nralns pretrain",
        description=(
            "Pretrain the shared backbone with the repair head (phase 0; Section 3.7, Appendix C). "
            "Each step draws a batch of instances from the size mixture, builds the nearest-neighbour "
            "solution, destroys it with a hand-crafted operator (worst, random or Shaw removal) at a "
            "uniformly drawn destruction bucket, and repairs it K times by sampling; the repair head "
            "and backbone are trained by REINFORCE with a leave-one-out baseline (RLOO) and a decaying "
            "cost anchor. Each epoch ends with greedy repair of a held-out validation panel, whose cost "
            "selects ckpt_best.pt, the backbone the destroy heads are trained on. The defaults are the "
            "paper's settings (Table D.1) except --epochs; `nralns reproduce training` prints the "
            "paper's commands, seeds included."))
    _add_pretrain_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> None:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)

    provided = _provided_cli_dests(parser, raw_argv)
    cli_config = _make_run_config(args)
    try:
        saved_config, resume_ckpt, resume_out_dir = _load_resume_config(args.resume)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if saved_config is not None:
        _reject_breaking_resume_overrides(parser, cli_config, provided, saved_config)
        run_config = _resume_run_config(
            saved_config, cli_config, provided, resume_ckpt, resume_out_dir
        )
    else:
        run_config = cli_config
        if resume_ckpt is not None:
            run_config.runtime.resume = resume_ckpt

    if run_config.runtime.resume is None:
        try:
            run_config = _prepare_fresh_out_dir(run_config)
        except ValueError as exc:
            parser.error(str(exc))

    # Armed before the first CUDA op (manual_seed_all below).
    if args.deterministic:
        enable_determinism()

    # Module weight init draws from torch's global RNG, the one draw no Generator reaches:
    # seed it right before the policy is built so --seed pins the initial weights.
    torch.manual_seed(run_config.training.seed)
    torch.cuda.manual_seed_all(run_config.training.seed)
    trainer = Pretrainer(run_config.arch_config.to_arch_config(),
                         device=run_config.runtime.device or default_device())
    trainer.train(run_config)
