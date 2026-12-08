"""Building blocks of the timed (equal-time) rollouts.

The checkpoint job a timed learned pass runs (its recorded identity and the policy
load), the full-draw arm selector, the per-step work counters and the read /
terminal records every timed row carries.  :mod:`nralns.evaluation.equal_time` drives
them.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import torch

from ..graph import ArchConfig
from ..rng import COMPONENT_RNG_SCHEME
from ..search.alns import ALNSInstance, StepResult
from .checkpoint import (
    PolicyHolder,
    _locate_checkpoint,
    config_path,
    load_policy_checkpoint,
    load_run_config,
    resolve_run_dir,
)
from .execution import json_digest, source_fingerprint

# A complete algorithm: destroy (C = classical portfolio, L = learned heads) x repair
# (R = learned decode, C = classical portfolio). The codes are the format id of the
# ``cell`` field of the released equal-time documents.
Cell = Literal["CDxLR", "LDxCR", "LDxLR"]
CELLS: tuple[Cell, ...] = ("CDxLR", "LDxCR", "LDxLR")


def cell_parts(cell: Cell) -> tuple[Literal["CD", "LD"], Literal["LR", "CR"]]:
    return cell[:2], cell[-2:]


# ---------------------------------------------------------------------------
# Job identity: the checkpoint and run configuration a timed learned pass runs.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PreparedJob:
    """A resolved (run directory, checkpoint epoch, cell); the policy loads on demand."""

    label: str
    group: str
    requested_epoch: int
    cell: Cell
    run_dir: Path
    run_config: Any
    checkpoint: Path
    checkpoint_ref: dict[str, Any]

    def reference(self) -> dict[str, Any]:
        """The job's recorded identity: the checkpoint and ``config.json`` fingerprints."""
        destroy, repair = cell_parts(self.cell)
        return {
            "label": self.label,
            "group": self.group,
            # Recorded key name of the released documents: the run directory.
            "attempt": str(self.run_dir),
            "training_seed": int(self.run_config.training.seed),
            "requested_epoch": self.requested_epoch,
            "cell": self.cell,
            "destroy": destroy,
            "repair": repair,
            "checkpoint": self.checkpoint_ref,
            "saved_config": source_fingerprint(config_path(self.run_dir)),
        }


def prepare_job(*, label: str, group: str, run_dir: str | Path, epoch: int,
                cell: Cell) -> PreparedJob:
    """Resolve a run directory's ``ckpt_epoch<epoch>.pt`` and its saved configuration."""
    if epoch < 0:
        raise ValueError(f"checkpoint epoch must be non-negative (got {epoch})")
    resolved = resolve_run_dir(run_dir)
    run_config = load_run_config(resolved)
    checkpoint = _locate_checkpoint(resolved, epoch)
    return PreparedJob(
        label=label,
        group=group,
        requested_epoch=epoch,
        cell=cell,
        run_dir=resolved,
        run_config=run_config,
        checkpoint=checkpoint,
        checkpoint_ref=source_fingerprint(checkpoint),
    )


def load_job_policy(job: PreparedJob, device: torch.device) -> tuple[PolicyHolder, int]:
    """Build the job's policy and load exactly its checkpoint."""
    holder = PolicyHolder(job.run_config.arch_config.to_arch_config(), device)
    stored_epoch = load_policy_checkpoint(holder, job.checkpoint)
    if stored_epoch != job.requested_epoch:
        raise ValueError(
            f"job {job.label!r} requested epoch {job.requested_epoch}, but the "
            f"checkpoint stores {stored_epoch}")
    holder.policy.eval()
    return holder, stored_epoch


def effective_semantics(
    cfg: ArchConfig,
    *,
    n_customers: int,
    budget: int,
    tau0: float,
    tau_end: float,
    device: torch.device,
) -> dict[str, Any]:
    """Execution semantics of a learned rollout that ``config.json`` does not record."""
    return {
        "sa": {
            "kind": "relative-worsening simulated annealing",
            "tau0": float(tau0),
            "tau_end": float(tau_end),
            "fraction_denominator": budget,
            "clock": "absolute iteration",
        },
        "bucket": {
            "fractions": [float(value) for value in cfg.destruction_buckets],
            "q_for_panel_n": [
                cfg.num_to_remove(n_customers, index)
                for index in range(len(cfg.destruction_buckets))
            ],
            "panel_n_customers": n_customers,
            "full_draw": "uniform over trained bucket indices",
        },
        "device": {
            "name": str(device),
            "type": device.type,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "TORCH_DETERMINISTIC": os.environ.get("TORCH_DETERMINISTIC"),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
        "component_rng_scheme": COMPONENT_RNG_SCHEME,
    }


# ---------------------------------------------------------------------------
# Rollout primitives (B = 1).
# ---------------------------------------------------------------------------
def sync(device: torch.device) -> None:
    """Wait for queued device work, so a clock read covers it."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def full_draw_selector(alns: ALNSInstance,
                       gen: torch.Generator) -> Callable[[Any], torch.Tensor]:
    """Uniform arm draw: destroy head, then repair decode mode, then destruction bucket.

    All three draws are made every iteration (also when the cell ignores one), so
    every cell consumes the arm stream identically.
    """
    cfg = alns.cfg
    device = alns.device
    n_bucket = len(cfg.destruction_buckets)

    def selector(_rep: Any) -> torch.Tensor:
        head = torch.randint(cfg.n_destroy_heads, (1,), generator=gen, device=device)
        mode = torch.randint(cfg.n_decode_modes, (1,), generator=gen, device=device)
        bucket = torch.randint(n_bucket, (1,), generator=gen, device=device)
        return cast(torch.Tensor, cfg.pack_arm(head, mode, bucket))

    return selector


def new_work() -> dict[str, int]:
    return {
        "removed_customers": 0,
        "repaired_customers": 0,
        "candidate_evaluations": 0,
    }


def add_work(total: dict[str, int], step: dict[str, int]) -> None:
    for key, value in step.items():
        total[key] += int(value)


def step_work(result: StepResult) -> dict[str, int]:
    """One iteration's work counters, from ``step(count_work=True)``'s repair work
    (``None`` for an empty removal set: nothing repaired, nothing evaluated)."""
    work = result.repair_work[0] or {}
    return {
        "removed_customers": int(result.removed[0]),
        "repaired_customers": int(work.get("repair_insertions", result.removed[0])),
        "candidate_evaluations": int(work.get("candidate_evaluations", 0.0)),
    }


def read_state(alns: ALNSInstance, work: dict[str, int]) -> dict[str, Any]:
    return {
        "incumbent_cost": float(alns.costs[0]),
        "best_cost": float(alns.best_costs[0]),
        "work": dict(work),
    }


def terminal_state(alns: ALNSInstance) -> dict[str, Any]:
    return {
        "incumbent_cost": float(alns.costs[0]),
        "best_cost": float(alns.best_costs[0]),
        "routes_sha256": json_digest(alns.snaps[0].routes),
        "best_routes_sha256": json_digest(alns.best_routes[0]),
    }
