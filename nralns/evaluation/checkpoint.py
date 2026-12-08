"""Run directories and checkpoints: the layout, and loading a trained policy with the run
configuration it is evaluated under.

A run directory holds ``config.json``, ``stats.jsonl`` and ``checkpoints/*.pt``.
:class:`PolicyHolder` carries the policy network with the architecture config and
device it was built for, plus the seeded validation-panel draw; the functions resolve a
run directory, read its ``config.json`` and load a checkpoint's policy weights into a
holder.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import torch

from ..cli import Refusal
from ..instance import CVRPInstance
from ..model import ALNSPolicy, ArchConfig
from ..training.config import RunConfig, SavedRunConfig, draw_size_specs

CKPT_SUBDIR = "checkpoints"


def checkpoints_dir(run_dir: Path, *, create: bool = False) -> Path:
    """The directory holding a run's ``.pt`` checkpoints (created when ``create``)."""
    sub = Path(run_dir) / CKPT_SUBDIR
    if create:
        sub.mkdir(parents=True, exist_ok=True)
    return sub


def has_checkpoints(run_dir: Path) -> bool:
    """Whether ``run_dir`` holds any ``ckpt_*.pt``."""
    return any(checkpoints_dir(run_dir).glob("ckpt_*.pt"))


def _available_checkpoint_epochs(run_dir: Path) -> list[int]:
    return sorted(int(m.group(1)) for p in checkpoints_dir(run_dir).glob("ckpt_epoch*.pt")
                  if (m := re.match(r"ckpt_epoch(\d+)\.pt$", p.name)))


def _locate_checkpoint(run_dir: Path, epoch: int) -> Path:
    """The ``ckpt_epoch{epoch}.pt`` of a run."""
    path = checkpoints_dir(run_dir) / f"ckpt_epoch{epoch}.pt"
    if path.exists():
        return path
    available = _available_checkpoint_epochs(run_dir)
    raise Refusal(
        f"no checkpoint for epoch {epoch} in {run_dir} "
        f"(available epochs: {available or 'none'})")


class PolicyHolder:
    """A freshly initialised :class:`ALNSPolicy` on ``device``, ready for a checkpoint."""

    def __init__(self, config: ArchConfig, device: str | torch.device):
        self.cfg = config
        self.device = torch.device(device)
        self.policy = ALNSPolicy(config).to(self.device)

    def build_val_insts(self, samples: list, val_size: int,
                        val_seed: int) -> list[CVRPInstance]:
        """The seeded validation panel: ``val_size`` instances from the size mixture."""
        gen = torch.Generator(device=self.device).manual_seed(val_seed)
        specs = draw_size_specs(samples, val_size, gen)
        return [CVRPInstance.random(n, self.device, capacity=cap, generator=gen)
                for n, cap in specs]


def load_policy_checkpoint(holder: PolicyHolder, checkpoint: Path) -> int:
    """Load a checkpoint file's policy weights into ``holder``; returns its epoch.

    A solver checkpoint holds only tensors and plain containers, so it is read with
    ``weights_only=True``; a file holding pickled objects (a head-training ``ckpt_last.pt``)
    is refused.
    """
    try:
        state = torch.load(checkpoint, map_location=holder.device, weights_only=True)
    except pickle.UnpicklingError as exc:
        raise Refusal(f"{checkpoint} is not a solver checkpoint: it holds objects other than "
                      "tensors and containers") from exc
    holder.policy.load_state_dict(state["policy"])
    return int(state["epoch"])


def resolve_run_dir(token: str | Path) -> Path:
    """The run directory (the one holding ``config.json``) a run path or checkpoint names."""
    path = Path(token).expanduser().absolute()
    if path.is_file():
        return path.parent.parent if path.parent.name == CKPT_SUBDIR else path.parent
    return path


def config_path(run_dir: Path) -> Path:
    """A run directory's ``config.json`` (refuses a directory without one)."""
    path = run_dir / "config.json"
    if not path.exists():
        raise Refusal(f"{run_dir} has no config.json")
    return path


def load_run_config(run_dir: Path) -> RunConfig:
    """The run configuration of a solver run directory (``run_dir/config.json``).

    Evaluation reads the solver configuration ``nralns assemble`` writes beside the assembled
    checkpoint (``"phase": 1``): the architecture, the size mixture of the validation draw, and the
    search settings (SA schedule, deploy horizon) the solver is evaluated under. A backbone-pretraining
    run (``"phase": 0``) and a head-training run (``"phase": "stage"``) are refused.
    """
    run_config = SavedRunConfig.model_validate_json(config_path(run_dir).read_text()).config
    # ``"phase": 1``: the recorded format id of a solver config.json (``nralns assemble`` writes it).
    if run_config.phase != 1:
        raise Refusal(f"{run_dir} is not a solver run: its config.json has "
                      f'"phase": {run_config.phase}, a solver run has "phase": 1')
    return run_config
