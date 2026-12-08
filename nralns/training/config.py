"""Run configuration and the utilities shared by the training entry points.

:class:`RunConfig` is the schema of a run's ``config.json``. Backbone pretraining
(:mod:`.pretrain`) writes and resumes from it; the evaluation tools read the configuration a solver run saved (its
architecture, validation size mixture and search settings). The module also resolves
run directories and checkpoints and draws instance sizes from a size mixture.
"""

from __future__ import annotations

import shlex
from datetime import datetime
from pathlib import Path
from typing import Literal

import torch
from pydantic import (
    BaseModel,
    ConfigDict,
    TypeAdapter,
    field_validator,
    model_validator,
)

from ..evaluation.execution import output_dir, project_root
from ..graph import ArchConfig
from ..rng import gen_device


def default_device() -> str:
    """Best available accelerator: CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Run directories: where a pretraining run's config, stats and checkpoints live
# ---------------------------------------------------------------------------
def _output_root() -> Path:
    """Where pretraining runs named by a bare name (or not named at all) are placed."""
    return output_dir() / "pretrain"


def _resolve_output_dir(out_dir: str | Path | None) -> Path:
    """A run directory: absolute paths as given, a bare name (or the default timestamp)
    under :func:`_output_root`, any other relative path against the working directory."""
    path = Path(f"{datetime.now():%Y-%m-%d_%H-%M}" if out_dir is None else out_dir).expanduser()
    if path.is_absolute():
        return path
    if len(path.parts) == 1:
        return _output_root() / path
    return project_root() / path


def _resume_paths(resume: str | Path) -> tuple[Path, Path]:
    """Resolve a ``--resume`` token (run directory or checkpoint file) to its
    ``(checkpoint, config.json)`` paths; a run directory resumes from ``ckpt_last.pt``."""
    # evaluation.checkpoint imports this module: its layout helpers are imported here
    from ..evaluation.checkpoint import CKPT_SUBDIR, checkpoints_dir

    path = Path(resume).expanduser()
    candidates = [path] if path.is_absolute() else [project_root() / path,
                                                    _output_root() / path]
    for cand in candidates:
        if cand.is_dir():
            return checkpoints_dir(cand) / "ckpt_last.pt", cand / "config.json"
        if cand.exists():
            run_dir = cand.parent
            if run_dir.name == CKPT_SUBDIR:
                run_dir = run_dir.parent
            return cand, run_dir / "config.json"
    raise FileNotFoundError(f"cannot resolve --resume {resume}")


# ---------------------------------------------------------------------------
# Run-configuration schema (config.json)
# ---------------------------------------------------------------------------
SizeSpec = tuple[int, float] | tuple[int, float, float]
_SIZE_SPECS = TypeAdapter(list[SizeSpec])


class _RunConfigSection(BaseModel):
    # A saved config.json may carry settings of the training code that wrote it which
    # nothing here reads; they are ignored.
    model_config = ConfigDict(extra="ignore")


class TrainingConfig(_RunConfigSection):
    epochs: int
    steps_per_epoch: int
    batch_size: int
    n_samples: int = 8                 # K sampling repairs per destroyed instance (RLOO)
    samples: list[SizeSpec]            # size mixture: (n, weight[, capacity])
    val_size: int
    # Iteration-fraction denominator of the search state (t/T) and of the SA schedule
    # a solver run is evaluated under.
    deploy_horizon: int = 2000
    val_seed: int | None = None
    seed: int

    @field_validator("samples", mode="before")
    @classmethod
    def _validate_samples(cls, value) -> list[SizeSpec]:
        return _SIZE_SPECS.validate_python(value)

    @model_validator(mode="after")
    def _fill_val_seed(self) -> TrainingConfig:
        if self.val_seed is None:
            self.val_seed = self.seed + 1
        return self


class OptimizationConfig(_RunConfigSection):
    lr: float = 1e-4
    sample_temp: float = 1.0           # temperature of the pretraining sampling repairs
    grad_clip: float = 1.0
    anchor_coef: float = 1.0           # initial weight of the cost anchor (Eq. (C.2))
    anchor_decay_steps: float = 300.0  # absolute-step time constant of its decay to 0
    arm_dropout: float = 0.1
    # Search settings of a solver run: simulated-annealing acceptance with temperature
    # cooling geometrically from ``sa_tau0`` to ``sa_tau_end`` over the deploy horizon.
    sa_tau0: float = 0.02
    sa_tau_end: float = 1e-3

    @model_validator(mode="before")
    @classmethod
    def _refuse_greedy_acceptance(cls, value):
        # Every solver run of the paper searches under SA acceptance, the only rule the
        # evaluation tools implement; a saved ``sa_accept: false`` would be misread.
        if isinstance(value, dict) and value.get("sa_accept") is False:
            raise ValueError(
                "this run configuration has sa_accept: false (greedy acceptance); "
                "the evaluation tools run SA acceptance only")
        return value


class RuntimeConfig(_RunConfigSection):
    device: str | None = None
    out_dir: str | Path | None = None
    ckpt_every: int = 1
    resume: str | Path | None = None


class ArchRunConfig(_RunConfigSection):
    d: int
    n_heads: int
    d_e: int
    ff_width: int
    L_s: int
    L_d: int
    k: int
    lap_dim: int
    repair_exact_topk: int = 2

    def to_arch_config(self) -> ArchConfig:
        return ArchConfig(**self.model_dump(mode="python"))


class RunConfig(_RunConfigSection):
    phase: Literal[0, 1]               # 0: backbone pretraining; 1: a solver run (recorded key)
    cli: str | None = None             # the command that reproduces the run
    training: TrainingConfig
    optimization: OptimizationConfig
    runtime: RuntimeConfig
    arch_config: ArchRunConfig


class SavedRunConfig(_RunConfigSection):
    """A ``config.json`` document; ``config`` is its :class:`RunConfig`."""

    config: RunConfig

    @model_validator(mode="before")
    @classmethod
    def _wrap(cls, value):
        return {"config": value} if isinstance(value, dict) and "phase" in value else value


# ---------------------------------------------------------------------------
# The solver configuration (config.json of an assembled solver)
# ---------------------------------------------------------------------------
# The fields of the paper's solver configuration that have no schema default, or whose
# default serves pretraining: the validation stream (seed 1 of 256 instances with 100
# customers), which ``assemble-check`` draws its instances from. ``epochs``,
# ``steps_per_epoch``, ``batch_size`` and ``seed`` are required by the schema and read by
# no evaluation step (``seed`` is recorded as ``training_seed`` in equal-time documents);
# they hold the values of the released configurations.
SOLVER_TRAINING = {"epochs": 8, "steps_per_epoch": 50, "batch_size": 12,
                   "samples": [(100, 1.0)], "val_size": 256, "val_seed": 1, "seed": 3}


def solver_run_config(arch: ArchRunConfig) -> RunConfig:
    """The run configuration the paper's solver is evaluated under, for architecture ``arch``.

    It is what ``nralns assemble`` writes as a solver's ``config.json``: the search
    settings are the schema defaults (SA acceptance from ``sa_tau0`` to ``sa_tau_end``
    over the 2,000-iteration deploy horizon), the validation stream is
    :data:`SOLVER_TRAINING`'s. Every field an evaluation step reads equals the released
    solvers' ``config.json``. The device is left to ``--device`` (or the best available).
    """
    return RunConfig(phase=1, training=TrainingConfig.model_validate(SOLVER_TRAINING),
                     optimization=OptimizationConfig(), runtime=RuntimeConfig(),
                     arch_config=arch)


# ---------------------------------------------------------------------------
# Pretraining config.json and its reproduction command
# ---------------------------------------------------------------------------
# Solver-run settings pretraining neither reads nor records.
_SOLVER_ONLY_FIELDS = {
    "training": {"deploy_horizon"},
    "optimization": {"sa_tau0", "sa_tau_end"},
}
# The pretraining settings, in the order the reproduction command lists them.
_TRAINING_CLI = ("epochs", "steps_per_epoch", "batch_size", "samples", "val_size", "seed",
                 "val_seed", "n_samples")
_OPTIMIZATION_CLI = ("lr", "arm_dropout", "sample_temp", "grad_clip", "anchor_coef",
                     "anchor_decay_steps")
_RUNTIME_CLI = ("device", "ckpt_every")
_ARCH_CLI = ("d", "n_heads", "d_e", "ff_width", "L_s", "L_d", "k", "lap_dim",
             "repair_exact_topk")


def config_dump(run_config: RunConfig, *, with_cli: bool = True) -> dict:
    """The JSON form of a pretraining run configuration (``config.json``)."""
    exclude: dict = dict(_SOLVER_ONLY_FIELDS)
    if not with_cli:
        exclude["cli"] = True
    return run_config.model_dump(mode="json", exclude=exclude)


def _append_cli_value(tokens: list[str], key: str, value) -> None:
    if value is None:
        return
    flag = f"--{key.replace('_', '-')}"
    if key == "samples":
        tokens.append(flag)
        tokens.extend(":".join(str(part) for part in sample) for sample in value)
    else:
        tokens.extend((flag, str(value)))


def _repro_cli(run_config: RunConfig) -> str:
    """The pretraining command with every setting pinned explicitly.

    ``--resume`` names this run's own directory, so replaying the command continues this
    run instead of starting a fresh one.
    """
    tokens = ["nralns", "pretrain"]
    for key in _TRAINING_CLI:
        _append_cli_value(tokens, key, getattr(run_config.training, key))
    for key in _OPTIMIZATION_CLI:
        _append_cli_value(tokens, key, getattr(run_config.optimization, key))
    for key in _RUNTIME_CLI:
        _append_cli_value(tokens, key, getattr(run_config.runtime, key))
    _append_cli_value(tokens, "resume", run_config.runtime.out_dir)
    for key in _ARCH_CLI:
        _append_cli_value(tokens, key, getattr(run_config.arch_config, key))
    return shlex.join(tokens)


def _with_runtime_paths(run_config: RunConfig, out_dir: Path, resume: Path | None) -> RunConfig:
    """A copy of ``run_config`` with its run directory, resume checkpoint and command pinned."""
    normalized = run_config.model_copy(deep=True)
    normalized.runtime.out_dir = out_dir
    normalized.runtime.resume = resume
    normalized.cli = _repro_cli(normalized)
    return normalized


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def draw_size_specs(samples: list[SizeSpec], k: int,
                    generator: torch.Generator | None) -> list[tuple[int, float | None]]:
    """Draw ``k`` ``(n_customers, capacity)`` specs from the size mixture.

    ``capacity`` is the per-entry override when the spec carries a third field, else
    ``None`` (deferred to :func:`nralns.instance.default_capacity` at draw time).
    """
    # ``torch.multinomial`` requires the weights to live on the generator's device (a
    # CUDA generator cannot drive a CPU draw), so build them there.
    weights = torch.tensor([s[1] for s in samples], dtype=torch.float, device=gen_device(generator))
    weights = weights / weights.sum()
    idx = torch.multinomial(weights, k, replacement=True, generator=generator)
    return [(samples[i][0], samples[i][2] if len(samples[i]) > 2 else None)
            for i in idx.tolist()]


def _rehome_optimizer_step_counts(opt: torch.optim.Optimizer) -> None:
    """Return Adam-style ``step`` counters to host memory after a device-mapped load.

    Torch keeps them on CPU for non-capturable, non-fused optimizers, but loading a
    checkpoint with ``map_location=<device>`` moves them, after which every ``step()``
    reads each counter back with a blocking device sync. Values are unchanged.
    Capturable/fused groups require device-resident steps and are left alone.
    """
    for group in opt.param_groups:
        if group.get("capturable") or group.get("fused"):
            continue
        for param in group["params"]:
            state = opt.state.get(param)
            if not state:
                continue
            step = state.get("step")
            if isinstance(step, torch.Tensor) and step.device.type != "cpu":
                state["step"] = step.cpu()
