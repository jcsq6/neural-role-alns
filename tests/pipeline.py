"""The tiny pipeline the tests run: command-line arguments and the steps the fixtures use.

Every size is shrunk to the smallest the commands accept (10-customer instances, a
one-layer backbone of width 16, two optimizer updates per head); the commands, flags
and file layouts are the ones of the paper's runs.
"""

from __future__ import annotations

from pathlib import Path

from support import nralns

# Backbone pretraining (the caller adds --epochs): 2 steps per epoch of 2 ten-customer
# instances, K = 2 sampling repairs, a 2-instance validation panel and a small
# architecture (the paper's is ArchConfig's defaults).
PRETRAIN = ("--steps-per-epoch", 2, "--batch-size", 2, "--samples", "10:1.0",
            "--val-size", 2, "--n-samples", 2, "--seed", 0, "--device", "cpu",
            "--d", 16, "--n-heads", 2, "--d-e", 4, "--ff-width", 32, "--L-s", 1, "--L-d", 1,
            "--k", 4, "--lap-dim", 4)

# Head training: a 2-trajectory policy-free state bank at depths 0/4/10 of a 20-iteration
# SA trajectory, 2 states per update, K = 2 samples, H = 2 window reward, probes every update.
HEAD = ("--n-customers", 10, "--depths", 0, 4, 10, "--plateau-window", 3, "--samples", 2,
        "--sa-horizon", 20, "--bank-trajectories", 2, "--states-per-update", 2,
        "--probe-states", 2, "--probe-depths", 4, "--probe-every", 1, "--ckpt-every", 1,
        "--horizon-reward", 2, "--seed", 3, "--device", "cpu", "--eval-workers", 0)
ROLE = {
    "intensifier": ("--mode", "intensifier", "--horizon-score", "incumbent"),
    "diversifier": ("--mode", "diversifier", "--horizon-score", "best", "--plateau-frac", 0.5),
}
HEAD_INDEX = {"intensifier": 0, "diversifier": 1}

# Evaluation: the solver and the classical portfolio on a 2-instance panel, two rollout
# streams, best-so-far read after 10 and 20 iterations.
PANEL = ("--panel-id", "TINY", "--role", "selection-coupled-development",
         "--panel-size", 2, "--n-customers", 10)
SOLVER_ROW = "ckpt_epoch0+classical_slot_related"
EVALUATE = ("--epochs", 0, "--cells", "classical_slot_related", "classical_both",
            "--budgets", 10, 20, "--seeds", 2, "--jobs", 1, "--rollout-devices", "cpu",
            "--device", "cpu")


def pretrain(out: Path, *extra: object) -> Path:
    assert nralns("pretrain", *PRETRAIN, *extra, "-o", out) == 0
    return out


def train_head(out: Path, role: str, init_from: Path, *extra: object) -> Path:
    assert nralns("train-head", *ROLE[role], *HEAD, "--init-from", init_from,
                  *extra, "-o", out) == 0
    return out

