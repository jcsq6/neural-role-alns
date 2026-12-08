"""Session fixtures: one tiny pipeline (pretraining -> head training -> assembly -> panel ->
evaluation), built once through the ``nralns`` command line and shared by the tests.

Sizes and arguments are in :mod:`pipeline`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from pipeline import EVALUATE, PANEL, ROLE, pretrain, train_head
from support import nralns


@pytest.fixture(scope="session", autouse=True)
def _one_intra_op_thread() -> None:
    # CPU training is bitwise reproducible with one intra-op thread; a multi-threaded
    # reduction in the backward may sum in a different order from run to run.
    torch.set_num_threads(1)


@pytest.fixture(scope="session")
def work(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("pipeline")


@pytest.fixture(scope="session")
def pretrain_run(work: Path) -> Path:
    """A finished 2-epoch pretraining run."""
    return pretrain(work / "pretrain", "--epochs", 2)


@pytest.fixture(scope="session")
def backbone_ckpt(pretrain_run: Path) -> Path:
    """The pretraining checkpoint the destroy heads are trained on."""
    return pretrain_run / "checkpoints" / "ckpt_best.pt"


@pytest.fixture(scope="session")
def head_runs(work: Path, backbone_ckpt: Path) -> dict[str, Path]:
    """One finished 2-update run per destroy role, both on ``backbone_ckpt``."""
    return {role: train_head(work / role, role, backbone_ckpt, "--updates", 2)
            for role in ROLE}


@pytest.fixture(scope="session")
def solver_dir(work: Path, backbone_ckpt: Path, head_runs: dict[str, Path]) -> Path:
    """The assembled solver: the pretrained backbone with the two trained heads (the
    related slot, which the solver fills with classical Shaw removal, keeps the
    pretraining checkpoint's untrained head). The assembly writes the paper's solver
    configuration (search settings, validation stream) with the backbone's architecture."""
    out = work / "solver"
    assert nralns("assemble", "--backbone", backbone_ckpt,
                  "--intensifier", head_runs["intensifier"] / "checkpoints" / "ckpt_last.pt",
                  "--diversifier", head_runs["diversifier"] / "checkpoints" / "ckpt_last.pt",
                  "--related", backbone_ckpt, "-o", out) == 0
    return out


@pytest.fixture(scope="session")
def panel(work: Path) -> Path:
    path = work / "panel.json"
    assert nralns("panel", "uniform", path, *PANEL, "--seed", 5) == 0
    return path


@pytest.fixture(scope="session")
def evaluation(work: Path, solver_dir: Path, panel: Path) -> Path:
    """The evaluation document (with its job cache and best-route dump beside it)."""
    out = work / "eval" / "eval.json"
    assert nralns("evaluate", solver_dir, *EVALUATE, "--panel-path", panel,
                  "--dump-best-routes", out.with_suffix(".routes.jsonl"), "--out", out) == 0
    return out
