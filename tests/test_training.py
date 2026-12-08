"""Training: backbone pretraining, per-role head training and assembly of the solver.

The heads are trained on a frozen backbone, one role at a time; the solver is assembled
from the backbone and the two heads (Section 3.7). The tests check that every step
writes its run directory, that a run resumed from a checkpoint is reproducible, and
that each step changes exactly the parameters it owns.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest
import torch
from pipeline import HEAD_INDEX, ROLE, pretrain, train_head
from support import (
    assert_refused,
    load_checkpoint,
    nralns,
    read_json,
    read_jsonl,
    tensors_equal,
)

from nralns.evaluation.checkpoint import load_run_config
from nralns.training.config import ArchRunConfig, solver_run_config

HEAD_PREFIXES = ("destroy_heads.0.", "destroy_heads.1.", "destroy_heads.2.")


def policy(path: Path) -> dict[str, torch.Tensor]:
    return load_checkpoint(path)["policy"]


def changed_tensors(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> set[str]:
    assert list(a) == list(b)
    return {k for k in a if not torch.equal(a[k], b[k])}


def optimizer_tensors(state: dict) -> list[torch.Tensor]:
    return [v for s in state["state"].values() for v in s.values()]


# ---------------------------------------------------------------------------
# Pretraining
# ---------------------------------------------------------------------------
def test_pretraining_writes_its_run_directory(pretrain_run: Path) -> None:
    config = read_json(pretrain_run / "config.json")
    assert config["phase"] == 0 and config["training"]["epochs"] == 2
    assert config["cli"].startswith("nralns pretrain ")
    rows = read_jsonl(pretrain_run / "stats.jsonl")
    assert [(r["epoch"], r["step"]) for r in rows if r["kind"] == "step"] == [
        (0, 0), (0, 1), (1, 0), (1, 1)]
    assert [r["epoch"] for r in rows if r["kind"] == "val"] == [0, 1]
    ckpts = sorted(p.name for p in (pretrain_run / "checkpoints").glob("*.pt"))
    assert ckpts == ["ckpt_best.pt", "ckpt_epoch0.pt", "ckpt_epoch1.pt", "ckpt_last.pt"]
    last = load_checkpoint(pretrain_run / "checkpoints" / "ckpt_last.pt")
    assert last["epoch"] == 1
    assert read_json(pretrain_run / "summary.json")["epochs"] == 2


def test_pretraining_trains_only_backbone_and_repair_head(pretrain_run: Path) -> None:
    ck = pretrain_run / "checkpoints"
    changed = changed_tensors(policy(ck / "ckpt_epoch0.pt"), policy(ck / "ckpt_epoch1.pt"))
    assert changed
    assert {k.split(".", 1)[0] for k in changed} <= {"backbone", "repair_head"}


def test_pretraining_resume(pretrain_run: Path, tmp_path: Path) -> None:
    """``--resume`` restores the policy and the optimizer from the last checkpoint and
    continues the absolute step schedule; the training generator restarts from
    ``--seed``, so the resumed epoch draws the batches epoch 0 drew. A resumed run is
    therefore reproducible, but it is not the uninterrupted run."""
    straight = pretrain_run
    runs = [pretrain(tmp_path / f"cut{i}", "--epochs", 1) for i in range(2)]
    for run in runs:
        assert nralns("pretrain", "--resume", run, "--epochs", 2) == 0

    cut, again = (run / "checkpoints" for run in runs)
    ref = straight / "checkpoints"
    # Epoch 0 is the uninterrupted run's, bit for bit.
    assert tensors_equal(policy(cut / "ckpt_epoch0.pt"), policy(ref / "ckpt_epoch0.pt"))
    # Resuming is deterministic.
    a, b = load_checkpoint(cut / "ckpt_last.pt"), load_checkpoint(again / "ckpt_last.pt")
    assert a["epoch"] == b["epoch"] == 1
    assert tensors_equal(a["policy"], b["policy"])
    assert all(torch.equal(x, y) for x, y in zip(optimizer_tensors(a["optimizer"]),
                                                  optimizer_tensors(b["optimizer"])))
    # The optimizer state continues: Adam has taken 2 epochs x 2 steps.
    assert {float(s["step"]) for s in a["optimizer"]["state"].values()} == {4.0}

    rows = read_jsonl(runs[0] / "stats.jsonl")
    steps = [r for r in rows if r["kind"] == "step"]
    straight_steps = [r for r in read_jsonl(straight / "stats.jsonl") if r["kind"] == "step"]
    assert [(r["epoch"], r["step"]) for r in steps] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert [r["epoch"] for r in rows if r["kind"] == "val"] == [0, 1]
    # Absolute-step schedule: the cost-anchor weight of every step equals the straight run's.
    assert [r["anchor_lambda"] for r in steps] == [r["anchor_lambda"] for r in straight_steps]
    # The restarted generator trains epoch 1 on other batches than the straight run's.
    assert not tensors_equal(policy(cut / "ckpt_epoch1.pt"), policy(ref / "ckpt_epoch1.pt"))


# ---------------------------------------------------------------------------
# Head training
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("role", ROLE)
def test_head_training_changes_only_its_head(role: str, head_runs: dict[str, Path],
                                             backbone_ckpt: Path) -> None:
    run = head_runs[role]
    ck = run / "checkpoints"
    first, last = load_checkpoint(ck / "ckpt_update0.pt"), load_checkpoint(ck / "ckpt_last.pt")
    owned = HEAD_PREFIXES[HEAD_INDEX[role]]
    assert last["update"] == 2 and last["stage"]["trained_prefixes"] == [owned]

    changed = changed_tensors(first["policy"], last["policy"])
    assert changed and all(k.startswith(owned) for k in changed)
    # The backbone is the pretraining checkpoint's; the repair head never trains.
    assert tensors_equal(last["policy"], policy(backbone_ckpt), "backbone.")
    assert tensors_equal(last["policy"], first["policy"], "repair_head.")

    assert read_json(run / "config.json")["stage_config"]["mode"] == role
    probes = [r for r in read_jsonl(run / "stats.jsonl") if r["kind"] == "probe"]
    assert [r["update"] for r in probes] == [0, 1, 2]


@pytest.mark.parametrize("role", ROLE)
def test_head_training_resume_equals_uninterrupted(role: str, head_runs: dict[str, Path],
                                                   backbone_ckpt: Path, tmp_path: Path) -> None:
    cut = train_head(tmp_path / role, role, backbone_ckpt, "--updates", 1)
    # The device is not stored with the run: resume on the device the run trained on.
    assert nralns("train-head", "--resume", cut, "--updates", 2, "--device", "cpu",
                  "--eval-workers", 0) == 0

    a = load_checkpoint(cut / "checkpoints" / "ckpt_last.pt")
    b = load_checkpoint(head_runs[role] / "checkpoints" / "ckpt_last.pt")
    assert a["update"] == b["update"] == 2
    assert tensors_equal(a["policy"], b["policy"])
    assert all(torch.equal(x, y) for x, y in zip(optimizer_tensors(a["optimizer"]),
                                                  optimizer_tensors(b["optimizer"])))
    assert torch.equal(a["train_generator_state"], b["train_generator_state"])


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def test_assembled_solver_takes_each_part_from_its_donor(
        solver_dir: Path, head_runs: dict[str, Path], backbone_ckpt: Path) -> None:
    ck = solver_dir / "checkpoints"
    assert (ck / "ckpt_best.pt").read_bytes() == (ck / "ckpt_epoch0.pt").read_bytes()
    solver = policy(ck / "ckpt_epoch0.pt")
    backbone = policy(backbone_ckpt)
    donors = {
        "destroy_heads.0.": policy(head_runs["intensifier"] / "checkpoints" / "ckpt_last.pt"),
        "destroy_heads.1.": policy(head_runs["diversifier"] / "checkpoints" / "ckpt_last.pt"),
        "destroy_heads.2.": backbone,
    }
    for prefix, donor in donors.items():
        assert tensors_equal(solver, donor, prefix), prefix
    assert list(solver) == list(backbone)
    rest = [k for k in solver if not k.startswith(HEAD_PREFIXES)]
    assert all(torch.equal(solver[k], backbone[k]) for k in rest)
    manifest = read_json(solver_dir / "portfolio_manifest.json")
    assert set(manifest["sources"]) == {"stage_a", "intensifier", "diversifier", "related"}


def test_assembly_writes_the_solver_configuration(solver_dir: Path,
                                                  backbone_ckpt: Path) -> None:
    config = load_run_config(solver_dir)          # a solver run: "phase": 1
    arch = ArchRunConfig.model_validate(load_checkpoint(backbone_ckpt)["config"])
    assert config == solver_run_config(arch)
    assert config.arch_config == arch
    record = read_json(solver_dir / "portfolio_manifest.json")["eval_config"]
    assert record["source"] == "built-in"
    assert record["sha256"] == hashlib.sha256((solver_dir / "config.json").read_bytes()).hexdigest()


def test_assemble_check_passes(solver_dir: Path, tmp_path: Path) -> None:
    copy = tmp_path / "solver"          # the check writes its record into the directory
    shutil.copytree(solver_dir, copy)
    assert nralns("assemble-check", copy, "--device", "cpu") == 0
    gates = read_json(copy / "instrument_gates.json")
    assert gates["verdict"] == "PASS"
    assert {g["verdict"] for g in gates["gates"].values()} == {"PASS"}


def test_donor_from_another_backbone_is_refused(
        work: Path, head_runs: dict[str, Path], backbone_ckpt: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    other = pretrain(work / "pretrain_seed1", "--epochs", 1, "--seed", 1)
    foreign = train_head(work / "intensifier_seed1", "intensifier",
                         other / "checkpoints" / "ckpt_best.pt", "--updates", 1)
    out = work / "refused"
    status = nralns(
        "assemble", "--backbone", backbone_ckpt,
        "--intensifier", foreign / "checkpoints" / "ckpt_last.pt",
        "--diversifier", head_runs["diversifier"] / "checkpoints" / "ckpt_last.pt",
        "--related", backbone_ckpt, "-o", out)
    assert status == 2
    assert_refused(capsys, "nralns assemble", "backbone must stay frozen")
    assert not out.exists()
