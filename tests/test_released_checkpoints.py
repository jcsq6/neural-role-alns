"""The released solver checkpoints (optional).

Set ``NRALNS_TEST_CHECKPOINTS`` to the ``checkpoints/`` directory of the data download:
one directory ``s41`` ... ``s46`` per training run, each holding ``config.json``,
``checkpoints/ckpt_epoch0.pt``, ``portfolio_manifest.json`` and ``instrument_gates.json``.
The tests are skipped when it is unset. The comparison with the released result documents
also reads ``panels/`` and ``results/`` beside that directory and needs a CUDA device.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from pipeline import SOLVER_ROW
from support import (
    assert_feasible,
    load_checkpoint,
    nearest_neighbour,
    nralns,
    panel_instances,
    read_json,
    read_jsonl,
    solution_cost,
    tensors_equal,
)

from nralns.evaluation.checkpoint import load_run_config
from nralns.model import ALNSPolicy

ROOT = os.environ.get("NRALNS_TEST_CHECKPOINTS")
pytestmark = pytest.mark.skipif(not ROOT, reason="NRALNS_TEST_CHECKPOINTS is not set")

RUNS = (41, 42, 43, 44, 45, 46)
SOLVERS = [Path(ROOT) / f"s{d}" for d in RUNS] if ROOT else []
DATA = Path(ROOT).absolute().parent if ROOT else Path()      # panels/ and results/ of the download
FILES = ("config.json", "checkpoints/ckpt_epoch0.pt", "portfolio_manifest.json",
         "instrument_gates.json")

# The paper's architecture (ArchConfig's defaults): every module of the policy, the
# related head, repair head and controller included, in a fixed order.
N_TENSORS = 255
N_PARAMETERS = 3_035_296

# Fields of a released config.json that describe the original run rather than the
# evaluation, so the built-in solver configuration does not reproduce them:
# * ``cli`` and ``runtime.out_dir``: the original training command and its run directory;
#   no evaluation step reads them.
# * ``runtime.device``: ``"cuda:0"``, the device ``evaluate`` / ``equal-time`` fall back
#   to when ``--device`` is omitted. The built-in leaves it unset, so they fall back to
#   the best available device: CUDA's first device where the released value runs at all
#   (the same device and numbers), the CPU or MPS where ``"cuda:0"`` cannot run.
RUN_IDENTITY = (("cli",), ("runtime", "out_dir"), ("runtime", "device"))


def _without_run_identity(config: dict) -> dict:
    for path in RUN_IDENTITY:
        parent = config
        for key in path[:-1]:
            parent = parent[key]
        parent.pop(path[-1])
    return config


@pytest.mark.parametrize("solver", SOLVERS, ids=lambda p: p.name)
def test_download_layout(solver: Path) -> None:
    for name in FILES:
        assert (solver / name).is_file(), solver / name


@pytest.mark.parametrize("solver", SOLVERS, ids=lambda p: p.name)
def test_checkpoint_loads_strictly(solver: Path) -> None:
    config = load_run_config(solver)
    policy = ALNSPolicy(config.arch_config.to_arch_config())
    state = load_checkpoint(solver / "checkpoints" / "ckpt_epoch0.pt")["policy"]
    assert list(state) == list(policy.state_dict())
    assert len(state) == N_TENSORS
    policy.load_state_dict(state, strict=True)
    assert sum(p.numel() for p in policy.parameters()) == N_PARAMETERS


@pytest.mark.parametrize("solver", SOLVERS, ids=lambda p: p.name)
def test_assembly_writes_the_released_solver_configuration(solver: Path, tmp_path: Path) -> None:
    """``nralns assemble`` without ``--eval-config`` writes the configuration the released
    solver is evaluated under: every field the schema keeps (all that any command reads)
    equals the released ``config.json``'s, except the run identity above."""
    ckpt = solver / "checkpoints" / "ckpt_epoch0.pt"
    out = tmp_path / solver.name
    assert nralns("assemble", "--backbone", ckpt, "--intensifier", ckpt,
                  "--diversifier", ckpt, "--related", ckpt, "-o", out) == 0
    released = load_run_config(solver).model_dump(mode="json")
    built = load_run_config(out).model_dump(mode="json")
    assert released["runtime"]["device"] == "cuda:0" and built["runtime"]["device"] is None
    assert built["cli"] is None and built["runtime"]["out_dir"] is None
    assert _without_run_identity(built) == _without_run_identity(released)
    # The one key the schema reads and then drops: SA acceptance, the only rule implemented.
    assert read_json(solver / "config.json")["optimization"]["sa_accept"] is True
    assert "sa_accept" not in read_json(out / "config.json")["optimization"]
    # Assembled from the solver's own tensors: the same policy.
    assert tensors_equal(load_checkpoint(out / "checkpoints" / "ckpt_epoch0.pt")["policy"],
                         load_checkpoint(ckpt)["policy"])


def test_solver_improves_on_its_initial_solution(tmp_path: Path) -> None:
    panel = tmp_path / "panel.json"
    assert nralns("panel", "uniform", panel, "--panel-id", "N20", "--role",
                  "selection-coupled-development", "--panel-size", 1,
                  "--n-customers", 20, "--seed", 7) == 0
    out = tmp_path / "eval.json"
    dump = tmp_path / "routes.jsonl"
    torch.set_num_threads(1)
    assert nralns("evaluate", SOLVERS[0], "--epochs", 0, "--cells", "classical_slot_related",
                  "--role-temps", 0.4, 14.4, 1.0, "--budgets", 20, "--seeds", 1,
                  "--jobs", 1, "--rollout-devices", "cpu", "--device", "cpu",
                  "--panel-path", panel, "--no-job-cache", "--dump-best-routes", dump,
                  "--out", out) == 0
    (inst,) = panel_instances(panel)
    (record,) = [r for r in read_jsonl(dump) if r["row"].startswith(SOLVER_ROW)]
    assert_feasible(inst, record["routes"])
    assert record["cost"] <= solution_cost(inst, nearest_neighbour(inst)) * (1 + 1e-6)


def test_solver_reproduces_the_released_costs(tmp_path: Path) -> None:
    """Run 41's solver on T^50 (320 instances), rollout stream 0, 150 iterations of the
    2,000-iteration schedule, with the paper's arguments, against the released document.

    The released documents were computed on the GPU, whose random streams differ from the
    CPU's, so the test needs a CUDA device. The 320 instances advance in lockstep and share
    one random stream, so the whole panel is run (a two-instance prefix draws a different
    stream). On the paper's hardware and torch build the costs are the released ones; on
    another GPU, floating-point reduction order moves some trajectories (README,
    Determinism): on an RTX 3090 Ti 202 of the 320 costs equal the released ones exactly
    and the panel mean differs by 0.02%. The test therefore asserts agreement of the
    paired mean within four standard errors, and that a clear majority of instances
    reproduce exactly.
    """
    doc_path = DATA / "results" / "equal_iterations" / "T50" / "solver_s41.json"
    panel = DATA / "panels" / "H_203_50.json"
    if not (doc_path.is_file() and panel.is_file()):
        pytest.skip(f"no released results/ and panels/ beside {ROOT}")
    if not torch.cuda.is_available():
        pytest.skip("the released documents were computed with CUDA random streams; no CUDA device")
    row = "ckpt_epoch0+classical_slot_related+rt0.4_14.4_1.0"
    out = tmp_path / "eval.json"
    assert nralns("evaluate", SOLVERS[0], "--epochs", 0, "--cells", "classical_slot_related",
                  "--role-temps", 0.4, 14.4, 1.0, "--budgets", 150, "--panel-path", panel,
                  "--panel-size", 320, "--seeds", 1, "--window-unit-stats", "--jobs", 1,
                  "--rollout-devices", "cuda:0", "--device", "cuda:0", "--no-job-cache",
                  "--out", out) == 0
    released = read_json(doc_path)
    assert released["seeds"][0] == read_json(out)["seeds"][0]
    got = read_json(out)["per_instance"][row]["150"][0]
    want = released["per_instance"][row]["150"][0]
    assert len(got) == len(want) == 320
    diffs = torch.tensor(got, dtype=torch.float64) - torch.tensor(want, dtype=torch.float64)
    exact = int((diffs.abs() <= 1e-6 * torch.tensor(want, dtype=torch.float64)).sum())
    standard_error = float(diffs.std()) / len(want) ** 0.5
    assert abs(float(diffs.mean())) <= 4 * standard_error + 1e-9, (
        f"mean cost differs from the released document by {float(diffs.mean()):+.5f} "
        f"(standard error {standard_error:.5f}); {exact} of 320 costs equal exactly")
    assert exact > 160, f"only {exact} of 320 costs equal the released ones exactly"
