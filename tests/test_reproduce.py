"""``nralns reproduce``: every plan builds, every planned command line is accepted by its command's parser, the
documents the plans write are the ones the report step reads, and every command in README.md parses.

Nothing is executed: a command line is checked by running ``nralns.cli.main`` with ``argparse`` stopped right after
it has parsed the arguments. CPU only, a few seconds::

    uv run --with pytest pytest tests/test_reproduce.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from support import load_checkpoint, nralns, read_json, read_jsonl, untrained_solver

from nralns import cli
from nralns import reproduce as R

REPO = Path(__file__).resolve().parents[1]
LEVELS = ("results", "checkpoints", "scratch")


class Parsed(Exception):
    """Raised instead of running the command once its arguments are parsed."""

    def __init__(self, namespace: argparse.Namespace) -> None:
        self.namespace = namespace


def parse(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> argparse.Namespace:
    """Parse ``nralns <argv>`` with the command's own parser; nothing runs. Fails on a parser error."""
    original = argparse.ArgumentParser.parse_args

    def stop(self, args=None, namespace=None):
        raise Parsed(original(self, args, namespace))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop)
    try:
        rc = cli.main(argv)
    except Parsed as done:
        return done.namespace
    except SystemExit as exc:
        raise AssertionError(f"rejected (exit {exc.code}): nralns {shlex.join(argv)}") from None
    finally:
        monkeypatch.undo()
    raise AssertionError(f"no parser reached (rc {rc}): nralns {shlex.join(argv)}")


def context(tmp: Path, level: str, quick: bool = False, runs: tuple[int, ...] = R.RUNS) -> R.Context:
    return R.Context(level=level, results=str(tmp / "results"), checkpoints=str(tmp / "checkpoints"),
                     panels=str(tmp / "panels"), cvrplib=str(tmp / "cvrplib"), out=str(tmp / "out"), device="cpu",
                     runs=runs, quick=quick)


def all_plans(tmp: Path):
    for name in R.TARGETS:
        for level in LEVELS:
            for quick in (False, True):
                runs = (41,) if quick else R.RUNS
                yield name, level, quick, R.build_plan(name, context(tmp, level, quick, runs))


def literal(argv) -> list[str]:
    return [("0" * 64) if isinstance(a, R.Sha256) else a for a in argv]


# --------------------------------------------------------------------------------------------------------------------
def test_every_target_and_level_builds_a_plan(tmp_path):
    for name, level, quick, plan in all_plans(tmp_path):
        target = R.TARGETS[name]
        assert plan.target == name and plan.level == level
        for step in plan.steps:
            assert step.argv[0] in ("nralns", "mkdir", "cp"), step.argv
        reports = [s for s in plan.steps if s.command.startswith("report") and s.command != "report slim"
                   and s.command != "report time-limits"]
        if quick and level != "results" and target.checkpoints_ok and target.report:
            assert not reports and plan.stopped
            assert R.QUICK_SUFFIX in context(tmp_path, level, True).out
            assert R.QUICK_LABEL in R.plan_text(plan, context(tmp_path, level, True))
        if level == "results":
            reports = [s for s in plan.steps if s.command != "mkdir"]
            assert all(s.command.startswith("report") for s in reports)
            assert all(str(tmp_path / "results") in s.argv for s in reports)


def test_steps_that_can_be_skipped_do_not_share_an_output(tmp_path):
    """``--run`` skips a step whose outputs exist, so two steps that can be skipped must not declare the same output:
    the later one would never run (the three ``report time-limits`` keys of one limit record)."""
    for name, level, quick, plan in all_plans(tmp_path):
        owner: dict[str, tuple] = {}
        for step in plan.steps:
            if step.argv[0] == "mkdir" or step.command in R.NEVER_SKIPPED:
                continue
            for out in step.outputs:
                assert owner.setdefault(out, step.argv) == step.argv, (name, level, quick, out)


def test_printed_evaluate_outputs_stay_absolute(tmp_path, monkeypatch):
    """``evaluate`` resolves a relative --out / --job-cache / --dump-best-routes inside its run directory, so the
    printed form of a step keeps them absolute."""
    monkeypatch.chdir(tmp_path)
    for name, level, quick, plan in all_plans(tmp_path):
        for step in plan.steps:
            if step.command != "evaluate":
                continue
            words = shlex.split(step.shell())
            for flag in R.RUN_DIRECTORY_RELATIVE:
                if flag in words:
                    assert os.path.isabs(words[words.index(flag) + 1]), (name, level, step.shell())


def _ancestors(path: str) -> set[str]:
    out = set()
    while path not in out and path != os.path.dirname(path):
        out.add(path)
        path = os.path.dirname(path)
    return out


def test_every_output_directory_is_created_by_an_earlier_step(tmp_path):
    """Every file a step writes goes into a directory that an earlier step created: the plan's leading
    ``mkdir -p``, or the run directory a training or assembly command creates itself. No ``mkdir`` creates a
    directory that assemble or splice-repair must create (they refuse an existing one)."""
    for name, level, _quick, plan in all_plans(tmp_path):
        made: set[str] = set()
        for step in plan.steps:
            if step.command == "mkdir":
                for d in step.outputs:
                    made |= _ancestors(d)
                continue
            if step.command in ("assemble", "splice-repair"):
                flag = "-o" if step.command == "assemble" else "--output-dir"
                assert str(step.argv[step.argv.index(flag) + 1]) not in made, (name, level, step.shell())
            for o in step.outputs:
                if step.command in R.OWN_DIRECTORY:      # creates its run directory and the parents
                    made |= _ancestors(os.path.dirname(o))
                else:
                    assert os.path.dirname(o) in made, (name, level, step.shell())


def test_results_plan_with_a_figure_runs_into_a_fresh_directory(tmp_path, monkeypatch):
    """``reproduce convergence --run`` (the default ``--from results``) writes its figure into an output directory
    that does not exist yet. The report commands are replaced by a stand-in that writes each declared output, so the
    test needs no result data; the plan's own file operations run as they are."""
    calls = []

    def stand_in(argv, cwd=None, env=None):
        step = next(s for s in plan.steps if s.argv[1:] == tuple(argv[3:]))
        for o in step.outputs:
            assert os.path.isdir(os.path.dirname(o)), o
            Path(o).write_text("figure")
        calls.append(argv[3:])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(R.subprocess, "run", stand_in)
    ctx = context(tmp_path, "results")
    ctx.out = str(tmp_path / "fresh" / "out")
    plan = R.build_plan("convergence", ctx)
    assert R.run_plan(plan) == 0
    assert len(calls) == 2 and (tmp_path / "fresh" / "out" / "convergence_t100.pdf").is_file()


def test_convergence_on_the_released_data(tmp_path, monkeypatch):
    """The same plan on the released result data: Figure 2 and the 90 % milestones."""
    pytest.importorskip("matplotlib", reason="the `plot` extra (matplotlib) is not installed")
    if not (REPO / "results" / "equal_iterations" / "T100").is_dir():
        pytest.skip("results/ is absent: the released result data is not in place")
    monkeypatch.chdir(tmp_path)
    assert R.main(["convergence", "--results", str(REPO / "results"), "--out", "fresh/out", "--run"]) == 0
    assert (tmp_path / "fresh" / "out" / "convergence_t100.pdf").stat().st_size > 0


def test_list_names_the_paper_elements_only():
    lines = R.list_text().splitlines()
    for name, t in R.TARGETS.items():
        (line,) = [x for x in lines if x.startswith(name + " ")]
        assert line.split() == [name, *t.element.split(), *t.title.split()]
    assert not any(t.needs and t.needs in R.list_text() for t in R.TARGETS.values())


def test_plan_shows_needs_and_cost(tmp_path):
    ctx = context(tmp_path, "checkpoints")
    text = R.plan_text(R.build_plan("time", ctx), ctx)
    assert R.TARGETS["time"].needs in text and R.TARGETS["time"].cost in text


def test_one_step_intensifier_training_runs_on_the_device(tmp_path):
    """The warm start's one-step-reward intensifier training ran on the GPU in the paper (``--device``); every other
    head training ran on CPU."""
    ctx = R.Context(level="scratch", out=str(tmp_path / "out"), device="cuda:0", runs=(41,))
    trainings = [s for s in R.build_plan("schemes", ctx).steps if s.command == "train-head"]
    one_step = [s for s in trainings if "--horizon-reward" not in s.argv]
    assert len(one_step) == 1 and "30000" in one_step[0].argv
    for s in trainings:
        assert s.argv[s.argv.index("--device") + 1] == ("cuda:0" if s in one_step else "cpu")
    assert "GPU" in R.TARGETS["schemes"].scope


def test_paths_print_relative_to_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert R.display_path(str(tmp_path / "a" / "b.json")) == os.path.join("a", "b.json")
    assert R.display_path("/elsewhere/b.json") == "/elsewhere/b.json"
    assert R.display_path("--flag") == "--flag"
    step = R.Step(("nralns", "report", "slim", "--out", str(tmp_path / "x")), cwd=str(tmp_path / "full"))
    assert step.shell() == f"(cd full && nralns report slim --out {tmp_path / 'x'})"


def test_runs_subset_stops_before_report(tmp_path):
    plan = R.build_plan("headline", context(tmp_path, "checkpoints", runs=(42,)))
    assert plan.stopped and not any(s.command == "report table" for s in plan.steps)
    assert all("s41" not in str(a) for s in plan.steps for a in s.argv)


def test_every_planned_command_parses(tmp_path, monkeypatch):
    seen: set[tuple[str, ...]] = set()
    for _name, _level, _quick, plan in all_plans(tmp_path):
        for step in plan.steps:
            if step.argv[0] != "nralns":
                continue
            argv = literal(step.argv[1:])
            # one representative per flag shape (paths and numbers vary across runs)
            shape = tuple(a for a in argv if a.startswith("-")) + (step.command,)
            if shape in seen:
                continue
            seen.add(shape)
            ns = parse(argv, monkeypatch)
            if step.command == "train-head":
                from nralns.training.heads import config_from_args
                assert config_from_args(ns).errors() == [], argv
    assert len(seen) > 40


def test_capacity_tolerance_only_on_the_xml100_classical_repair_steps(tmp_path):
    """``--capacity-tolerance-q`` is on every XML100 step whose repair is classical (evaluate, the LDxCR timing and
    the equal-time regret-2 runs) and on nothing else: not on HGS, not on the calibration, not on another panel.
    No step uses ``--capacity-tolerance-q-initial``."""
    flagged: set[str] = set()
    for name, level, _quick, plan in all_plans(tmp_path):
        for step in plan.steps:
            argv = [str(a) for a in step.argv]
            assert "--capacity-tolerance-q-initial" not in argv, (name, level, argv)
            if argv[0] != "nralns" or step.command not in ("evaluate", "equal-time", "hgs"):
                continue
            panel = os.path.basename(argv[argv.index("--panel-path") + 1])
            on_xml100 = panel == f"{R.XML100}.json"
            classical_repair = step.command == "evaluate" or "--arm" in argv and (
                argv[argv.index("--arm") + 1] == "classical" or argv[argv.index("--cell") + 1] == "LDxCR")
            assert ("--capacity-tolerance-q" in argv) == (on_xml100 and classical_repair), (name, level, argv)
            if on_xml100 and classical_repair:
                flagged.add(step.note)
    assert flagged == {"XML100.solver", "XML100.regret2", "XML100.portfolio", "timing.XML100", "regret2.XML100",
                       "sensitivity.XML100.ours", "sensitivity.XML100.regret2"}


def test_one_xml100_panel_everywhere(tmp_path):
    """Every plan, the help and the tables name one XML100 evaluation panel, ``R.XML100``, and the panels target
    builds it from the solutions archive."""
    texts = [R.list_text(), R.build_parser().format_help(), repr(R.DOCS), repr(R.TARGETS), repr(R.PANELS),
             repr(R.CALIBRATION)]
    for name, level, quick, plan in all_plans(tmp_path):
        texts.append(R.plan_text(plan, context(tmp_path, level, quick, (41,) if quick else R.RUNS)))
    assert {m for t in texts for m in re.findall(r"XML100_S\d\w*", t)} == {R.XML100}
    assert R.PANELS[R.XML100] == "xml100" and R.CALIBRATION["XML100"][1] == (R.XML100,)
    plan = R.build_plan("panels", context(tmp_path, "scratch"))
    (xml,) = [s for s in plan.steps if s.command == "panel xml100"]
    assert xml.outputs == (os.path.join(str(tmp_path / "out"), "panels", f"{R.XML100}.json"),)


# Flags the paper's commands passed that this release removed: the behaviour left is the one the paper's value
# selected.
def test_paper_values_behind_removed_flags():
    """Defaults that replaced a flag: ``hgs --warmup-solves 1 --time-limit-rule constant-record``; evaluate's uniform
    selector and budget ladder; pretraining's schedule, optimizer and architecture; head training's."""
    from nralns.evaluation import paired
    from nralns.references import hgs
    from nralns.training import heads, pretrain

    assert hgs._WARMUP_SOLVES == 1 and hgs._TIME_LIMIT_RULE == "constant-record"
    ev = paired.build_parser().parse_args(["run", "--cells", "classical_both", "--panel-path", "p.json"])
    assert ev.selectors == ["uniform"] and ev.budgets == [150, 500, 2000]
    p0 = pretrain.build_parser().parse_args([])
    assert (p0.steps_per_epoch, p0.batch_size, p0.val_size, p0.n_samples, p0.lr, p0.arm_dropout, p0.grad_clip,
            p0.sample_temp, p0.anchor_coef, p0.anchor_decay_steps) == (100, 24, 512, 8, 1e-4, 0.1, 1.0, 1.0, 1.0, 300.0)
    assert p0.samples == [(20, 0.5), (50, 0.3), (100, 0.2)]
    assert (p0.d, p0.n_heads, p0.d_e, p0.ff_width, p0.L_s, p0.L_d, p0.k, p0.lap_dim, p0.repair_exact_topk) == \
        (128, 8, 32, 512, 4, 2, 12, 16, 2)
    st = heads.build_parser().parse_args([])
    assert (st.samples, st.lr, st.grad_clip, st.n_customers, st.plateau_window, st.sa_tau0, st.sa_tau_end,
            st.sa_horizon) == (8, 1e-4, 1.0, 100, 50, 0.02, 0.001, 2000)
    assert st.depths == [0, 50, 200, 500, 1000, 2000]


def test_paper_values_behind_removed_evaluation_flags(tmp_path):
    """``evaluate --no-classical --selector-granularity head_bucket --frac-horizon deploy``: the document holds only
    the requested cells, records the head-and-bucket selection units, and every budget is a best-so-far read of one
    run annealed over the deploy horizon, so a run to budget 50 reads the costs a run to budget 100 reads at 50."""
    from test_pinned_costs import CELLS, PANEL, RECORDED

    panel = tmp_path / "panel.json"
    assert nralns("panel", "uniform", panel, *PANEL) == 0
    out = tmp_path / "eval.json"
    assert nralns("evaluate", untrained_solver(tmp_path / "solver"), *CELLS, "--budgets", 50,
                  "--panel-path", panel, "--out", out) == 0
    doc = read_json(out)
    assert set(doc["per_instance"]) == set(RECORDED)
    assert doc["frac_horizon"] == "deploy" and doc["selection"]["granularity"] == "head_bucket"
    for row, by_budget in RECORDED.items():
        for costs, recorded in zip(doc["per_instance"][row]["50"], by_budget["50"], strict=True):
            assert costs == pytest.approx(recorded, rel=1e-6)


def test_paper_values_behind_removed_equal_time_flags(tmp_path):
    """``equal-time --arm learned --cell LDxCR --classical-slots 2``: the related slot runs classical Shaw removal."""
    from test_pinned_costs import PANEL

    panel = tmp_path / "panel.json"
    assert nralns("panel", "uniform", panel, *PANEL) == 0
    out = tmp_path / "learned.json"
    assert nralns("equal-time", "--arm", "learned", "--label", "solver", "--cell", "LDxCR", "--epoch", 0,
                  "--budget", 2, "--reading-seeds", 0, "--device", "cpu", "--rollout-devices", "cpu",
                  "--run-dir", untrained_solver(tmp_path / "solver"), "--panel-path", panel,
                  "--panel-size", 1, "--out", out) == 0
    assert read_json(out)["invocation"]["classical_slots"] == [2]


def test_paper_values_behind_removed_head_training_flags(head_runs):
    """``train-head --reward signed --horizon-continuation classical``: the one-step reward is the signed cost drop
    (not floored at zero, not a rank), and the H-step return continues with the classical operators."""
    from nralns.training.heads import HeadTrainer

    trainer = SimpleNamespace(pool=SimpleNamespace(pool_repair_costs=lambda tasks: [[[11.0, 13.0], [9.0, 9.0]]]),
                              _payload=lambda inst: None)
    state = SimpleNamespace(inst=None, routes=[], cost=10.0, init_cost=20.0)
    assert HeadTrainer._one_step_g(trainer, [state], [[[1], [2]]]) == [[-0.1, 0.05]]
    for run in head_runs.values():
        rows = [r for r in read_jsonl(run / "stats.jsonl") if "probe_rH_continuation" in r]
        assert rows and {r["probe_rH_continuation"] for r in rows} == {"classical"}


def test_paper_values_behind_removed_pretraining_flags(pretrain_run):
    """``pretrain --no-val-best-of-k --depth-mix 0:1.0 --depth-bank-size 256 --depth-val-per-depth 64
    --delta-noise 0.0 --no-legacy-repair --no-compile``: fresh constructions only (no state bank and no per-depth
    validation), no best-of-K validation, the current repair architecture, eager execution."""
    keys = {k for r in read_jsonl(pretrain_run / "stats.jsonl") for k in r}
    assert keys and not [k for k in keys if "depth" in k or "best_of_k" in k or "bok" in k]
    config = read_json(pretrain_run / "config.json")
    flat = json.dumps(config)
    for removed in ("depth_mix", "depth_bank", "val_best_of_k", "delta_noise", "legacy_repair", "compile"):
        assert removed not in flat


def test_paper_values_behind_removed_execution_flags():
    """Execution-only flags of the paper's head trainings (``--collect-devices --collect-threads --val-device
    --val-threads --step-ckpt-every``) did not change a result; the release has the one execution path."""
    from nralns.training import heads

    for flag in ("--collect-devices", "--collect-threads", "--val-device", "--val-threads", "--step-ckpt-every"):
        _, unknown = heads.build_parser().parse_known_args([flag, "1"])
        assert unknown == [flag, "1"]


def test_paper_values_behind_removed_splice_flags(solver_dir, backbone_ckpt, tmp_path):
    """``ckpt_splice --component repair_head --output-checkpoint-name ckpt_epoch0.pt``: the splice replaces exactly the
    repair head and writes the solver checkpoint ``ckpt_epoch0.pt``."""
    import hashlib

    base = solver_dir / "checkpoints" / "ckpt_epoch0.pt"
    out = tmp_path / "spliced"
    assert nralns("splice-repair", "--base-checkpoint", base, "--donor-checkpoint", backbone_ckpt,
                  "--donor-sha256", hashlib.sha256(backbone_ckpt.read_bytes()).hexdigest(),
                  "--output-dir", out) == 0
    spliced = load_checkpoint(out / "checkpoints" / "ckpt_epoch0.pt")["policy"]
    donor, before = load_checkpoint(backbone_ckpt)["policy"], load_checkpoint(base)["policy"]
    assert list(spliced) == list(before)
    for key, tensor in spliced.items():
        source = donor if key.startswith("repair_head.") else before
        assert torch.equal(tensor, source[key]), key


# --------------------------------------------------------------------------------------------------------------------
def produced(tmp: Path, level: str = "checkpoints") -> set[str]:
    """Release paths (relative to the data root) of every document the plans write."""
    out: set[str] = set()
    for name in R.TARGETS:
        ctx = context(tmp, level)
        root = os.path.join(ctx.out, "results")
        for step in R.build_plan(name, ctx).steps:
            if step.command == "mkdir":
                continue
            for o in step.outputs:
                if o.startswith(root + os.sep) and not o.startswith(os.path.join(root, "full_docs") + os.sep):
                    out.add(os.path.relpath(o, root))
    return out


def test_slim_keeps_the_release_names(tmp_path):
    """Equal-time and HGS documents are slimmed under their own names: ``report slim`` reads their kind."""
    plan = R.build_plan("hgs", context(tmp_path, "checkpoints"))
    (slim,) = [s for s in plan.steps if s.command == "report slim"]
    docs = [str(a) for a in slim.argv[slim.argv.index("--") + 1:]]
    assert "equal_time/timing/T100_s41.json" in docs and "external/hgs/T100_s1e6.json" in docs
    assert {os.path.relpath(o, os.path.join(context(tmp_path, "checkpoints").out, "results"))
            for o in slim.outputs} == set(docs)


def report_inputs() -> set[str]:
    """What the report subcommands read under --data-root (their own path tables), NLNS excluded."""
    from nralns.report import equal_time, reference_gaps, shaw_removal, tables
    from nralns.report.common import SEEDS
    from nralns.report.readers import learned_repair, time_limits

    paths = {tables.T_RECORD}
    for key, panel in tables.PANELS.items():
        if key.startswith("ALTR"):
            continue
        for role in panel.roles.values():
            for d in SEEDS:
                paths |= {p for p, _row in role(d)}
        for pid in panel.timed:
            paths |= {f"equal_time/timing/{tables.TIMING_NAME.get(pid, pid)}_s{d}.json" for d in SEEDS}
    paths |= {f"{shaw_removal.DIR}/shaw_removal_s{d}.json" for d in SEEDS}
    paths |= {os.path.join(reference_gaps.X_DUMPS, f) for f in reference_gaps.x_dump_files()}
    paths |= {f"equal_time/sensitivity/{k}_s{d}.json" for k in ("ours", "regret2", "grants") for d in SEEDS}
    paths |= {f"full_docs/{p}" for p in equal_time.inputs()}
    paths |= set(time_limits.inputs("n100") + time_limits.inputs("n200") + time_limits.inputs("XML100"))
    paths |= {f"learned_repair/{k}_s{d}.json" for k in ("solver", "classical_destroy") for d in SEEDS}
    paths |= {f"learned_repair/timing/{c}_s{d}.json" for c in learned_repair.CELLS for d in SEEDS}
    return paths


def test_plans_write_what_the_report_reads(tmp_path):
    made = produced(tmp_path)
    full = {f"full_docs/{p}" for p in produced_full(tmp_path)}
    missing = sorted(report_inputs() - made - full)
    assert not missing, missing


def produced_full(tmp: Path) -> set[str]:
    out: set[str] = set()
    for name in R.TARGETS:
        ctx = context(tmp, "checkpoints")
        root = os.path.join(ctx.out, "results", "full_docs")
        for step in R.build_plan(name, ctx).steps:
            out |= {os.path.relpath(o, root) for o in step.outputs if o.startswith(root + os.sep)}
    return out


def manifest() -> dict | None:
    """The manifest of the released result data, if the data is in place."""
    p = REPO / "results" / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else None


# documents the plans write that the released data has no slot for (the paper's numbers are archived reads; the
# n > 500 X route dumps are written as in the paper but no reader uses them)
EXTRA = re.compile(r"^(selectors/|polish/|equal_time/grants/|equal_time/calibration/grants_|"
                   r"learned_repair/timing/grants_|panels/|equal_iterations/X/routes/routes_.*_X_S3[ab]\.jsonl$)")


def test_release_paths_match_the_manifest(tmp_path):
    m = manifest()
    if m is None:
        pytest.skip("results/manifest.json is absent: the released result data is not in place")
    released = {f["release_path"].removeprefix("results/") for f in m["files"]}
    released |= {i["release_path"].removeprefix("results/") for n in m.get("not_local", []) for i in n["inputs"]}
    released = {p.removeprefix("full_docs/") for p in released}
    made = produced(tmp_path)
    unknown = sorted(p for p in made if p not in released and not EXTRA.match(p))
    assert not unknown, unknown
    evaluated = {p for p in released if p.startswith(("equal_iterations/", "schemes/", "equal_time/", "external/hgs/",
                                                      "learned_repair/"))
                 and "nlns_test_set" not in p and "timing/nlns_" not in p}
    assert not sorted(evaluated - made - produced_full(tmp_path)), sorted(evaluated - made)


# --------------------------------------------------------------------------------------------------------------------
def readme_commands() -> list[list[str]]:
    """Every `nralns ...` command line in the README's code blocks (continuation lines joined, comments dropped)."""
    text = (REPO / "README.md").read_text()
    cmds = []
    for lang, block in re.findall(r"^```(\w*)\n(.*?)^```", text, flags=re.S | re.M):
        if lang not in ("", "bash", "sh", "console"):
            continue
        joined = re.sub(r"\\\n\s*", " ", block)
        for line in joined.splitlines():
            line = line.split(" #", 1)[0].strip()
            for prefix in ("uv run nralns ", "nralns "):
                if line.startswith(prefix):
                    cmds.append(shlex.split(line[len(prefix):]))
    return cmds


def test_readme_commands_parse(monkeypatch):
    cmds = readme_commands()
    assert len(cmds) >= 10
    for argv in cmds:
        if argv[0] in ("-h", "--help") or "--help" in argv or argv == ["reproduce"] or "--list" in argv:
            continue
        ns = parse(argv, monkeypatch)
        if argv[0] == "train-head":
            from nralns.training.heads import config_from_args
            assert config_from_args(ns).errors() == [], argv
        if argv[0] == "reproduce":
            R.build_plan(ns.target, R.Context(level=ns.level, runs=tuple(ns.runs), quick=ns.quick))
