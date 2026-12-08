"""``nralns reproduce``: the commands that reproduce one element of the paper.

    nralns reproduce                          # the list of paper elements (same as --list)
    nralns reproduce headline                 # print the plan: report Table 5 from the released result data
    nralns reproduce headline --from checkpoints --checkpoints checkpoints --panels panels --out repro
    nralns reproduce headline --from checkpoints ... --run    # execute the plan, stopping at the first failure
    nralns reproduce training --from scratch --runs 41        # one training run of the paper's pipeline

A plan is an ordered list of ``nralns ...`` command lines (plus a few file operations, printed as the shell commands
they perform). It is built from the tables below: which documents each paper element reads, and for each document the
command and arguments that produced it in the paper. Three starting points (``--from``):

* ``results`` (default): only ``nralns report ...`` on the released result data (``--results``).
* ``checkpoints``: the evaluation commands, with the paper's arguments, on the six released solver checkpoints
  (``--checkpoints``) and the panels (``--panels``); the documents are written under ``--out`` in the layout of the
  released result data (``<out>/results/...``, unslimmed documents under ``<out>/results/full_docs/``), then the report
  step reads them with ``--data-root <out>/results``.
* ``scratch``: additionally the panels that are generated rather than downloaded and the training pipeline of each
  training run (pretrain -> train-head intensifier and diversifier -> assemble -> assemble-check); the evaluation then
  reads the assembled solvers under ``<out>/checkpoints``.

``--device``, ``--workers``, ``--runs`` and ``--out`` change where and how wide the commands run, not their results
(``--workers`` is the number of worker processes; for the equal-time commands it is part of the execution pin the time
limits are calibrated for). ``--quick`` is a reduced functional check (a few instances, one rollout stream, one training
run, short budgets); it is NOT the paper's protocol, says so in the plan and in its output directory name, and stops
before the report step, whose readers need every training run at the paper's budgets.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace

RUNS = (41, 42, 43, 44, 45, 46)            # the six training runs, named by their destroy-head seed
PRETRAIN_SEED_OFFSET = 61                  # run d's backbone pretraining seed is d + 61 (102..107)
ROLE_TEMPS = ("--role-temps", "0.4", "14.4", "1.0")   # the deployed role temperatures (diversifier 14.4)
BUDGETS = (150, 500, 2000)                 # budgets read on the n=100 panels
LADDER = (150, 250, 500, 1000, 2000)       # budgets read on the size-transfer and benchmark panels
SOLVER_CELLS = ("classical_slot_related", "classical_slot_int_rel", "classical_slot_div_rel")  # solver, head swaps
REMOVALS = ("divrel", "intrel")            # intensifier removal, diversifier removal

QUICK_LABEL = "QUICK MODE: a reduced functional check, NOT the paper's protocol"
QUICK_SUFFIX = ".quick-not-paper-protocol"

# Paper wall clocks on 1 H100 + 16 CPUs (Table 4 and the recorded job times); "-" where none was recorded.
COST_TRAINING = "per training run: pretrain 9:47, intensifier 5:38, diversifier 2:58 (h:mm, Table 4)"


# ======================================================================================================================
# plan steps
# ======================================================================================================================
@dataclass(frozen=True)
class Sha256:
    """An argument that is the SHA-256 of a file produced earlier in the plan (computed when the step runs)."""
    path: str


Arg = str | Sha256

# ``nralns evaluate`` resolves a relative value of these flags inside its run directory, not the working directory, so
# a printed plan keeps their values absolute.
RUN_DIRECTORY_RELATIVE = ("--out", "--job-cache", "--dump-best-routes")


@dataclass(frozen=True)
class Step:
    """One command of a plan. ``argv[0]`` is ``nralns`` or one of the file operations ``mkdir`` / ``cp``; inputs and
    outputs are the files the step reads and writes."""
    argv: tuple[Arg, ...]
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    cwd: str | None = None
    note: str = ""

    @property
    def command(self) -> str:
        """The command name: ``evaluate``, ``report table``, ``panel uniform``, ``mkdir``, ..."""
        a = [str(x) for x in self.argv]
        if a[0] != "nralns":
            return a[0]
        return " ".join(a[1:3]) if a[1] in ("report", "panel") else a[1]

    def shell(self) -> str:
        """The step as a shell command; paths under the working directory are printed relative to it (a step that
        changes directory keeps its own arguments absolute, and so do the output arguments of ``evaluate``)."""
        show = (lambda p: p) if self.cwd else display_path
        in_run_dir = RUN_DIRECTORY_RELATIVE if self.command == "evaluate" else ()
        parts = []
        previous: Arg = ""
        for x in self.argv:
            if isinstance(x, Sha256):
                parts.append(f'"$(sha256sum {shlex.quote(show(x.path))} | cut -d " " -f 1)"')
            elif previous in in_run_dir:
                parts.append(shlex.quote(x))
            else:
                parts.append(shlex.quote(show(x)))
            previous = x
        line = " ".join(parts)
        return f"(cd {shlex.quote(display_path(self.cwd))} && {line})" if self.cwd else line


def display_path(arg: str) -> str:
    """``arg`` relative to the working directory if it is an absolute path under it, else unchanged."""
    if not os.path.isabs(arg):
        return arg
    rel = os.path.relpath(arg)
    return arg if rel == os.pardir or rel.startswith(os.pardir + os.sep) else rel


def _flag(name: str, *values: object) -> tuple[str, ...]:
    return (name, *(str(v) for v in values))


# ======================================================================================================================
# the documents: what produced each released result document
# ======================================================================================================================
# Hosts: the checkpoint directory a command reads. "final" = the solver of training run d; "shared" = the solver of
# run 41, used for the documents that the six runs share (classical rows: their cells use only the run's search
# configuration, which is the same in every run); the others are solvers derived from the final ones (below).
@dataclass(frozen=True)
class Eval:
    """An ``nralns evaluate`` document (equal iterations). ``path`` is the release path under ``results/``; ``{d}`` is
    the training run (absent: one document shared by the six runs)."""
    path: str
    host: str
    panel: str
    size: int
    streams: int
    width: int
    budgets: tuple[int, ...]
    cells: tuple[str, ...]
    heads: tuple[str, ...] = ()
    role_temps: bool = True
    window_stats: bool = True                      # --window-unit-stats (gives the iteration-0 cost of the traces)
    selectors: tuple[str, ...] = ()       # empty = the default uniform selector
    dump: str = ""                        # --dump-best-routes, release path under results/
    trace: bool = False                   # slim with --traces (convergence figure, equal-time replacement)
    control_runs: tuple[int, ...] = ()    # runs that also evaluate the uniform head draw (the control for the
                                          # Shaw-slot removal)
    slim: bool = True                     # False: the readers take the full document at ``path``
    capacity_tolerance_q: bool = False    # --capacity-tolerance-q (the XML100 classical-repair cells)


@dataclass(frozen=True)
class Timed:
    """An ``nralns equal-time --arm learned`` document: our solver timed on a panel."""
    path: str
    host: str
    panel: str
    size: int
    streams: tuple[int, ...]
    cell: str = "LDxCR"
    role_temps: bool = True
    marks: tuple[int, ...] = ()
    dispatch_seed: int = 204
    fresh: bool = True                    # --fresh-instance
    time_trace: bool = True               # with ``fresh``: --time-trace
    grants: str = ""                      # --grant-out, release path
    slim: bool = True                     # True: slimmed to the compact equal-time form at ``path``
    capacity_tolerance_q: bool = False    # --capacity-tolerance-q (XML100; the cell's repair is classical)


@dataclass(frozen=True)
class Classical:
    """An ``nralns equal-time --arm classical`` document: classical ALNS under a time limit, from the limit record
    (``limit_key``) or from a learned pass's per-instance grant table (``grant_table``)."""
    path: str
    panel: str
    size: int
    streams: tuple[int, ...]
    pool: str
    anneal: str
    max_iterations: int
    budget: int
    marks: tuple[int, ...]
    dispatch_seed: int
    limit_key: str = ""
    grant_table: str = ""
    role_temps: bool = False
    fresh: bool = True                    # --fresh-instance
    slim: bool = True
    capacity_tolerance_q: bool = False    # --capacity-tolerance-q (XML100)


@dataclass(frozen=True)
class Hgs:
    """An ``nralns hgs`` document: HGS (PyVRP) at the time limit of ``limit_key``."""
    path: str
    panel: str
    size: int
    limit_key: str
    scale: int | None
    capacity_source: str = "default_capacity"
    distance: str = "scaled"


@dataclass(frozen=True)
class Polish:
    """``nralns polish`` of the best routes an evaluation dumped (outputs are not part of the released data)."""
    path: str
    source: str                           # key of the Eval document that dumps the routes
    panel: str
    budgets: tuple[int, ...] = (500, 1000, 2000)
    scale: int = 1_000_000


Doc = Eval | Timed | Classical | Hgs | Polish

T100 = dict(panel="H_203_100", size=320, streams=6, width=14, budgets=BUDGETS)
XML100 = "XML100_S756v2"                  # the XML100 panel; its classical-repair runs use the capacity tolerance
CAPQ = dict(capacity_tolerance_q=True)
SENSITIVITY_MARKS = (100, 150, 200, 300, 500, 700, 1000, 1500, 2000)
V = dict(size=320, streams=6, width=14, budgets=BUDGETS)
EQ = "equal_iterations"

DOCS: dict[str, Doc] = {
    # T^100 (Tables 5, 6, 8; Figure 2)
    "T100.solver": Eval(f"{EQ}/T100/solver_s{{d}}.json", "final", cells=SOLVER_CELLS, trace=True, **T100),
    "T100.removals": Eval(f"{EQ}/T100/removals_s{{d}}.json", "final", cells=SOLVER_CELLS[:1], heads=REMOVALS, **T100),
    "T100.classical": Eval(f"{EQ}/T100/classical.json", "shared", cells=("classical_both", "classical_regret2"),
                           role_temps=False, trace=True, **(T100 | dict(width=12))),
    "T100.shaw_removal": Eval(f"{EQ}/T100/shaw_removal_s{{d}}.json", "final", cells=SOLVER_CELLS[:1], heads=("intdiv",),
                              control_runs=(41, 46), **(T100 | dict(width=12))),
    # V_2 = H_6 and V_1 = M_1 (Tables 5, 6)
    "V2.solver": Eval(f"{EQ}/V2/solver_s{{d}}.json", "final", panel="H_6", cells=SOLVER_CELLS, trace=True, **V),
    "V2.removals": Eval(f"{EQ}/V2/removals_s{{d}}.json", "final", panel="H_6", cells=SOLVER_CELLS[:1], heads=REMOVALS,
                        **V),
    "V2.classical": Eval(f"{EQ}/V2/classical.json", "shared", panel="H_6",
                         cells=("classical_both", "classical_regret2"), role_temps=False, trace=True, **V),
    "V1.solver": Eval(f"{EQ}/V1/solver_s{{d}}.json", "final", panel="M_1", cells=SOLVER_CELLS[:2], trace=True, **V),
    "V1.removals": Eval(f"{EQ}/V1/removals_s{{d}}.json", "final", panel="M_1", cells=SOLVER_CELLS[:1],
                        heads=("divrel",), **V),
    "V1.solver_training_temp": Eval(f"{EQ}/V1/solver_training_temp_s{{d}}.json", "final", panel="M_1",
                                    cells=SOLVER_CELLS, role_temps=False, **V),
    "V1.removals_training_temp": Eval(f"{EQ}/V1/removals_training_temp_s{{d}}.json", "final", panel="M_1",
                                      cells=SOLVER_CELLS[:1], heads=REMOVALS, role_temps=False, **V),
    "V1.classical": Eval(f"{EQ}/V1/classical.json", "shared", panel="M_1",
                         cells=("classical_both", "classical_regret2"), trace=True, **V),
    # size transfer (Tables 6, 8)
    "T50.solver": Eval(f"{EQ}/T50/solver_s{{d}}.json", "final", "H_203_50", 320, 6, 14, LADDER, SOLVER_CELLS,
                       trace=True),
    "T50.removals": Eval(f"{EQ}/T50/removals_s{{d}}.json", "final", "H_203_50", 320, 6, 14, LADDER, SOLVER_CELLS[:1],
                         heads=REMOVALS),
    "T50.classical": Eval(f"{EQ}/T50/classical.json", "shared", "H_203_50", 320, 6, 12, LADDER,
                          ("classical_both", "classical_regret2"), role_temps=False, trace=True),
    "T200.solver": Eval(f"{EQ}/T200/solver_s{{d}}.json", "final", "H_203_200", 320, 6, 4, LADDER, SOLVER_CELLS,
                        trace=True),
    "T200.removals": Eval(f"{EQ}/T200/removals_s{{d}}.json", "final", "H_203_200", 320, 6, 4, LADDER, SOLVER_CELLS[:1],
                          heads=REMOVALS),
    "T200.classical": Eval(f"{EQ}/T200/classical.json", "shared", "H_203_200", 320, 6, 4, LADDER,
                           ("classical_both", "classical_regret2"), role_temps=False, trace=True),
    "T500.solver": Eval(f"{EQ}/T500/solver_s{{d}}.json", "final", "H_203_500", 400, 3, 3, LADDER, SOLVER_CELLS[:1],
                        trace=True),
    "T500.regret2": Eval(f"{EQ}/T500/regret2.json", "shared", "H_203_500", 400, 3, 3, LADDER, ("classical_regret2",),
                         role_temps=False, trace=True),
    "T500.portfolio": Eval(f"{EQ}/T500/portfolio.json", "shared", "H_203_500", 400, 3, 3, LADDER, ("classical_both",),
                           role_temps=False, trace=True),
    # public benchmarks (Table 9); the classical rows carry the role temperatures (inert for classical cells)
    "XML100.solver": Eval(f"{EQ}/XML100/solver_s{{d}}.json", "final", XML100, 756, 6, 6, LADDER,
                          SOLVER_CELLS[:1], window_stats=False, trace=True, **CAPQ),
    "XML100.regret2": Eval(f"{EQ}/XML100/regret2.json", "shared", XML100, 756, 6, 6, LADDER,
                           ("classical_regret2",), window_stats=False, trace=True, **CAPQ),
    "XML100.portfolio": Eval(f"{EQ}/XML100/portfolio.json", "shared", XML100, 756, 6, 6, LADDER,
                             ("classical_both",), window_stats=False, trace=True, **CAPQ),
    # selector robustness (Section 5.7): no released document; the paper's numbers are in
    # results/reads/selector_sensitivity.txt
    "selectors.solver": Eval("selectors/solver_s{d}.json", "final", panel="H_6", cells=SOLVER_CELLS[:1],
                             selectors=("uniform", "roulette", "floored"), **V),
    "selectors.classical": Eval("selectors/classical.json", "shared", panel="H_6",
                                cells=("classical_both", "classical_regret2"), role_temps=False,
                                selectors=("uniform", "roulette", "floored"), **V),
    # local-search polish (Section 5.8): route dumps on P^100 = V_100, 320 instances x 4 rollout streams
    "polish.solver": Eval("polish/solver_s{d}.json", "final", "V_100", 320, 4, 6, LADDER, SOLVER_CELLS[:1],
                          window_stats=False, dump="polish/routes_solver_s{d}.jsonl"),
    "polish.classical": Eval("polish/classical.json", "shared", "V_100", 320, 4, 6, LADDER,
                             ("classical_regret2", "classical_both"), window_stats=False,
                             dump="polish/routes_classical.jsonl"),
    "polish.solver.ls": Polish("polish/local_search_solver_s{d}.jsonl", "polish.solver", "V_100"),
    "polish.classical.ls": Polish("polish/local_search_classical.jsonl", "polish.classical", "V_100"),
    # training-scheme ablation (Table 7): H = 1, intensifier warm start, the final scheme at the training temperatures
    "h1.solver": Eval("schemes/h1/solver_s{d}.json", "h1", cells=SOLVER_CELLS, **T100),
    "h1.removals": Eval("schemes/h1/removals_s{d}.json", "h1", cells=SOLVER_CELLS[:1], heads=REMOVALS, **T100),
    "h1.solver_training_temp": Eval("schemes/h1/solver_training_temp_s{d}.json", "h1", cells=SOLVER_CELLS[:1],
                                    role_temps=False, **T100),
    "h16.solver_training_temp": Eval("schemes/h16/solver_training_temp_s{d}.json", "final", cells=SOLVER_CELLS[:1],
                                     role_temps=False, **T100),
    "warm_start.solver": Eval("schemes/warm_start/solver_s{d}.json", "warm_start", cells=SOLVER_CELLS, **T100),
    "warm_start.removals": Eval("schemes/warm_start/removals_s{d}.json", "warm_start", cells=SOLVER_CELLS[:1],
                                heads=REMOVALS, **T100),
    # learned versus classical repair (Section 5.9.2): the pretrained repair head spliced onto the final solver
    "learned_repair.solver": Eval("learned_repair/solver_s{d}.json", "learned_repair",
                                  cells=("classical_slot_related", "classical_slot_related_lr"), **T100),
    "learned_repair.classical_destroy": Eval("learned_repair/classical_destroy_s{d}.json", "learned_repair",
                                             cells=("classical_destroy",), **T100),
    "learned_repair.timing.solver": Timed("learned_repair/timing/solver_s{d}.json", "final", "CAL204_100", 64, (0,),
                                          grants="learned_repair/timing/grants_solver_s{d}.json", slim=False),
    "learned_repair.timing.solver_learned_repair": Timed(
        "learned_repair/timing/solver_learned_repair_s{d}.json", "learned_repair", "CAL204_100", 64, (0,),
        cell="LDxLR", grants="learned_repair/timing/grants_solver_learned_repair_s{d}.json", slim=False),
    "learned_repair.timing.classical_destroy_learned_repair": Timed(
        "learned_repair/timing/classical_destroy_learned_repair_s{d}.json", "learned_repair", "CAL204_100", 64, (0,),
        cell="CDxLR", role_temps=False,
        grants="learned_repair/timing/grants_classical_destroy_learned_repair_s{d}.json", slim=False),
    "learned_repair.timing.classical": Classical(
        "learned_repair/timing/classical_s{d}.json", "CAL204_100", 64, (0,), pool="mix", anneal="iteration-budget",
        max_iterations=2000, budget=2000, marks=(2000,), dispatch_seed=210,
        grant_table="learned_repair/timing/grants_solver_s{d}.json", role_temps=True, slim=False),
    # equal time (Section 4.3 calibration; Table 10; Table 11 shares the timing documents)
    "calibration.n100": Timed("equal_time/calibration/n100_s{d}.json", "final", "CAL204_100", 320, (0,),
                              grants="equal_time/calibration/grants_n100_s{d}.json", slim=False),
    "calibration.n200": Timed("equal_time/calibration/n200_s{d}.json", "final", "CAL204_200", 320, (0,),
                              grants="equal_time/calibration/grants_n200_s{d}.json", slim=False),
    "calibration.XML100": Timed("equal_time/calibration/XML100_s{d}.json", "final", "CAL204_XML", 756, (0,),
                                grants="equal_time/calibration/grants_XML100_s{d}.json", slim=False),
    "timing.T100": Timed("equal_time/timing/T100_s{d}.json", "final", "H_203_100", 320, (0, 1, 2, 3, 4, 5),
                         grants="equal_time/grants/T100_s{d}.json"),
    "timing.T200": Timed("equal_time/timing/T200_s{d}.json", "final", "H_203_200", 320, (0, 1, 2, 3, 4, 5),
                         grants="equal_time/grants/T200_s{d}.json"),
    "timing.XML100": Timed("equal_time/timing/XML100_s{d}.json", "final", XML100, 756, (0, 1, 2, 3, 4, 5),
                           grants="equal_time/grants/XML100_s{d}.json", **CAPQ),
    "regret2.T100": Classical("equal_time/regret2_T100.json", "H_203_100", 320, (0, 1, 2, 3, 4, 5), "regret2",
                              "elapsed-fraction", 100_000, 3500, (2000, 3500), 210, limit_key="n100"),
    "regret2.T200": Classical("equal_time/regret2_T200.json", "H_203_200", 320, (0, 1, 2, 3, 4, 5), "regret2",
                              "elapsed-fraction", 100_000, 3500, (2000, 3500), 210, limit_key="n200"),
    "regret2.XML100": Classical("equal_time/regret2_XML100.json", XML100, 756, (0, 1, 2, 3, 4, 5), "regret2",
                                "elapsed-fraction", 100_000, 3500, (2000, 3500), 210, limit_key="XML100", **CAPQ),
    "portfolio.T100": Classical("equal_time/portfolio_T100.json", "H_203_100", 320, (0, 1, 2, 3, 4, 5), "mix",
                                "elapsed-fraction", 100_000, 3500, (2000, 3500), 210, limit_key="n100"),
    # equal-time sensitivity (Section 5.6): regret-2 given our measured time per instance. T^100: annealed over 2,000
    # iterations (bound by the instance's time); XML100: annealed over the elapsed fraction of the instance's time,
    # both passes on a fresh instance copy
    "sensitivity.ours": Timed("equal_time/sensitivity/ours_s{d}.json", "final", "H_203_100", 320, (0, 1, 2, 3),
                              marks=SENSITIVITY_MARKS, dispatch_seed=203, fresh=False,
                              grants="equal_time/sensitivity/grants_s{d}.json", slim=False),
    "sensitivity.regret2": Classical("equal_time/sensitivity/regret2_s{d}.json", "H_203_100", 320, (0, 1, 2, 3),
                                     "regret2", "iteration-budget", 0, 2000, SENSITIVITY_MARKS, 203,
                                     grant_table="equal_time/sensitivity/grants_s{d}.json", role_temps=True,
                                     fresh=False, slim=False),
    "sensitivity.XML100.ours": Timed("equal_time/sensitivity/XML100/ours_s{d}.json", "final", XML100, 756,
                                     (0, 1, 2, 3), marks=SENSITIVITY_MARKS, dispatch_seed=203, time_trace=False,
                                     grants="equal_time/sensitivity/XML100/grants_s{d}.json", slim=False, **CAPQ),
    "sensitivity.XML100.regret2": Classical("equal_time/sensitivity/XML100/regret2_s{d}.json", XML100, 756,
                                            (0, 1, 2, 3), "regret2", "elapsed-fraction", 0, 2000, SENSITIVITY_MARKS,
                                            203, grant_table="equal_time/sensitivity/XML100/grants_s{d}.json",
                                            role_temps=True, slim=False, **CAPQ),
    # HGS (Table 11); XML100: the first 378 instances (one per generator group)
    "hgs.T100_s1e6": Hgs("external/hgs/T100_s1e6.json", "H_203_100", 320, "n100", 1_000_000),
    "hgs.T100_s1e4": Hgs("external/hgs/T100_s1e4.json", "H_203_100", 320, "n100", 10_000),
    "hgs.T200_s1e6": Hgs("external/hgs/T200_s1e6.json", "H_203_200", 320, "n200", 1_000_000),
    "hgs.T200_s1e4": Hgs("external/hgs/T200_s1e4.json", "H_203_200", 320, "n200", 10_000),
    "hgs.XML100_s1e4": Hgs("external/hgs/XML100_s1e4.json", XML100, 378, "XML100", 10_000,
                           capacity_source="panel-instance"),
    "hgs.XML100_off": Hgs("external/hgs/XML100_off.json", XML100, 378, "XML100", None,
                          capacity_source="panel-instance", distance="official"),
}
# CVRPLIB X (Table 9): four panels; every document dumps its best routes (the X reference gaps read them)
_X = {"X_S1": (43, 6), "X_S2": (25, 3), "X_S3a": (19, 3), "X_S3b": (13, 3)}      # panel -> (instances, width)
for _p, (_n, _w) in _X.items():
    DOCS[f"X.solver.{_p}"] = Eval(f"{EQ}/X/solver_s{{d}}_{_p}.json", "final", _p, _n, 4, _w, LADDER, SOLVER_CELLS[:1],
                                  window_stats=False, dump=f"{EQ}/X/routes/routes_O2_s{{d}}_{_p}.jsonl", trace=True)
    DOCS[f"X.regret2.{_p}"] = Eval(f"{EQ}/X/regret2_{_p}.json", "shared", _p, _n, 4, _w, LADDER, ("classical_regret2",),
                                   window_stats=False, dump=f"{EQ}/X/routes/routes_CLr_{_p}.jsonl", trace=True)
    DOCS[f"X.portfolio.{_p}"] = Eval(f"{EQ}/X/portfolio_{_p}.json", "shared", _p, _n, 4, _w, LADDER,
                                     ("classical_both",), window_stats=False,
                                     dump=f"{EQ}/X/routes/routes_CLb_{_p}.jsonl", trace=True)

CALIBRATION = {"n100": ("calibration.n100", ("H_203_100",)),
               "n200": ("calibration.n200", ("H_203_200",)),
               "XML100": ("calibration.XML100", (XML100,))}     # limit key -> (calibration doc, panels served)
LIMIT_RECORD = "equal_time/time_limits.json"


# ======================================================================================================================
# panels: how each one is obtained (Table 3)
# ======================================================================================================================
@dataclass(frozen=True)
class Uniform:
    seed: int
    size: int
    n: int
    role: str = "untouched-final-holdout"


PANELS: dict[str, Uniform | str] = {
    "H_203_50": Uniform(203000051, 320, 50),
    "H_203_100": Uniform(203000101, 320, 100),
    "H_203_200": Uniform(203000201, 320, 200),
    "H_203_500": Uniform(203000501, 400, 500),
    "H_6": Uniform(199000101, 320, 100),
    "M_1": Uniform(59000101, 320, 100, "validation-independent-mechanism"),
    "M_2": Uniform(61000101, 320, 100, "validation-independent-mechanism"),
    "V_100": Uniform(191000100, 320, 100),
    "CAL204_100": Uniform(204000101, 320, 100, "selection-coupled-development"),
    "CAL204_200": Uniform(204000201, 320, 200, "selection-coupled-development"),
    XML100: "xml100",
    "X_S1": "x", "X_S2": "x", "X_S3a": "x", "X_S3b": "x",
    "CAL204_XML": "download",              # two XML100 instances per generator group outside XML100_S756v2
    "ALTR100_S300": "download",            # NLNS test-set subsets (also in results/panels/)
    "ALTR100_R1000": "download",
}
# the files the cvrplib builders read, relative to --cvrplib
CVRPLIB_FILES = {"xml100_instances": "xml100_instances.7z", "xml100_solutions": "xml100_solutions.7z",
                 "x_archive": "X.7z", "x_solutions": "X_bks"}


# ======================================================================================================================
# paper elements
# ======================================================================================================================
@dataclass(frozen=True)
class Target:
    element: str                          # paper numbering (main.aux)
    title: str
    report: tuple[tuple[str, ...], ...]   # `nralns report` argv tails; {out} = the output directory
    docs: tuple[str, ...] = ()            # DOCS keys the report step reads
    needs: str = ""
    cost: str = "-"
    scope: str = ""                       # what the plan cannot provide
    reads: tuple[str, ...] = ()           # archived reads under results/reads/ that hold the paper's numbers
    report_panels: tuple[str, ...] = ()   # panel files the report step reads under <data-root>/panels/
    checkpoints_ok: bool = True           # False: no evaluation command produces this element's inputs
    panels_only: bool = False
    training_only: bool = False


_EQ_DOCS = ("T100.solver", "T100.removals", "T100.classical")
TARGETS: dict[str, Target] = {
    "headline": Target("Table 5", "Solver against classical ALNS",
                       (("table", "headline"), ("seeds", "T100", "vs_r2"), ("seeds", "T100", "vs_pool")),
                       _EQ_DOCS + ("V1.solver", "V1.removals", "V1.solver_training_temp",
                                   "V1.removals_training_temp", "V1.classical",
                                   "V2.solver", "V2.removals", "V2.classical"),
                       needs="six solvers; panels T100 (H_203_100), V1 (M_1), V2 (H_6)"),
    "convergence": Target("Figure 2", "Convergence on T^100",
                          (("curve", "T100", "--plot", "{out}/convergence_t100.pdf", "--plot-metrics", "gap", "frac"),
                           ("curve", "T100", "--metric", "gap", "--milestones", "0.9")),
                          ("T100.solver", "T100.classical"),
                          needs="six solvers; panel H_203_100; matplotlib (extra `plot`)"),
    "roles": Target("Table 6", "Per-head role tests", (("table", "roles"),),
                    _EQ_DOCS + ("V1.solver", "V1.removals", "V1.solver_training_temp", "V1.removals_training_temp",
                                "V1.classical", "V2.solver", "V2.removals", "V2.classical", "T50.solver",
                                "T50.removals", "T50.classical", "T200.solver", "T200.removals", "T200.classical"),
                    needs="six solvers; panels H_203_100, M_1, H_6, H_203_50, H_203_200"),
    "schemes": Target("Table 7", "Training-scheme ablation (H=16, intensifier warm start, H=1)",
                      (("table", "schemes"), ("h1-ablation",)),
                      _EQ_DOCS + ("h1.solver", "h1.removals", "h1.solver_training_temp", "h16.solver_training_temp",
                                  "warm_start.solver", "warm_start.removals"),
                      needs="six solvers + per run: H=1 intensifier and diversifier training; one-step-reward "
                            "intensifier training (30,000 updates), select-head, H=16 continuation (2,000 updates)",
                      cost="training per run: H=1 heads ~ the final heads (8:36); warm start ~ 30,000 + 2,000 "
                           "intensifier updates",
                      scope="the one-step-reward intensifier training (30,000 updates) ran on the GPU in the paper and "
                            "is planned on --device; the bit-reproducibility of head training on CPU does not cover "
                            "it"),
    "sizes": Target("Table 8", "Other instance sizes", (("table", "sizes"),),
                    _EQ_DOCS + ("T50.solver", "T50.classical", "T200.solver", "T200.classical", "T500.solver",
                                "T500.regret2", "T500.portfolio"),
                    needs="six solvers; panels H_203_50/100/200/500"),
    "benchmarks": Target("Table 9", "Public benchmarks (XML100, X)",
                         (("table", "benchmarks"), ("reference-gaps", "XML100"), ("reference-gaps", "X")),
                         ("XML100.solver", "XML100.regret2", "XML100.portfolio")
                         + tuple(f"X.{r}.{p}" for p in _X for r in ("solver", "regret2", "portfolio")),
                         needs="six solvers; panels XML100_S756v2, X_S1, X_S2, X_S3a, X_S3b (CVRPLIB archives, 7z)",
                         scope="`reference-gaps X` reads route dumps that the released data does not contain",
                         reads=("reference_gaps.txt",), report_panels=(XML100, "X_S1", "X_S2")),
    "time-limits": Target("Section 4.3", "Equal-time limits T(n): calibration on this machine",
                          (("time-limits", "{out}/time_limits.json", "--key", "n100", "--serves",
                            "{panels}/H_203_100.json"),),
                          ("calibration.n100",),
                          needs="six solvers; calibration panels CAL204_100/200/XML",
                          cost="3:00 per training run (all three keys)",
                          scope="machine-dependent; the shipped equal_time/time_limits.json is the paper's record "
                                "(H100 node, 14 worker processes); the calibration documents are not released"),
    "time": Target("Table 10", "Equal time against regret-2", (("table", "time"),),
                   ("T100.solver", "T200.solver", "XML100.solver", "timing.T100", "timing.T200", "timing.XML100",
                    "regret2.T100", "regret2.T200", "regret2.XML100", "portfolio.T100"),
                   needs="six solvers; panels H_203_100, H_203_200, XML100_S756v2 and the calibration panels",
                   cost="timing 3:00 + 5:00 per run; regret-2 2:00 (T100), 3:00 (T200), 3:30 (XML100)",
                   scope="machine-dependent: limits are recalibrated on this machine (the paper's: 17 s, 34 s, 24 s "
                         "on an H100 node with 14 worker processes)",
                   reads=("equal_time_ours.txt", "equal_time_classical.txt")),
    "time-sensitivity": Target("Section 5.6", "Equal-time sensitivity: regret-2 at our time per instance",
                               (("anytime",),),
                               ("sensitivity.ours", "sensitivity.regret2", "sensitivity.XML100.ours",
                                "sensitivity.XML100.regret2"),
                               needs="six solvers; panels H_203_100, XML100_S756v2",
                               cost="T^100 6:00, XML100 about 2:00 per training run",
                               scope="machine-dependent; the passes are not part of the released data. Pass 1 times "
                                     "our solver per instance (reading seeds 0-3), pass 2 runs regret-2 within each "
                                     "instance's time. T^100: regret-2 anneals over 2,000 iterations (iteration "
                                     "budget, stopped at the instance's time). XML100: regret-2 anneals over the "
                                     "elapsed fraction of the instance's time (a complete time-scaled anneal, so "
                                     "no run stops short), both passes on a fresh instance copy and with "
                                     "--capacity-tolerance-q. `anytime` reads the T^100 passes only"),
    "hgs": Target("Table 11", "HGS at the equal-time limits", (("table", "hgs"),),
                  ("T100.solver", "T200.solver", "XML100.solver", "timing.T100", "timing.T200", "timing.XML100",
                   "hgs.T100_s1e6", "hgs.T100_s1e4", "hgs.T200_s1e6", "hgs.T200_s1e4", "hgs.XML100_s1e4",
                   "hgs.XML100_off"),
                  needs="six solvers; PyVRP 0.12.2 (extra `hgs`); panels as for `time`",
                  cost="2:00 per HGS panel and distance arm", scope="machine-dependent (time limits)",
                  reads=("equal_time_hgs.txt",)),
    "nlns": Target("Section 5.8", "NLNS at the equal-time limit", (("table", "nlns"), ("nlns-timer",)),
                   needs="NLNS (external code, docs/nlns/README.md); our rows on the 10,000-instance NLNS test set",
                   scope="NLNS runs outside this package (docs/nlns/README.md); the 32 test-set shards our rows were "
                         "evaluated on are not released, so only the report step on the released data is planned; "
                         "`nlns-timer` reads timer-check outputs the released data does not contain",
                   reads=("nlns_calibration.txt", "nlns_timer_check.txt", "equal_time_nlns_single.txt",
                          "equal_time_nlns_single_T200.txt"),
                   checkpoints_ok=False),
    "polish": Target("Section 5.8", "Local-search polish of the best routes (PyVRP)", (),
                     ("polish.solver", "polish.classical", "polish.solver.ls", "polish.classical.ls"),
                     needs="six solvers; panel V_100; PyVRP (extra `hgs`)",
                     scope="no report subcommand: compare the polish outputs with the archived reads",
                     reads=("ls_polish_solver.txt", "ls_polish_regret2.txt")),
    "selectors": Target("Section 5.7", "Selector robustness (uniform, roulette, floored roulette)", (),
                        ("selectors.solver", "selectors.classical"),
                        needs="six solvers; panel H_6",
                        scope="no report subcommand: compare the rows +sel_roulette / +sel_floored with the archived "
                              "read",
                        reads=("selector_sensitivity.txt",)),
    "shaw-removal": Target("Section 5.2", "Removing the classical Shaw slot", (("shaw-removal",),),
                           ("T100.solver", "T100.classical", "T100.shaw_removal"),
                           needs="six solvers; panel H_203_100"),
    "learned-repair": Target("Section 5.9.2", "Learned versus classical repair", (("learned-repair",),),
                             ("T100.solver", "T100.classical", "learned_repair.solver",
                              "learned_repair.classical_destroy", "learned_repair.timing.solver",
                              "learned_repair.timing.solver_learned_repair",
                              "learned_repair.timing.classical_destroy_learned_repair",
                              "learned_repair.timing.classical"),
                             needs="six solvers + per run the pretrained backbone (its repair head is spliced onto "
                                   "the solver: `nralns pretrain`, not released); panels H_203_100, CAL204_100, M_2",
                             cost="pretraining 9:47 per run; timing 1:30 per run",
                             scope="the learned_repair/ documents are not part of the released data",
                             reads=("learned_repair.txt", "learned_repair_timing.txt")),
    "training": Target("Section 3.7, Appendix C", "Training: pretrain, two destroy heads, assembly", (),
                       needs="nothing (scratch) or nothing to do (the solvers are released)", cost=COST_TRAINING,
                       training_only=True),
    "panels": Target("Table 3", "Evaluation and calibration panels", (),
                     needs="7z and the CVRPLIB archives for XML100 / X (--cvrplib)", panels_only=True),
}

# Report subcommands whose default inputs are not in the released result data.
NOT_RELEASED = {"learned-repair", "equal-time-per-instance", "anytime", "nlns-timer", "time-limits",
                "reference-gaps X"}


# ======================================================================================================================
# plan context
# ======================================================================================================================
@dataclass
class Context:
    level: str = "results"
    results: str = "results"
    checkpoints: str = "checkpoints"
    panels: str = "panels"
    cvrplib: str = "cvrplib"
    out: str = "reproduction"
    device: str = "cuda:0"
    workers: int | None = None
    runs: tuple[int, ...] = RUNS
    quick: bool = False
    released_panels: str = field(init=False, default="")   # --panels as given (the panels not built here)

    def __post_init__(self) -> None:
        for name in ("results", "checkpoints", "panels", "cvrplib", "out"):
            setattr(self, name, os.path.abspath(getattr(self, name)))
        if self.quick and not self.out.endswith(QUICK_SUFFIX):
            self.out += QUICK_SUFFIX
        self.released_panels = self.panels
        if self.level == "scratch":         # the plan assembles the solvers and builds the panels itself
            self.checkpoints = os.path.join(self.out, "checkpoints")
            self.panels = os.path.join(self.out, "panels")

    # where things go
    @property
    def data_root(self) -> str:
        return self.results if self.level == "results" else os.path.join(self.out, "results")

    def result(self, rel: str) -> str:
        return os.path.join(self.out, "results", rel)

    def full(self, rel: str) -> str:
        return os.path.join(self.out, "results", "full_docs", rel)

    def jobs(self, rel: str) -> str:
        return os.path.join(self.out, "jobs", os.path.splitext(rel)[0])

    def panel(self, pid: str) -> str:
        return os.path.join(self.panels, f"{pid}.json")

    def training(self, name: str) -> str:
        return os.path.join(self.out, "training", name)

    def host(self, kind: str, d: int) -> str:
        if kind == "final":
            return os.path.join(self.checkpoints, f"s{d}")
        if kind == "shared":
            return os.path.join(self.checkpoints, f"s{self.shared_run}")
        return os.path.join(self.out, "checkpoints", kind, f"s{d}")

    @property
    def shared_run(self) -> int:
        """The run whose checkpoint hosts the shared classical documents (41 in the paper)."""
        return 41 if 41 in self.runs else self.runs[0]

    def width(self, paper: int) -> int:
        if self.workers is not None:
            return self.workers
        return min(paper, 2) if self.quick else paper


def _ckpt(run_dir: str, name: str) -> str:
    return os.path.join(run_dir, "checkpoints", name)


# ======================================================================================================================
# quick mode: the reductions (not the paper's protocol)
# ======================================================================================================================
QUICK_SIZE = 4
QUICK_BUDGETS = (50, 100)
QUICK_PRETRAIN = ("--epochs", "1", "--steps-per-epoch", "2", "--batch-size", "4", "--val-size", "8",
                  "--samples", "20:1.0")
QUICK_HEAD = ("--updates", "2", "--probe-every", "2", "--bank-trajectories", "3", "--probe-states", "2",
              "--probe-depths", "10", "--depths", "0", "4", "10", "--n-customers", "12", "--plateau-window", "3",
              "--samples", "3", "--sa-horizon", "20", "--states-per-update", "3")


def _override(argv: Sequence[Arg], overrides: Sequence[str]) -> tuple[Arg, ...]:
    """Replace (or append) each flag of ``overrides`` (flag followed by its values) in ``argv``."""
    groups: list[tuple[str, list[str]]] = []
    for tok in overrides:
        if tok.startswith("--"):
            groups.append((tok, []))
        else:
            groups[-1][1].append(tok)
    out = list(argv)
    for flag, values in groups:
        if flag in out:
            i = out.index(flag)
            j = i + 1
            while j < len(out) and not (isinstance(out[j], str) and str(out[j]).startswith("-")):
                j += 1
            out[i + 1:j] = values
        else:
            out += [flag, *values]
    return tuple(out)


# ======================================================================================================================
# rendering: one function per command
# ======================================================================================================================
def _devices(ctx: Context, paper_width: int, device: str | None = None) -> tuple[str, ...]:
    dev = device or ctx.device
    return ("--rollout-devices", *([dev] * ctx.width(paper_width)), "--device", dev)


def eval_step(ctx: Context, key: str, doc: Eval, d: int) -> Step:
    rel = doc.path.format(d=d)
    out = ctx.full(rel) if doc.slim else ctx.result(rel)
    heads = (("uniform",) + doc.heads) if d in doc.control_runs else doc.heads
    argv: tuple[Arg, ...] = (
        "nralns", "evaluate", ctx.host(doc.host, d), "--epochs", "0", "--cells", *doc.cells,
        *(("--heads", *heads) if heads else ()), *(ROLE_TEMPS if doc.role_temps else ()),
        *(("--selectors", *doc.selectors) if doc.selectors else ()),
        *_flag("--budgets", *doc.budgets), "--panel-path", ctx.panel(doc.panel), *_flag("--panel-size", doc.size),
        *_flag("--seeds", doc.streams), *(("--window-unit-stats",) if doc.window_stats else ()),
        *(("--capacity-tolerance-q",) if doc.capacity_tolerance_q else ()), *_devices(ctx, doc.width), "--job-cache", ctx.jobs(rel),
        *(("--dump-best-routes", ctx.result(doc.dump.format(d=d))) if doc.dump else ()), "--out", out)
    if ctx.quick:
        argv = _override(argv, ("--panel-size", str(QUICK_SIZE), "--seeds", "1", "--budgets",
                                *map(str, QUICK_BUDGETS)))
    outputs = (out,) + ((ctx.result(doc.dump.format(d=d)),) if doc.dump else ())
    return Step(argv, (_ckpt(ctx.host(doc.host, d), "ckpt_epoch0.pt"), ctx.panel(doc.panel)), outputs, note=key)


def timed_step(ctx: Context, key: str, doc: Timed, d: int) -> Step:
    rel = doc.path.format(d=d)
    out = ctx.full(rel) if doc.slim else ctx.result(rel)
    grants = ctx.result(doc.grants.format(d=d))
    budget = 2000
    marks = doc.marks
    if ctx.quick:
        budget = QUICK_BUDGETS[-1]
        marks = tuple(m for m in marks if m <= budget)
    argv: tuple[Arg, ...] = (
        "nralns", "equal-time", "--arm", "learned", "--label", f"{key}_s{d}", "--cell", doc.cell,
        *(ROLE_TEMPS if doc.role_temps else ()), "--run-dir", ctx.host(doc.host, d), "--epoch", "0",
        *_flag("--budget", budget),
        *(_flag("--marks", *marks) if marks else ()), "--warmup-rollouts", "1",
        *(("--fresh-instance",) if doc.fresh else ()), *(("--time-trace",) if doc.fresh and doc.time_trace else ()),
        *(("--capacity-tolerance-q",) if doc.capacity_tolerance_q else ()), "--panel-path", ctx.panel(doc.panel),
        *_flag("--panel-size", doc.size), *_flag("--reading-seeds", *doc.streams),
        *_flag("--dispatch-seed", doc.dispatch_seed), *_devices(ctx, 14), "--out", out, "--grant-out", grants,
        "--resume")
    if ctx.quick:
        argv = _override(argv, ("--panel-size", str(QUICK_SIZE), "--reading-seeds", "0"))
    return Step(argv, (_ckpt(ctx.host(doc.host, d), "ckpt_epoch0.pt"), ctx.panel(doc.panel)), (out, grants),
                note=key)


def classical_step(ctx: Context, key: str, doc: Classical, d: int) -> Step:
    rel = doc.path.format(d=d)
    out = ctx.full(rel) if doc.slim else ctx.result(rel)
    if doc.limit_key:
        source: tuple[str, ...] = ("--limit-record", ctx.result(LIMIT_RECORD), "--limit-key", doc.limit_key,
                                   "--run-dir", ctx.host("shared", d), "--epoch", "0", "--cell", "LDxCR")
        inputs = (ctx.result(LIMIT_RECORD),)
    else:
        grant = ctx.result(doc.grant_table.format(d=d))
        source, inputs = ("--grant-table", grant), (grant,)
    argv: tuple[Arg, ...] = (
        "nralns", "equal-time", "--arm", "classical", "--label", f"{key}_s{d}" if "{d}" in doc.path else key,
        *source, "--classical-anneal", doc.anneal, "--classical-repair-pool", doc.pool,
        *_flag("--classical-max-iterations", doc.max_iterations), *_flag("--budget", doc.budget),
        *_flag("--classical-marks", *doc.marks), *(ROLE_TEMPS if doc.role_temps else ()),
        "--panel-path", ctx.panel(doc.panel),
        *_flag("--panel-size", doc.size), *_flag("--reading-seeds", *doc.streams), "--warmup-rollouts", "1",
        *_flag("--dispatch-seed", doc.dispatch_seed), *(("--fresh-instance",) if doc.fresh else ()),
        *(("--capacity-tolerance-q",) if doc.capacity_tolerance_q else ()), *_devices(ctx, 14, "cpu"), "--out", out, "--resume")
    if ctx.quick:
        argv = _override(argv, ("--panel-size", str(QUICK_SIZE), "--reading-seeds", "0"))
    return Step(argv, inputs + (ctx.panel(doc.panel),), (out,), note=key)


def hgs_step(ctx: Context, key: str, doc: Hgs) -> Step:
    out = ctx.full(doc.path)
    argv: tuple[Arg, ...] = (
        "nralns", "hgs", "--panel-path", ctx.panel(doc.panel), *_flag("--panel-size", doc.size),
        "--limit-record", ctx.result(LIMIT_RECORD), "--limit-key", doc.limit_key, "--seeds", "0", "1", "2", "3",
        *_flag("--workers", ctx.width(14)), *(_flag("--scale", doc.scale) if doc.scale else ()),
        *(("--capacity-source", doc.capacity_source) if doc.capacity_source != "default_capacity" else ()),
        *(("--distance", doc.distance) if doc.distance != "scaled" else ()), "--out", out, "--resume")
    if ctx.quick:
        argv = _override(argv, ("--panel-size", str(QUICK_SIZE), "--seeds", "0"))
    return Step(argv, (ctx.result(LIMIT_RECORD), ctx.panel(doc.panel)), (out,), note=key)


def polish_step(ctx: Context, key: str, doc: Polish, d: int) -> Step:
    src = DOCS[doc.source]
    assert isinstance(src, Eval)
    dump = ctx.result(src.dump.format(d=d))
    out = ctx.result(doc.path.format(d=d))
    budgets = (QUICK_BUDGETS[-1],) if ctx.quick else doc.budgets
    argv: tuple[Arg, ...] = ("nralns", "polish", "--panel-path", ctx.panel(doc.panel), "--dump", dump,
                             *_flag("--budgets", *budgets), *_flag("--scale", doc.scale),
                             *_flag("--workers", ctx.width(14)), "--out", out, "--resume")
    return Step(argv, (dump, ctx.panel(doc.panel)), (out,), note=key)


def doc_steps(ctx: Context, key: str) -> list[Step]:
    doc = DOCS[key]
    runs = ctx.runs if "{d}" in doc.path else (ctx.shared_run,)
    if isinstance(doc, Eval):
        return [eval_step(ctx, key, doc, d) for d in runs]
    if isinstance(doc, Timed):
        return [timed_step(ctx, key, doc, d) for d in runs]
    if isinstance(doc, Classical):
        return [classical_step(ctx, key, doc, d) for d in runs]
    if isinstance(doc, Hgs):
        return [hgs_step(ctx, key, doc)]
    return [polish_step(ctx, key, doc, d) for d in runs]


# ---------------------------------------------------------------------------------------------------- training
def _head_args(mode: str, init: str, d: int, horizon: int) -> tuple[str, ...]:
    """The paper's train-head arguments of the final scheme (``horizon`` = 16) or the H = 1 ablation."""
    own = (("--horizon-score", "incumbent", "--updates", "3000", "--probe-every", "1000") if mode == "intensifier"
           else ("--horizon-score", "best", "--states-per-update", "32", "--plateau-frac", "0.5", "--updates", "1000",
                 "--probe-every", "500"))
    return ("--mode", mode, "--init-from", init, "--bank-trajectories", "2048", *own, "--seed", str(d),
            "--probe-seed", "2", "--probe-states", "256", "--probe-depths", "0", "500", "2000",
            "--horizon-reward", str(horizon), "--device", "cpu")


def _train_head(ctx: Context, args: tuple[str, ...], out: str, init: str) -> Step:
    argv: tuple[Arg, ...] = ("nralns", "train-head", *args, "-o", out)
    if ctx.workers is not None:
        argv += ("--eval-workers", str(ctx.workers))
    if ctx.quick:
        argv = _override(argv, QUICK_HEAD)
    return Step(argv, (init,), (_ckpt(out, "ckpt_last.pt"), os.path.join(out, "summary.json")))


def pretrain_step(ctx: Context, d: int) -> Step:
    out = ctx.training(f"pretrain_s{d}")
    argv: tuple[Arg, ...] = ("nralns", "pretrain", "--epochs", "300", "--seed", str(d + PRETRAIN_SEED_OFFSET),
                             "--val-seed", "1", "--device", ctx.device, "-o", out)
    if ctx.quick:
        argv = _override(argv, QUICK_PRETRAIN)
    last = int(argv[argv.index("--epochs") + 1]) - 1          # the last epoch's checkpoint marks completion
    return Step(argv, (), (_ckpt(out, "ckpt_best.pt"), _ckpt(out, f"ckpt_epoch{last}.pt")), note=f"pretrain_s{d}")


def assemble_steps(backbone: str, intensifier: str, diversifier: str, out: str) -> list[Step]:
    """Assembly writes the solver's config.json itself: the paper's solver configuration (the released one)."""
    a = Step(("nralns", "assemble", "--backbone", backbone, "--intensifier", intensifier, "--diversifier", diversifier,
              "--related", backbone, "-o", out),
             (backbone, intensifier, diversifier), (_ckpt(out, "ckpt_epoch0.pt"),))
    check = ("nralns", "assemble-check", out, "--device", "cpu")
    return [a, Step(check, (_ckpt(out, "ckpt_epoch0.pt"),), (os.path.join(out, "instrument_gates.json"),))]


def training_steps(ctx: Context) -> list[Step]:
    """The final scheme, per training run: pretrain -> intensifier, diversifier -> assemble -> assemble-check."""
    steps: list[Step] = []
    for d in ctx.runs:
        p = pretrain_step(ctx, d)
        backbone = _ckpt(ctx.training(f"pretrain_s{d}"), "ckpt_best.pt")
        ints, divs = ctx.training(f"intensifier_s{d}"), ctx.training(f"diversifier_s{d}")
        steps += [p, _train_head(ctx, _head_args("intensifier", backbone, d, 16), ints, backbone),
                  _train_head(ctx, _head_args("diversifier", backbone, d, 16), divs, backbone)]
        steps += assemble_steps(_ckpt(ints, "ckpt_last.pt"), _ckpt(ints, "ckpt_last.pt"),
                                _ckpt(divs, "ckpt_last.pt"), ctx.host("final", d))
    return steps


def _backbone_source(ctx: Context, d: int) -> str:
    """The checkpoint a derived head training starts from: train-head loads only ``backbone.*``, which is the
    pretrained backbone in the released solver and in the pretraining checkpoint alike."""
    if ctx.level == "scratch":
        return _ckpt(ctx.training(f"pretrain_s{d}"), "ckpt_best.pt")
    return _ckpt(ctx.host("final", d), "ckpt_epoch0.pt")


def _donor(ctx: Context, d: int) -> str:
    """Backbone and related-slot donor of a derived assembly: the final solver (whose non-head tensors are exactly the
    paper's donors'); from scratch, the final scheme's intensifier stage."""
    if ctx.level == "scratch":
        return _ckpt(ctx.training(f"intensifier_s{d}"), "ckpt_last.pt")
    return _ckpt(ctx.host("final", d), "ckpt_epoch0.pt")


def h1_steps(ctx: Context) -> list[Step]:
    steps: list[Step] = []
    for d in ctx.runs:
        init = _backbone_source(ctx, d)
        ints, divs = ctx.training(f"h1/intensifier_s{d}"), ctx.training(f"h1/diversifier_s{d}")
        steps += [_train_head(ctx, _head_args("intensifier", init, d, 1), ints, init),
                  _train_head(ctx, _head_args("diversifier", init, d, 1), divs, init)]
        steps += assemble_steps(_donor(ctx, d), _ckpt(ints, "ckpt_last.pt"), _ckpt(divs, "ckpt_last.pt"),
                                ctx.host("h1", d))
    return steps


def warm_start_steps(ctx: Context) -> list[Step]:
    """Intensifier warm start: one-step repair reward (30,000 updates, on ``--device``) -> select-head -> 2,000 updates
    at H = 16 from the selected head (CPU); the diversifier is the final scheme's."""
    steps: list[Step] = []
    for d in ctx.runs:
        init = _backbone_source(ctx, d)
        a, sel, ints = (ctx.training(f"warm_start/one_step_s{d}"), ctx.training(f"warm_start/selected_s{d}"),
                        ctx.training(f"warm_start/intensifier_s{d}"))
        # the one head training of the paper that ran on the GPU (``--device``), not on CPU
        steps.append(_train_head(ctx, ("--mode", "intensifier", "--init-from", init, "--bank-trajectories", "2048",
                                       "--updates", "30000", "--probe-every", "1000", "--probe-seed", "1",
                                       "--seed", str(d), "--device", ctx.device), a, init))
        steps.append(Step(("nralns", "select-head", "--run-dir", a, "--out-dir", sel), (_ckpt(a, "ckpt_last.pt"),),
                          (os.path.join(sel, "ckpt_selected.pt"),)))
        selected = os.path.join(sel, "ckpt_selected.pt")
        steps.append(_train_head(ctx, ("--mode", "intensifier", "--init-from", selected, "--init-owned-head",
                                       "--bank-trajectories", "2048", "--horizon-score", "incumbent",
                                       "--updates", "2000", "--probe-every", "1000", "--seed", str(d),
                                       "--probe-seed", "2", "--probe-states", "256", "--probe-depths", "0", "500",
                                       "2000", "--horizon-reward", "16", "--device", "cpu"), ints, selected))
        diversifier = (_ckpt(ctx.training(f"diversifier_s{d}"), "ckpt_last.pt") if ctx.level == "scratch"
                       else _ckpt(ctx.host("final", d), "ckpt_epoch0.pt"))
        steps += assemble_steps(_donor(ctx, d), _ckpt(ints, "ckpt_last.pt"), diversifier,
                                ctx.host("warm_start", d))
    return steps


def learned_repair_steps(ctx: Context) -> list[Step]:
    """The pretrained repair head (pretraining is not released, so it is part of this plan) spliced onto each final
    solver, then checked on M_2."""
    steps: list[Step] = []
    for d in ctx.runs:
        if ctx.level != "scratch":
            steps.append(pretrain_step(ctx, d))
        donor = _ckpt(ctx.training(f"pretrain_s{d}"), "ckpt_best.pt")
        base = _ckpt(ctx.host("final", d), "ckpt_epoch0.pt")
        out = ctx.host("learned_repair", d)
        steps.append(Step(("nralns", "splice-repair", "--base-checkpoint", base, "--donor-checkpoint", donor,
                           "--donor-sha256", Sha256(donor), "--output-dir", out), (base, donor),
                          (_ckpt(out, "ckpt_epoch0.pt"),)))
        steps.append(Step(("nralns", "assemble-check", out, "--device", "cpu", "--panel-path", ctx.panel("M_2")),
                          (_ckpt(out, "ckpt_epoch0.pt"), ctx.panel("M_2")),
                          (os.path.join(out, "instrument_gates.json"),)))
    return steps


DERIVED = {"h1": h1_steps, "warm_start": warm_start_steps, "learned_repair": learned_repair_steps}


# ---------------------------------------------------------------------------------------------------- panels
def panel_steps(ctx: Context, ids: Iterable[str]) -> list[Step]:
    steps: list[Step] = []
    ids = list(dict.fromkeys(ids))
    for pid in ids:
        spec = PANELS[pid]
        if isinstance(spec, Uniform):
            steps.append(Step(("nralns", "panel", "uniform", ctx.panel(pid), "--panel-id", pid, "--role", spec.role,
                               "--panel-size", str(spec.size), "--n-customers", str(spec.n), "--seed", str(spec.seed)),
                              (), (ctx.panel(pid),), note=pid))
        elif spec == "xml100":
            ins = os.path.join(ctx.cvrplib, CVRPLIB_FILES["xml100_instances"])
            sol = os.path.join(ctx.cvrplib, CVRPLIB_FILES["xml100_solutions"])
            steps.append(Step(("nralns", "panel", "xml100", ctx.panel(pid), "--instances-7z", ins,
                               "--solutions-7z", sol), (ins, sol), (ctx.panel(pid),), note=pid))
    if any(PANELS[p] == "x" for p in ids):
        arc = os.path.join(ctx.cvrplib, CVRPLIB_FILES["x_archive"])
        sol = os.path.join(ctx.cvrplib, CVRPLIB_FILES["x_solutions"])
        steps.append(Step(("nralns", "panel", "x", ctx.panels, "--archive", arc, "--solutions-dir", sol), (arc, sol),
                          tuple(ctx.panel(p) for p in _X), note="X"))
    for pid in ids:
        if PANELS[pid] == "download":
            src = os.path.join(ctx.released_panels, f"{pid}.json")
            steps.append(Step(("cp", src, ctx.panel(pid)), (src,), (ctx.panel(pid),),
                              note=f"{pid}: not generated by this package; from the panel download (--panels)"))
    return steps


# ======================================================================================================================
# the plan
# ======================================================================================================================
def _doc_closure(keys: Iterable[str]) -> list[str]:
    """The DOCS keys with the documents they consume (polish -> its dump; a grant-table pass -> the learned pass)."""
    out: list[str] = []
    for key in keys:
        doc = DOCS[key]
        if isinstance(doc, Polish):
            out += _doc_closure([doc.source])
        if isinstance(doc, Classical) and doc.grant_table:
            out += [k for k, v in DOCS.items() if isinstance(v, Timed) and v.grants == doc.grant_table]
        out.append(key)
    return list(dict.fromkeys(out))


def _needs_limits(keys: Sequence[str]) -> list[str]:
    """Limit keys the documents run at."""
    lk = [DOCS[k].limit_key for k in keys if isinstance(DOCS[k], (Classical, Hgs))]
    return list(dict.fromkeys(x for x in lk if x))


def _hosts(keys: Sequence[str]) -> list[str]:
    hs = [h for k in keys for h in [getattr(DOCS[k], "host", "")] if h in DERIVED]
    return list(dict.fromkeys(hs))


def _doc_panels(keys: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(DOCS[k].panel for k in keys))


def calibration_steps(ctx: Context, limit_keys: Sequence[str]) -> list[Step]:
    steps: list[Step] = []
    record = ctx.result(LIMIT_RECORD)
    for lk in limit_keys:
        cal_key, serves = CALIBRATION[lk]
        cal = doc_steps(ctx, cal_key)
        steps += cal
        docs = [s.outputs[0] for s in cal]
        steps.append(Step(("nralns", "report", "time-limits", record, "--key", lk, "--calibration", *docs,
                           "--serves", *[ctx.panel(p) for p in serves]),
                          tuple(docs) + tuple(ctx.panel(p) for p in serves), (record,), note=f"limit {lk}"))
    return steps


def slim_steps(ctx: Context, gen: Sequence[Step]) -> list[Step]:
    """Slim the unslimmed documents into the released layout (``report slim`` reduces equal-time and HGS documents to
    their compact form by their kind)."""
    full_root = os.path.join(ctx.out, "results", "full_docs")
    rels, traces = [], []
    for s in gen:
        for o in s.outputs:
            if not o.startswith(full_root + os.sep):
                continue
            rel = os.path.relpath(o, full_root)
            rels.append(rel)
            doc = DOCS.get(s.note)
            if isinstance(doc, Eval) and doc.trace:
                traces.append(rel)
    if not rels:
        return []
    argv: tuple[Arg, ...] = ("nralns", "report", "slim", "--out", os.path.join(ctx.out, "results"))
    argv += (("--traces", *traces) if traces else ()) + ("--",) + tuple(rels)
    slim = Step(argv, tuple(os.path.join(full_root, r) for r in rels),
                tuple(ctx.result(r) for r in rels), cwd=full_root,
                note="the released form: per-instance costs (+ traces) without the selection logs")
    return [slim]


def report_steps(ctx: Context, target: Target) -> list[Step]:
    steps = []
    for template in target.report:
        tail = tuple(t.format(out=ctx.out, panels=ctx.panels) for t in template)
        outputs = tuple(x for t, x in zip(template, tail) if "{out}" in t)   # files the report writes (a figure)
        name = " ".join(tail[:2]) if tail[0] == "reference-gaps" else tail[0]
        note = ("inputs not in the released result data" if ctx.level == "results" and name in NOT_RELEASED else "")
        steps.append(Step(("nralns", "report", tail[0], *tail[1:], "--data-root", ctx.data_root), (), outputs,
                          note=note))
    return steps


# Commands that create their own output directory (assemble and splice-repair refuse an existing one; assemble-check
# writes into the directory assemble made).
OWN_DIRECTORY = ("pretrain", "train-head", "select-head", "assemble", "splice-repair", "assemble-check")


def _with_mkdir(steps: list[Step]) -> list[Step]:
    """Prefix one ``mkdir -p`` of every directory the other steps write files into."""
    dirs = sorted({os.path.dirname(o) for s in steps if s.command not in OWN_DIRECTORY for o in s.outputs})
    return ([Step(("mkdir", "-p", *dirs), (), tuple(dirs))] if dirs else []) + steps


@dataclass
class Plan:
    target: str
    level: str
    steps: list[Step] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    stopped: str = ""                     # why the plan ends before the report step


def build_plan(name: str, ctx: Context) -> Plan:
    """The plan of one paper element; it starts with one ``mkdir -p`` of the directories its steps write into."""
    plan = _plan_steps(name, ctx)
    plan.steps = _with_mkdir(plan.steps)
    return plan


def _plan_steps(name: str, ctx: Context) -> Plan:
    target = TARGETS[name]
    plan = Plan(name, ctx.level)
    if ctx.quick:
        plan.notes.append(QUICK_LABEL + f": panels cut to {QUICK_SIZE} instances, one rollout stream, budgets "
                          f"{'/'.join(map(str, QUICK_BUDGETS))}, training runs {list(ctx.runs)}, tiny training")
    if target.scope:
        plan.notes.append("scope: " + target.scope)
    if target.reads:
        plan.notes.append("the paper's numbers: " + ", ".join(display_path(os.path.join(ctx.results, "reads", r))
                                                                for r in target.reads))
    steps: list[Step] = []
    if ctx.level == "results" or not target.checkpoints_ok:
        if ctx.level != "results":
            plan.notes.append(f"`{name}` has no evaluation commands in this package; only the report step on the "
                              "released data is planned")
        steps += report_steps(replace(ctx, level="results"), target)
        if not target.report:
            plan.notes.append(f"`{name}` has no report step on the released data")
        plan.steps = steps
        return plan

    keys = _doc_closure(target.docs)
    if target.panels_only or target.training_only:
        if ctx.level == "scratch":
            steps = panel_steps(ctx, PANELS) if target.panels_only else training_steps(ctx)
        else:
            plan.notes.append("the panels come with the data download (--panels); `--from scratch` builds them"
                              if target.panels_only else
                              "the six solvers are released (--checkpoints); `--from scratch` plans their training")
        plan.steps = steps
        return plan

    limit_keys = _needs_limits(keys)
    if name == "time-limits":
        limit_keys = list(CALIBRATION)
    cal_docs = [CALIBRATION[lk][0] for lk in limit_keys]
    hosts = _hosts(keys)
    panels = _doc_panels(keys + cal_docs) + (["M_2"] if "learned_repair" in hosts else [])
    panels += [p for p in target.report_panels if p not in panels]
    for lk in limit_keys:
        panels += [p for p in CALIBRATION[lk][1] if p not in panels]

    if ctx.level == "scratch":
        steps += panel_steps(ctx, panels)
        steps += training_steps(ctx)
    for h in hosts:
        steps += DERIVED[h](ctx)
    steps += calibration_steps(ctx, limit_keys)
    gen: list[Step] = []
    for k in keys:
        gen += doc_steps(ctx, k)
    steps += gen
    steps += slim_steps(ctx, gen)
    for pid in target.report_panels:
        steps.append(Step(("cp", ctx.panel(pid), ctx.result(f"panels/{pid}.json")), (ctx.panel(pid),),
                          (ctx.result(f"panels/{pid}.json"),)))
    if "reference-gaps" in {t[0] for t in target.report}:
        src = os.path.join(ctx.results, "panels", "X_reference_labels.json")
        steps.append(Step(("cp", src, ctx.result("panels/X_reference_labels.json")), (src,),
                          (ctx.result("panels/X_reference_labels.json"),)))
    if ctx.quick:
        plan.stopped = ("--quick: the report readers need all six training runs, the full panels, the paper's "
                        "rollout streams and budget 2,000; the plan stops before the report step")
    elif tuple(ctx.runs) != RUNS:
        plan.stopped = (f"--runs {' '.join(map(str, ctx.runs))}: the report readers need all six training runs; "
                        "the plan stops before the report step")
    else:
        steps += report_steps(ctx, target)
        if not target.report:
            plan.notes.append(f"`{name}` has no report subcommand")
    plan.steps = steps
    return plan


# ======================================================================================================================
# printing and running
# ======================================================================================================================
def list_text() -> str:
    rows = [(name, t.element, t.title) for name, t in TARGETS.items()]
    w = [max(len(r[i]) for r in rows) for i in range(2)]
    lines = ["nralns reproduce <name> [--from results|checkpoints|scratch] [--run]", ""]
    lines += [f"{r[0]:<{w[0]}}  {r[1]:<{w[1]}}  {r[2]}" for r in rows]
    lines += ["", "`nralns reproduce <name>` prints the plan with what it needs and its cost at the paper's scale."]
    return "\n".join(lines)


def plan_text(plan: Plan, ctx: Context) -> str:
    t = TARGETS[plan.target]
    lines = [f"# nralns reproduce {plan.target} --from {plan.level}", f"# {t.element}: {t.title}"]
    if t.needs:
        lines.append(f"# needs (--from checkpoints): {t.needs}")
    if t.cost != "-":
        lines.append(f"# cost at the paper's scale (wall clock on one H100 + 16 CPUs, h:mm): {t.cost}")
    lines += [f"# {n}" for n in plan.notes]
    if ctx.level != "results" and not ctx.quick:
        lines.append(f"# output: {display_path(ctx.out)}")
    elif ctx.quick:
        lines.append(f"# output: {display_path(ctx.out)}  ({QUICK_LABEL})")
    for s in plan.steps:
        if s.note and (s.argv[0] != "nralns" or s.command in ("report slim",) or s.note.startswith("inputs")):
            lines.append(f"# {s.note}")
        lines.append(s.shell())
    if plan.stopped:
        lines.append(f"# {plan.stopped}")
    if not plan.steps:
        lines.append("# (no commands)")
    return "\n".join(lines)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def run_step(step: Step) -> int:
    a = [x if isinstance(x, str) else _sha256(x.path) for x in step.argv]
    if a[0] == "mkdir":
        for d in a[2:]:
            os.makedirs(d, exist_ok=True)
        return 0
    if a[0] == "cp":
        os.makedirs(os.path.dirname(a[2]), exist_ok=True)
        shutil.copyfile(a[1], a[2])
        return 0
    # the same interpreter and the same package, also from another working directory (``report slim``)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = os.environ | {"PYTHONPATH": os.pathsep.join(filter(None, (root, os.environ.get("PYTHONPATH"))))}
    return subprocess.run([sys.executable, "-m", "nralns", *a[1:]], cwd=step.cwd, env=env).returncode


# Never skipped. equal-time, hgs and polish resume themselves; `report time-limits` adds one key per step to the same
# limit record, so the record's existence does not mean that a step's key is in it.
NEVER_SKIPPED = ("equal-time", "hgs", "polish", "report time-limits")


def done(step: Step) -> bool:
    """A finished step: every declared output exists (commands that resume themselves always rerun)."""
    return (step.argv[0] != "mkdir" and step.command not in NEVER_SKIPPED and bool(step.outputs)
            and all(os.path.exists(o) for o in step.outputs))


def run_plan(plan: Plan) -> int:
    """Run the steps in order, skipping finished ones, stopping at the first failure."""
    for i, step in enumerate(plan.steps, 1):
        if done(step):
            print(f"[{i}/{len(plan.steps)}] done already: {step.shell()}", flush=True)
            continue
        print(f"[{i}/{len(plan.steps)}] {step.shell()}", flush=True)
        rc = run_step(step)
        if rc != 0:
            print(f"reproduce: step {i} failed (exit {rc}); stopping", file=sys.stderr)
            if step.command in ("pretrain", "train-head"):
                print("reproduce: an interrupted training run is continued with "
                      f"`nralns {step.command} --resume <its output directory>`", file=sys.stderr)
            return rc
    if plan.stopped:
        print(f"reproduce: {plan.stopped}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nralns reproduce", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("target", nargs="?", choices=list(TARGETS), metavar="TARGET",
                   help="paper element (see --list): " + ", ".join(TARGETS))
    p.add_argument("--list", action="store_true", help="list the paper elements and exit")
    p.add_argument("--from", dest="level", choices=("results", "checkpoints", "scratch"), default="results",
                   help="starting point (default: %(default)s)")
    p.add_argument("--run", action="store_true", help="execute the plan (default: print it)")
    p.add_argument("--results", default="results", help="the released result data (default: %(default)s)")
    p.add_argument("--checkpoints", default="checkpoints",
                   help="the released solvers: one directory s41 ... s46 per training run, each holding config.json "
                        "and checkpoints/ckpt_epoch0.pt (default: %(default)s)")
    p.add_argument("--panels", default="panels", help="directory of the panel files <id>.json (default: %(default)s)")
    p.add_argument("--cvrplib", default="cvrplib",
                   help="--from scratch: directory holding " + ", ".join(CVRPLIB_FILES.values())
                        + " (default: %(default)s)")
    p.add_argument("--out", default="reproduction", help="output directory (default: %(default)s)")
    p.add_argument("--device", default="cuda:0",
                   help="device of the learned rollouts, of pretraining and of the warm start's one-step-reward "
                        "intensifier training (default: %(default)s)")
    p.add_argument("--workers", type=int,
                   help="number of worker processes of every command (default: the paper's, per command)")
    p.add_argument("--runs", type=int, nargs="+", default=list(RUNS), choices=RUNS, metavar="D",
                   help="training runs (default: all six)")
    p.add_argument("--quick", action="store_true",
                   help="reduced functional check (NOT the paper's protocol): 4 instances, one rollout stream, short "
                        "budgets, one training run, tiny training; stops before the report step")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list or args.target is None:
        print(list_text())
        return 0
    runs = tuple(sorted(set(args.runs)))
    if args.quick and args.runs == list(RUNS):
        runs = (RUNS[0],)
    ctx = Context(level=args.level, results=args.results, checkpoints=args.checkpoints, panels=args.panels,
                  cvrplib=args.cvrplib, out=args.out, device=args.device, workers=args.workers, runs=runs,
                  quick=args.quick)
    plan = build_plan(args.target, ctx)
    if not args.run:
        print(plan_text(plan, ctx))
        return 0
    print(plan_text(plan, ctx).split("\n", 1)[0])
    return run_plan(plan)
