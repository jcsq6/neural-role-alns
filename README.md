# A Graph-Transformer ALNS with Role-Specialized Learned Destroy Operators

This repository holds the code of the paper *A Graph-Transformer ALNS with Role-Specialized Learned Destroy
Operators*: an Adaptive Large Neighborhood Search (ALNS) for the Capacitated Vehicle Routing Problem (CVRP) whose
destroy portfolio is learned. Two role-specialized destroy heads, an intensifier and a diversifier, share one amortized
graph-transformer encoding and run beside classical Shaw removal and classical repair, under uniform operator selection
and simulated-annealing acceptance. The `nralns` command line trains the solver, evaluates it, and recomputes every
table and figure of the paper from result documents.

From the abstract: each head is trained independently on a shared backbone, with an acceptance-aware 16-iteration
multi-step reward which credits long-term gain. Across six independent training runs at 2,000 iterations, the solver
is cheaper than the strongest classical configuration by 1.36 ± 0.04 % on 100-customer instances and by
0.96 ± 0.07 % on CVRPLIB XML100. With heads trained only on 100-customer instances, it scores 2.37 ± 0.09 % better than
the classical configuration at 200 customers, 3.17 ± 0.22 % at 500, and 2.81 ± 0.22 % on 68 CVRPLIB X instances with
n ≤ 500. The lead survives equal wall-clock time at 100 and 200 customers (0.80 ± 0.04 % and 2.14 ± 0.09 %), but
narrows to 0.13 ± 0.07 % on XML100. Swapping either head for its classical counterpart or removing it raises cost.

> TODO (author): the two XML100 figures above predate the re-run on `XML100_S756v2` with `--capacity-tolerance-q`
> (see Capacity checks); replace them with the re-run's.

```bibtex
@misc{squires-kaplan-role-alns,
  title  = {A Graph-Transformer {ALNS} with Role-Specialized Learned Destroy Operators},
  author = {Squires, John and Kaplan, Marcella},
  note   = {TODO (author): venue / identifier},
}
```

## Install

The project uses [uv](https://github.com/astral-sh/uv) and Python 3.12 or newer (`requires-python` in
`pyproject.toml`).

```bash
uv sync                      # the package and its dependencies; the `nralns` command
uv sync --extra hgs          # + PyVRP 0.12.2: `nralns hgs` and `nralns polish`
uv sync --extra plot         # + matplotlib: `nralns report curve --plot`
uv run nralns --help         # the commands, one line each
```

A command that refuses a request (a run directory of the wrong kind, a panel whose digest does not match, a missing
input, an existing output, a time limit measured on other hardware) exits with status 2 and prints the reason on one
line.

On Linux, torch is taken from the CUDA 12.9 wheel index (`[tool.uv.index]` in `pyproject.toml`): the builds the
paper's training and evaluation used. Windows is untested. Another index or a CPU build can be set there;
equal-iteration results are then not guaranteed to be bit-identical (see Determinism). The CVRPLIB panel builders
(`nralns panel xml100`, `nralns panel x`) call the system tool `7z` to unpack the archives.

## Repository layout

| Path | Contents |
|---|---|
| `nralns/cli.py` | the `nralns <command>` dispatcher; `nralns <command> --help` is that command's help |
| `nralns/instance.py`, `graph.py`, `model.py` | CVRP instance; the flattened batch graph and its index layout; the backbone, destroy heads and repair head |
| `nralns/search/` | search state, ALNS loop, repair decoding, classical operators, the classical-slot variants, operator selection |
| `nralns/training/` | `pretrain` (backbone with the repair head), `train-head` (one destroy head), `select-head`, `assemble` / `assemble-check` / `splice-repair` |
| `nralns/evaluation/` | `evaluate` (equal-iteration paired evaluation), `equal-time` (timed comparison), checkpoint loading, worker processes |
| `nralns/panels/` | panel format and digests; `panel uniform`, `panel import`, `panel xml100`, `panel x` |
| `nralns/references/` | `hgs` (HGS through PyVRP) and `polish` (PyVRP local search of dumped routes) |
| `nralns/report/` | `nralns report ...`: the tables, figure and inline numbers, recomputed from result documents |
| `nralns/reproduce.py` | `nralns reproduce`: the commands behind each paper element |
| `docs/nlns/` | the two patches the paper's NLNS runs used, and how they were run |
| `tests/` | the test suite (pytest): each pipeline step on a tiny configuration, the network plumbing (`test_smoke.py`), pinned costs of the classical cells (`test_pinned_costs.py`), the `reproduce` plans and the README commands, the released checkpoints (optional) |

### Data and checkpoints

The six trained solvers, the panels and the result documents are distributed separately from the code. Without
them, the tests, `nralns pretrain`, `train-head`, `select-head`, `assemble`, `panel uniform`, and `evaluate` and
`equal-time` on your own runs and panels work, and `nralns reproduce` prints its plans. Every `nralns report` command,
`nralns reproduce ... --run`, and the examples below that name `checkpoints/`, `panels/` or `results/` need the data
in place.

> TODO (author): download instructions for `checkpoints/`, `panels/` and `results/`.

The commands expect them at the repository root (every path can be given explicitly instead):

| Path | Contents |
|---|---|
| `checkpoints/s41` ... `checkpoints/s46` | one directory per training run, named by its destroy-head seed: `config.json` (the solver configuration), `checkpoints/ckpt_epoch0.pt` (the solver), `portfolio_manifest.json` (assembly record: donors and SHA-256), `instrument_gates.json` (the `assemble-check` record) |
| `panels/<id>.json` | the evaluation and calibration panels of Table 3, by panel id (`H_203_100`, `M_1`, `XML100_S756v2`, ...) |
| `results/equal_iterations/` | evaluation documents per panel: `T100`, `T50`, `T200`, `T500`, `V1`, `V2`, `XML100`, `X`, `nlns_test_set` |
| `results/schemes/` | the training-scheme ablation: `h1`, `h16`, `warm_start` |
| `results/equal_time/` | `time_limits.json` (the paper's limit record; a run that read a copy of it listing more panels under a key pins that copy, shipped beside it as `time_limits_<key>.json`), `timing/` (our timed runs), the classical runs at the limits |
| `results/external/` | `hgs/` and `nlns/` reference runs |
| `results/panels/` | panel files and metadata the reports read |
| `results/reads/` | archived outputs of reads whose inputs are not distributed |

The result documents are slim copies: identity fields and per-instance costs (and, for the solver and classical rows,
best-so-far traces), without the per-iteration selection logs. `nralns report slim` makes them from full documents.

The released panel files are authoritative. `nralns panel uniform` with a panel's recorded seed rebuilds the same
instances, and for every uniform panel but one the same file. The exception is the V_1 panel (`M_1`): its file
records the torch build that generated it (a CUDA 13.0 build of the same torch version), and that record enters the
panel's content digest, so a regenerated V_1 panel has identical instances but a different recorded digest.

### Names in the paper and in the code

Result documents, checkpoints and the command line keep the identifiers the paper's runs recorded. The table maps
them to the paper's names.

| Paper name | Recorded id | Command-line spelling |
|---|---|---|
| our solver | cell `classical_slot_related` (row `ckpt_epoch0+classical_slot_related+rt0.4_14.4_1.0` at the deployed role temperatures); equal-time cell `LDxCR` | `evaluate --cells classical_slot_related --role-temps 0.4 14.4 1.0`; `equal-time --arm learned --cell LDxCR`; report role `solver` |
| intensifier replaced by worst removal | cell `classical_slot_int_rel` | `evaluate --cells classical_slot_int_rel` |
| diversifier replaced by random removal | cell `classical_slot_div_rel` | `evaluate --cells classical_slot_div_rel` |
| intensifier removed / diversifier removed / Shaw slot removed | row suffix `+head_divrel` / `+head_intrel` / `+head_intdiv` | `evaluate --cells classical_slot_related --heads divrel` (`intrel`, `intdiv`) |
| classical portfolio | cell `classical_both`; repair pool `mix` | `evaluate --cells classical_both`; `equal-time --arm classical --classical-repair-pool mix`; report role `portfolio`, contrast `vs_pool` |
| regret-2 ALNS | cell `classical_regret2`; repair pool `regret2` | `evaluate --cells classical_regret2`; `equal-time --arm classical --classical-repair-pool regret2`; report role `regret2`, contrast `vs_r2` |
| V_1, V_2 | `M_1`, `H_6` | `--panel-path panels/M_1.json`, `panels/H_6.json`; report `V1`, `V2` |
| T^50, T^100, T^200, T^500 | `H_203_50`, `H_203_100`, `H_203_200`, `H_203_500` | `panels/H_203_100.json`, ...; report `T50`, `T100`, `T200`, `T500` |
| XML100 | `XML100_S756v2` | `panels/XML100_S756v2.json`; report `XML100` |
| X (n ≤ 500), X (n > 500) | `X_S1` + `X_S2`, `X_S3a` + `X_S3b` | `panels/X_S1.json`, ...; report `X`, `Xbig` |
| P^100 (local-search comparison) | `V_100` | `panels/V_100.json` |
| NLNS set, its 300 single-search instances | `ALTR100_10K_p00` ... `ALTR100_10K_p31` (32 shards, not released), `ALTR100_S300` | `panels/ALTR100_S300.json` |
| C^100, C^200, C^XML (calibration) | `CAL204_100`, `CAL204_200`, `CAL204_XML` | `panels/CAL204_100.json`, ... |

Three more recorded spellings: `equal-time` calls a rollout stream a "reading" (`--reading-seeds`, `reading_seed`;
`evaluate --seeds R` runs R streams); the number of worker processes is set by repeating a device in
`--rollout-devices` and recorded as the fan-out width of the execution pin; the per-instance time limits a timed pass
hands to a classical pass are its grant table (`--grant-out`, `--grant-table`). T_max(n) is recorded under the limit
keys `n100`, `n200` and `XML100`.

## Reproducing the paper

`nralns reproduce` lists the paper elements; `nralns reproduce <name>` prints the commands that produce one of them,
and `--run` executes them in order, stopping at the first failure (finished steps are skipped on a rerun).

```bash
uv run nralns reproduce --list
uv run nralns reproduce headline                       # report Table 5 from results/
uv run nralns reproduce headline --from checkpoints --out repro --device cuda:0
uv run nralns reproduce training --from scratch --runs 41
uv run nralns reproduce headline --from checkpoints --quick --device cpu --run
```

| Name | Paper element |
|---|---|
| `headline` | Table 5: solver against classical ALNS (T^100, V_1, V_2) |
| `convergence` | Figure 2: convergence on T^100 (needs the `plot` extra) |
| `roles` | Table 6: per-head role tests |
| `schemes` | Table 7: training-scheme ablation (H = 16, intensifier warm start with `select-head`, H = 1) |
| `sizes` | Table 8: other instance sizes |
| `benchmarks` | Table 9: XML100 and X, and the gaps to the CVRPLIB reference solutions |
| `time-limits` | Section 4.3: the equal-time limits T_max(n), calibrated on this machine |
| `time` | Table 10: equal time against regret-2 |
| `time-sensitivity` | Section 5.6: regret-2 given our measured time per instance (T^100 and XML100) |
| `hgs` | Table 11: HGS at the equal-time limits |
| `nlns` | Section 5.8: NLNS at the equal-time limit (report step only; NLNS is external) |
| `polish` | Section 5.8: local-search polish of the best routes |
| `selectors` | Section 5.7: selector robustness |
| `shaw-removal` | Section 5.2: removing the classical Shaw slot |
| `learned-repair` | Section 5.9.2: learned versus classical repair (`splice-repair`) |
| `training` | Section 3.7 and Appendix C: the training pipeline of the six runs |
| `panels` | Table 3: the panels |

Three starting points (`--from`):

| Level | What runs | Scale at the paper's settings |
|---|---|---|
| `results` (default) | `nralns report ...` on the released result data (`--results`, default `results/`) | seconds |
| `checkpoints` | the evaluation commands with the paper's arguments on the released solvers (`--checkpoints`) and panels (`--panels`); documents under `--out` in the layout of `results/`, then the report step on them | hours to days of GPU time per table (one H100 + 16 CPUs) |
| `scratch` | also the generated panels (`--cvrplib` for the CVRPLIB archives) and, per training run, pretrain, two head trainings, assembly and check | about 18 h of jobs per training run (Table 4), then as `checkpoints` |

`--device`, `--workers` (the number of worker processes), `--runs` (a subset of the six runs) and `--out` change
where the commands run, not their results. The report step needs all six runs, so a `--runs` subset stops before it.
`--quick` is a functional check, not the paper's protocol: four instances, one rollout stream, budgets 50 and 100, one
run and a tiny training; its output directory ends in `.quick-not-paper-protocol` and it stops before the report step.
`nralns reproduce <name>` also prints what a plan needs and its cost at the paper's scale.

Scope of the plans:

* Equal-time, HGS and local-search numbers depend on the machine. The `time`, `time-limits` and `hgs` plans calibrate
  the limits on the machine they run on; `learned-repair` measures its times per iteration on it.
* The `schemes` plan trains the warm start's one-step-reward intensifier (30,000 updates) on `--device`, as the paper
  did on the GPU; every other head training runs on CPU.
* Six report subcommands read inputs that the released result data does not contain: `learned-repair`,
  `equal-time-per-instance`, `anytime`, `nlns-timer`, `time-limits` and `reference-gaps X`. Their paper values are in
  `results/reads/`; `--from checkpoints` produces the inputs (except for `nlns-timer`).
* NLNS is external code: `docs/nlns/README.md` gives the patches and commands; `nralns reproduce nlns` only plans the
  report step on the released NLNS outputs.

### One training run, step by step

The final scheme for training run 41 (runs 42-46: destroy-head seed d, pretraining seed d + 61), as the paper ran it.
The diversifier and intensifier trainings are independent of each other and run on CPU; pretraining runs on the GPU.

```bash
uv run nralns pretrain --epochs 300 --seed 102 --val-seed 1 --device cuda:0 -o runs/pretrain_s41
uv run nralns train-head --mode intensifier --init-from runs/pretrain_s41/checkpoints/ckpt_best.pt \
    --bank-trajectories 2048 --horizon-score incumbent --updates 3000 --probe-every 1000 --seed 41 \
    --probe-seed 2 --probe-states 256 --probe-depths 0 500 2000 --horizon-reward 16 --device cpu \
    -o runs/intensifier_s41
uv run nralns train-head --mode diversifier --init-from runs/pretrain_s41/checkpoints/ckpt_best.pt \
    --bank-trajectories 2048 --horizon-score best --states-per-update 32 --plateau-frac 0.5 --updates 1000 \
    --probe-every 500 --seed 41 --probe-seed 2 --probe-states 256 --probe-depths 0 500 2000 --horizon-reward 16 \
    --device cpu -o runs/diversifier_s41
uv run nralns assemble --backbone runs/intensifier_s41/checkpoints/ckpt_last.pt \
    --intensifier runs/intensifier_s41/checkpoints/ckpt_last.pt \
    --diversifier runs/diversifier_s41/checkpoints/ckpt_last.pt \
    --related runs/intensifier_s41/checkpoints/ckpt_last.pt -o runs/s41
uv run nralns assemble-check runs/s41 --device cpu
```

`train-head` loads only the backbone of `--init-from` and trains one head; the assembly takes the backbone and every
non-head tensor from `--backbone` and the heads from their head-training checkpoints (the related slot is never
deployed: it runs classical Shaw removal). The assembly writes the solver's `config.json` itself: the paper's solver
configuration (simulated-annealing schedule over the 2,000-iteration horizon, the validation stream `assemble-check`
draws from) with the backbone's architecture. Every field an evaluation reads equals the released runs' `config.json`
(`tests/test_released_checkpoints.py` checks this); `--eval-config FILE` copies a given configuration instead. Without
`-o`, `pretrain` and `train-head` write to a timestamped directory under `runs/pretrain` and `runs/heads`; `-o NAME`
with a bare name puts the run there as well, any other path is taken as given.

Evaluate it on T^100 at the deployed role temperatures (the solver row and both head swaps; the paper ran 14 worker
processes on one GPU), and read Table 5 and its per-run values from the released result data:

```bash
uv run nralns evaluate runs/s41 --epochs 0 \
    --cells classical_slot_related classical_slot_int_rel classical_slot_div_rel --role-temps 0.4 14.4 1.0 \
    --budgets 150 500 2000 --panel-path panels/H_203_100.json --panel-size 320 --seeds 6 --window-unit-stats \
    --rollout-devices cuda:0 cuda:0 cuda:0 cuda:0 cuda:0 cuda:0 cuda:0 cuda:0 cuda:0 cuda:0 cuda:0 cuda:0 cuda:0 cuda:0 \
    --device cuda:0 --out T100_solver.json
uv run nralns report table headline                   # Table 5 (LaTeX; -f md for markdown)
uv run nralns report seeds T100 vs_r2                 # its six per-run values against regret-2
```

`evaluate` resolves a relative `--out` inside the run directory: the document above is `runs/s41/T100_solver.json`.
`nralns reproduce headline --from checkpoints` prints the complete set behind Table 5 (removals, classical rows, V_1
and V_2, the slimming into the released layout, the report on the new documents). The other commands are documented in
`nralns <command> --help`; `nralns report list` lists the panels, contrasts and presets of the tables.

## Protocols behind the paper's numbers

**Role temperatures.** The heads are trained at role temperatures 0.4 (intensifier), 1.8 (diversifier) and 1.0
(related slot), recorded in each checkpoint. The solver is deployed at `--role-temps 0.4 14.4 1.0` (diversifier
14.4, selected on V_1, Appendix E); evaluation rows run at it carry the suffix `+rt0.4_14.4_1.0`. Without the flag,
`evaluate` and `equal-time` use the training temperatures.

**Seeds and rollout streams.** The six training runs are named by their destroy-head seed, 41-46; the backbone of run
d is pretrained with seed d + 61. An evaluation runs `--seeds R` rollout streams per instance (R = 6 on the n = 100
panels, 3 on T^500, 4 on X); stream s uses the seed 9000 + 137 s, so all rows and runs see the same streams. Every
statistic is computed within a training run (stream-averaged cost per instance, paired across instances) and then
summarized over the six runs.

**Equal iterations versus equal time.** Tables 5-9 compare at a fixed iteration budget (2,000; `--budgets` also
records earlier best-so-far costs). Tables 10-11 compare at a common per-instance time limit T_max(n): the classical
solver runs until T_max(n) with its annealing schedule stretched over that time (`equal-time --arm classical
--classical-anneal elapsed-fraction`); our cost is the 2,000-iteration cost, except on instances where a timed rollout
exceeded T_max(n), which are scored at the last logged iteration reached within it.

**Time limits and the hardware pin.** T_max(n) is the maximum time any trained solver needed for its 2,000 iterations
on a calibration panel, rounded up to a whole second (`nralns report time-limits` from `equal-time --arm learned`
runs). The record stores the execution pin it was measured under: CPU model, GPU count and names, number of worker
processes and thread settings. `nralns equal-time --arm classical` refuses a record whose pin differs from the current machine's, and
`nralns hgs` one whose CPU model differs; `--allow-pin-mismatch` runs anyway and records the differences. The shipped
`results/equal_time/time_limits.json` is the paper's record (17 s for n = 100, 34 s for n = 200, 24 s for XML100; one
H100 and 16 CPUs, 14 worker processes). On other hardware, calibrate (the `reproduce` plans do) or accept the
mismatch knowingly. On the XML100 calibration panel the slowest rollout (23.8 s) lies well above the others (99th
percentile 17.8 s); the limit was kept at the rule's value, 24 s, and the record notes this.

**Determinism.** With the same code, checkpoints, panels, seeds and software stack, an equal-iteration evaluation
reproduces the stored costs exactly, with any number of worker processes. Head training on CPU is bit-reproducible on
the same machine with the same thread layout. This does not cover the one head training the paper ran on the GPU, the
warm start's one-step-reward intensifier (30,000 updates, Table 7). Pretraining on the GPU is bit-reproducible only
with `--deterministic` (torch deterministic algorithms), and the paper's pretraining ran without it: the released
solvers' backbones are the reference, and a rerun of pretraining gives a different, statistically equivalent backbone.
On other hardware or other torch builds, floating-point reduction order can change individual trajectories, so costs
agree statistically rather than bitwise: on an RTX 3090 Ti, run 41's solver on T^50 (stream 0, 150 iterations)
reproduces 202 of the 320 released costs exactly, and the panel mean differs by 0.02%
(`tests/test_released_checkpoints.py`). Equal-time results depend on the clock and are not bit-reproducible on any
machine.

**Interrupted runs.** `evaluate` keeps every finished (row, stream) job in its job cache (`--job-cache`, default
`<out>.jobs`): rerunning the same command runs only the missing jobs and writes the same document. `equal-time`,
`hgs` and `polish` continue a matching incomplete document with `--resume`. `train-head --resume <run directory>`
continues from the last checkpoint with the optimizer and generator state restored, so a resumed head training equals
an uninterrupted one when it is given the same `--device` (the device is not stored with the run). `pretrain --resume <run directory>` restores the policy and the optimizer from the last
checkpoint, but its training stream restarts from the seed at the resumed epoch: a resumed pretraining run is
reproducible (the same interruption gives the same result) but does not equal an uninterrupted run. The paper's
pretraining runs were produced this way. `nralns reproduce --run` skips steps whose outputs exist.

## Capacity checks

Demands are stored as float32 ratios d_i / Q, so a route whose integer load is exactly Q sums to 1 only up to rounding.
By default the repair operators accept an insertion when

* classical repair (cheapest, regret-2): the float32 sum of the route's load and the customer's ratio is at most 1;
* the learned repair decoder and the initial nearest-neighbour construction: the double-precision sum of the float32
  ratios is at most 1 + 1e-9.

Both rules reject some exactly-full routes: the classical rule when Q is small, the learned rule far more often (five
ratios 10/50 sum to 1.0000000149 in double precision). On the 756 instances of `XML100_S756v2`, the published optimum is
reachable under the classical rule on 742 (the 14 others are 13 unit-demand instances with Q between 7 and 15, and
`XML100_3175_02`) and under the learned rule on 341: of the 3,617 exactly-full routes of those optima the learned rule
accepts 1,538. Over all 10,000 XML100 instances the published optimum is out of reach on 183 under the classical rule
and on 5,405 under the learned rule (`nralns panel xml100 --report` writes these counts).

`--capacity-tolerance-q` (`evaluate`, `equal-time`) adds a slack of 0.5 / Q_j to every repair check of instance j (Q_j
from the panel's `cvrplib` block, else the panel's capacity). For integer demands this is exact: an exactly-full route
sums to 1 up to rounding far below 0.5 / Q_j, and an over-full one to about 1 + 1 / Q_j or more, so every exactly-full
route is accepted and every over-full one rejected. `evaluate --capacity-tolerance-q-initial` applies the same slack to
the initial construction; it adds no row suffix and no paper result uses it.

The paper's XML100 results use `--capacity-tolerance-q` on every cell with classical repair: the equal-iteration solver,
regret-2 and portfolio rows, our timed runs and regret-2 at T_max, and both passes of the per-instance time check. HGS
has its own integer capacity check and runs without it, and T_max for XML100 comes from the calibration without it.
Every other result runs with the default rules, including all training and the learned-repair comparison of Section
5.9.2: that comparison was measured under the default learned rule, and the repair head was pretrained under it.

Documents record the flag. `evaluate` suffixes every row with `+capq` and writes `capacity_tolerance_q` (`rule`,
`slack`, `capacities`, `capacity_sources`, and `learned_repair_rule` when learned-repair cells run) and
`capacity_tolerance_q_row_suffix`; `--capacity-tolerance-q-initial` writes `capacity_tolerance_q_initial`. `equal-time`
writes the record under `invocation.capacity_tolerance_q` and each row's `capacity_tolerance_q` (`capacity`, `slack`); a
grant table carries the record and marks each row `capacity_tolerance_q: true`, the classical pass that consumes it
records `grant_source.capacity_tolerance_q: true`, and a classical pass must use the flag exactly when its grant table
was measured with it. `nralns report` reads the XML100 documents of our solver and of the classical solvers only when
they carry the record, and refuses the others.

## What differs from the code that produced the paper's numbers

* Development-only code paths (earlier training schemes, diagnostics and options no reported number uses) were
  removed, and flags whose only paper value is now fixed were dropped.
* The behaviour of this release was checked against the original code by A/B runs of every pipeline step on reduced
  instances: pretraining, both head trainings, head selection, assembly and its checks, the repair splice, the panel
  builders, evaluation, equal-time, HGS, local-search polish and every report. Costs, trained weights and document
  digests are bit-identical.
* The equal-time learned arm in this release no longer executes bookkeeping inside the timed loop that only recorded
  training data. Costs and trajectories are identical; the time per iteration is lower: by 3.5 % (median ratio 0.965
  over 48 paired rollouts of the n = 100 calibration panel, one worker process, RTX 3090 Ti). The effect on the paper's
  hardware with 14 worker processes was not measured. The shipped time-limit record is the paper's.

## External references

* HGS: T. Vidal, Hybrid genetic search for the CVRP: Open-source implementation and SWAP* neighborhood, *Computers &
  Operations Research* 140 (2022) 105643, through PyVRP 0.12.2: N. A. Wouda, L. Lan, W. Kool, PyVRP: A high-performance
  VRP solver package, *INFORMS Journal on Computing* 36(4) (2024) 943-955, doi:10.1287/ijoc.2023.0055
  (`uv sync --extra hgs`).
* NLNS: A. Hottung, K. Tierney, Neural Large Neighborhood Search for the Capacitated Vehicle Routing Problem, ECAI 2020;
  not redistributed, see `docs/nlns/README.md`.
* XML100: E. Queiroga, R. Sadykov, E. Uchoa, T. Vidal, 10,000 optimal CVRP solutions for testing machine learning
  based heuristics, AAAI-22 Workshop on Machine Learning for Operations Research (ML4OR), 2022. The instances and
  solutions come from CVRPLIB (https://galgos.inf.puc-rio.br/cvrplib/en/xml100; archives
  https://galgos.inf.puc-rio.br/cvrplib/uploads/files/xml100/instances.7z and .../xml100/solutions.7z), saved as
  `xml100_instances.7z` and `xml100_solutions.7z`; `nralns panel xml100` builds `XML100_S756v2` from them (the `_01`
  and `_02` instances of all 378 generator groups). The panel is built from the solutions archive with SHA-256
  `69239d2385919c8b009ff6472fa72ade1e47b7deb9a436495f237f44943e011b` (the version CVRPLIB served in December 2026);
  `nralns panel xml100` refuses any other.
* X: E. Uchoa, D. Pecin, A. Pessoa, M. Poggi, T. Vidal, A. Subramanian, New benchmark instances for the Capacitated
  Vehicle Routing Problem, *European Journal of Operational Research* 257(3) (2017) 845-858,
  doi:10.1016/j.ejor.2016.08.012. The instance archive `X.7z` and the best-known solutions come from CVRPLIB
  (`nralns panel x`; the panels use the best-known solutions as of 8 October 2026, recorded in the released panels,
  not the `.sol` files inside the archive).

## Tests

```bash
uv run pytest                                              # the test suite (about a minute on CPU)
uv run python tests/test_smoke.py                          # shapes, finiteness, one backward pass (seconds, CPU)
NRALNS_TEST_CHECKPOINTS=checkpoints uv run pytest tests/test_released_checkpoints.py   # the six released solvers
```

`uv sync` installs the `dev` dependency group (pytest) by default. The released-checkpoint tests are skipped unless
`NRALNS_TEST_CHECKPOINTS` names the `checkpoints/` directory of the data download (`s41` ... `s46`); the one that
compares a solver's costs with a released result document also needs `panels/` and `results/` beside it and a CUDA
device, since the released documents were computed with the GPU's random streams. `tests/test_pinned_costs.py` compares
the classical cells with costs recorded in the file; a different torch build may need them re-recorded (the failure
message prints the new values).

## Licence and contact

The code is released under the MIT License (`LICENSE`), Copyright (c) 2026 John Squires and Marcella Kaplan.
Exception: the two patch files `docs/nlns/torch_load.diff` and `docs/nlns/warm_timer.diff` are derived from NLNS and are
distributed under the GNU General Public License v3.0, like NLNS itself (see `docs/nlns/README.md`).

Questions and problems: the repository's issue tracker.
