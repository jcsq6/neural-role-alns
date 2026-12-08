# NLNS reference runs

NLNS (Neural Large Neighborhood Search) is the learned large-neighborhood search of

> André Hottung and Kevin Tierney. Neural Large Neighborhood Search for the Capacitated Vehicle Routing Problem.
> ECAI 2020, pages 443-450. IOS Press. doi:10.3233/FAIA200124

with its code and published models at <https://github.com/ahottung/NLNS>. The paper compares against it in Section
5.8 (External References). NLNS itself is not redistributed here (its repository is licensed under the GNU GPL v3);
this directory holds the two patches the paper's NLNS runs were made with.

**Licence.** The two patch files `torch_load.diff` and `warm_timer.diff` are derived from NLNS (they contain lines of
its source) and are distributed under the GNU General Public License v3.0 (text in `COPYING` beside this file), like NLNS itself. The rest of this
repository is under the MIT License (`LICENSE` at the repository root).

## The patches

Both apply to upstream commit `8fd1e83faeb0ecff7986c4e5993f7398e6b6b6f8`, in this order, from the root of an NLNS
checkout (`DOCS` = this directory):

```bash
git clone https://github.com/ahottung/NLNS && cd NLNS && git checkout 8fd1e83faeb0ecff7986c4e5993f7398e6b6b6f8
git apply "$DOCS/torch_load.diff" "$DOCS/warm_timer.diff"
```

(`patch -p1 < "$DOCS/torch_load.diff" && patch -p1 < "$DOCS/warm_timer.diff"` is equivalent.)

Applying both gives the NLNS code of the paper's NLNS runs (the published models are used unchanged). The
patched source is functionally identical to the one the paper's NLNS runs used; only comments and four log / error
message strings differ.

* `torch_load.diff` (one line, `search.py`): `torch.load(model_path, config.device)` becomes
  `torch.load(model_path, config.device, weights_only=False)`, so the published model files load under
  PyTorch >= 2.6, whose `torch.load` defaults to `weights_only=True`. Nothing else changes.
* `warm_timer.diff` (`config.py`, `search.py`, `search_batch.py`, `search_single.py`): new command-line flags, all off
  by default; with every flag absent the code takes upstream's path.
  * `--lns_warm_timer` (single-instance search): upstream starts the per-instance timer before the worker pool is
    spawned and before each worker has loaded its models and the instance. With the flag, each worker reports ready
    after loading, and the timer starts only once all `--lns_nb_cpus` workers are ready. Construction of the initial
    solution stays inside the timer. A worker that fails before it is ready makes the search raise instead of hang.
  * `--lns_worker_burnin` (requires `--lns_warm_timer`): before reporting ready, each worker runs one destroy and
    repair batch on its own copy of the instance, with the NumPy and torch random states saved and restored around it,
    so it consumes no random draws of the search.
  * `--lns_warmup_searches N --lns_warmup_instance PATH`: N untimed, discarded searches before the first timed one.
    Not used for any number in the paper.
  * `--lns_timing_log PATH`: a JSONL record per search (single-instance mode: ready and timer-start times, first-result
    latency, results received, returned duration and its overshoot over the limit, initial and final cost) or per
    batch process and per batch run (batch mode: `setup_s`, `search_s`, `total_s`, iterations, total runtime).
    Observation only.

  Not changed: the search itself (time schedule per reheating, simulated annealing, operator selection, the destroy
  and repair operators, acceptance), the batch-mode timer (it already starts after model load and construction), the
  overshoot past the limit (the parent still blocks on the last in-flight result; it is logged, not corrected), and
  seeding (NLNS is unseeded and its forked workers share one NumPy random state).

## How the paper's NLNS numbers were produced

All runs use NLNS's published uniform 100-customer model (`trained_models/cvrp/altr_C_100`), 10 worker processes,
one GPU, and `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. The batch and single-instance searches at
the time limits were each run three times (`--nb_runs 1` per run for single-instance search).
The test set is NLNS's 10,000-instance, 100-customer `instances/ALTR/vrp100_test_seed1234.pkl`.

* Port check (Section 5.8, "15.90 ... compared with the published 15.99"): batch search with `torch_load.diff` only,
  at NLNS's published limit:
  `main.py --mode eval_batch --model_path trained_models/cvrp/altr_C_100 --instance_path
  instances/ALTR/vrp100_test_seed1234.pkl --lns_nb_cpus 10 --lns_batch_size 1000 --lns_timelimit 3600
  --lns_adaptive_search`.
* Batch search at the set limit (Section 5.8): the same flags with `--lns_timelimit 12143` (= ceil(10,000 T_max(100) / 14)
  with T_max(100) = 17 s), `--lns_max_iterations 1000000000` and `--lns_timing_log`. Its outputs are the shipped
  `results/external/nlns/batch/` (`results_run<r>.txt`, `timing_run<r>.jsonl`), read by `nralns report table nlns`;
  the setup times (6.9-9.1 s) and per-process overshoot (0.2-0.7 s) quoted in Section 5.8 are the `setup_s` and
  `search_s - lns_timelimit` fields of the batch-process records in those timing logs.
* Single-instance search (Section 5.8): `main.py --mode eval_single --model_path trained_models/cvrp/altr_C_100
  --lns_timelimit 17 --lns_reheating_nb 5 --lns_t_min 0.01 --lns_nb_cpus 10 --nb_runs 1 --lns_warm_timer
  --lns_worker_burnin --lns_timing_log ...` on the 300 instances of panel `ALTR100_S300` (five pickles of 60
  instances, in panel order), and with `--lns_timelimit 34` on T^200 converted to an NLNS pickle (the 100-customer
  model applied zero-shot).
  The 300-instance timing logs are the shipped `results/external/nlns/single/`; the T^200 read is
  `results/reads/equal_time_nlns_single_T200.txt`.
* The reheating count (5) and final temperature (0.01) were selected on 40 separate 100-customer instances at a 14 s
  limit (`results/reads/nlns_calibration.txt`).
* Timer check (Section 5.8, 40/40 instances): the 40 calibration instances at 14 s, once with `--lns_warm_timer
  --lns_worker_burnin` and once without, both with `--lns_timing_log`; read by `nralns report nlns-timer`
  (`results/reads/nlns_timer_check.txt`).
