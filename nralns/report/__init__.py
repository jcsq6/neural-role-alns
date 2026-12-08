"""Reporting: the paper's tables, figure and inline numbers, recomputed from the result data.

    nralns report <subcommand> [--data-root results/] ...

``--data-root`` is the release result data (default ``results`` in the working directory); every subcommand is stdlib
only except ``curve --plot`` (matplotlib). Table, figure and section numbers are the paper's:

    table <preset>            Tables 5 (headline), 6 (roles), 7 (schemes), 8 (sizes), 9 (benchmarks), 10 (time) and
                              11 (hgs) as LaTeX (``-f md`` / ``-f csv``); preset nlns prints the NLNS comparison of
                              Section 5.8, which has no table; explicit ``--panels/--contrasts/--cols`` selections give
                              the other panel x contrast numbers quoted in Sections 5.6 and 5.8
    seeds <panel> <contrast>  the per-training-run values (D, SE, t, Gap) behind a table cell, as quoted per run in
                              Section 5
    curve T100                Figure 2 and its numbers in Section 5.1 (Gap per iteration, the 90% milestones);
                              ``--plot FILE`` draws it
    list                      the panels, contrasts, columns and presets ``table`` knows
    shaw-removal              the classical Shaw slot removal on T^100 (Section 5.2)
    reference-gaps XML100|X   gaps to the published optima / best-known solutions (Section 5.5)
    equal-time-per-instance   the XML100 rows of Tables 10 and 11 from per-instance differences (Section 5.6); needs the
                              unslimmed docs
    anytime                   the equal-time sensitivity check (regret-2 given our time per instance, annealed by
                              iterations; Section 5.6)
    time-limits               the time limits T(n) of the equal-time comparisons (Section 4.3), as a limit record for
                              this machine from calibration runs
    nlns-timer                the NLNS timer check (40/40 instances, cost change, paired t; Section 5.8)
    h1-ablation               the H = 1 row of Table 7 with its per-run role-test t's, and the reward density of the
                              training runs (Section 5.3)
    learned-repair            learned versus classical repair: costs and per-iteration time (Section 5.9.2)
    slim                      writes the slim copies of result docs the data root holds (data preparation)

The inputs of learned-repair, equal-time-per-instance, anytime, nlns-timer, time-limits and ``reference-gaps X`` are not
part of the shipped result data; each says which file it is missing. The paper's values from them are in the archived
reads.

``results/reads/*.txt`` are archived outputs of the original analysis scripts, in their original notation (panel and
solver codes of the experiment logs: H_203_<n> = T^n, H_6 = V_2, M_1 = V_1, V_100 = P^100, XML100_S756v2 = XML100,
ALTR100 = the NLNS test set, CAL204_<n> = C^n, L1 = our solver, CR2 / R2 = regret-2, MIX / CCC = the classical
portfolio). They carry the paper numbers whose inputs the release does not ship:

    reference_gaps.txt                 Section 5.5: official gaps to the reference solutions on X (n <= 500), by group
    equal_time_ours.txt                Section 4.3: our time per instance on the evaluation panels (median, max 19.4 /
                                       32.0 / 23.8 s, the 49 of 1,920 over-limit pairs, the replacement effect)
    equal_time_classical.txt           Section 5.6, Table 10: regret-2 and the classical portfolio at T as read when run
    equal_time_hgs.txt                 Section 5.8, Table 11: HGS at T, its build / pre-search / overshoot times and the
                                       other distance arms
    nlns_calibration.txt               Section 5.8: the reheating count (5) and final temperature (0.01) of NLNS's
                                       single-instance search, selected on 40 separate instances
    nlns_timer_check.txt               Section 5.8: the NLNS timer check (40/40, cost change -0.013, paired t -0.6)
    equal_time_nlns_single.txt         Section 5.8: NLNS single-instance search on 300 instances of its test set at T
    equal_time_nlns_single_T200.txt    Section 5.8: NLNS single-instance search, zero-shot on T^200 at T(200)
    ls_polish_solver.txt               Section 5.8: local-search polish of our solver on P^100 (lead over regret-2 after
                                       polishing 0.20-0.22, 94-95% retained, polish gain 0.096-0.110% ours, 0.18%
                                       regret-2)
    ls_polish_regret2.txt              Section 5.8: the regret-2 arm of that polish (its dumps and polished costs, which
                                       ls_polish_solver.txt reuses)
    selector_sensitivity.txt           Section 5.7: roulette and floored selection on V_2 (lead over the classical
                                       portfolio >= 0.28 under the same selector, change vs uniform <= 0.016, our cost
                                       change under roulette +0.003 as the six-run mean of A_L)
    h1_reward_density.txt              Section 5.3: reward density of the H = 1 training runs (the diversifier's nonzero
                                       reward share 41-42% vs 53-56% at H = 16: rH_nonzero_state_frac)
    learned_repair.txt                 Section 5.9.2: learned versus classical repair, costs
    learned_repair_timing.txt          Section 5.9.2: learned versus classical repair, time per iteration
"""
