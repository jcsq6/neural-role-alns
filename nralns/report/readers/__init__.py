"""Analyses behind paper numbers that are not table cells: the equal-time limit T(n), the NLNS timer check, the
H = 1 reward ablation and learned versus classical repair."""
from __future__ import annotations

from . import h1_ablation, learned_repair, nlns_timer, time_limits


def add_parsers(sp, common) -> None:
    time_limits.add_parser(sp, common)
    nlns_timer.add_parser(sp, common)
    h1_ablation.add_parser(sp, common)
    learned_repair.add_parser(sp, common)
