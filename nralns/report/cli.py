"""``nralns report <subcommand> [--data-root DIR]``: the paper's tables, figure and inline numbers."""
from __future__ import annotations

import argparse

from . import anytime, equal_time, readers, reference_gaps, shaw_removal, slim, tables
from .common import DEFAULT_DATA_ROOT


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                        help="root of the result data (default: %(default)s, in the working directory)")
    ap = argparse.ArgumentParser(
        prog="nralns report",
        description="The paper's tables, figure and inline numbers, recomputed from the result data under "
                    "--data-root (default: results, in the working directory). `nralns report <subcommand> --help` "
                    "describes one subcommand; `nralns report list` lists the panels, contrasts and presets of the "
                    "tables.")
    sp = ap.add_subparsers(dest="cmd", required=True, metavar="subcommand")
    tables.add_parsers(sp, common)
    shaw_removal.add_parser(sp, common)
    reference_gaps.add_parser(sp, common)
    slim.add_parser(sp)
    equal_time.add_parser(sp, common)
    anytime.add_parser(sp, common)
    readers.add_parsers(sp, common)
    a = ap.parse_args(argv)
    if hasattr(a, "data_root"):
        tables.set_root(a.data_root)
    return a.run(a)

