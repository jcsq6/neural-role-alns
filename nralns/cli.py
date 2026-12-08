"""``nralns <command>``: the single entry point of the release.

Each command is one step of the paper's pipeline. The dispatcher owns no flags: it imports
the command's module on demand and hands it the rest of the command line, so
``nralns <command> --help`` is that command's own help.
"""

from __future__ import annotations

import importlib
import sys
import warnings
from collections.abc import Mapping
from dataclasses import dataclass

# PyG suggests installing torch-scatter on every scatter(reduce="max"); the fallback is exact.
warnings.filterwarnings("ignore", message=".*usage of `scatter\\(reduce='max'\\)` can be accelerated via the 'torch-scatter' package.*")


class Refusal(Exception):
    """A request the command refuses: a missing or mismatching input, an existing output, a
    machine that differs from the one a time limit was measured on. ``nralns`` prints the
    message on stderr and exits with status 2; any other exception is a defect and keeps
    its traceback."""


@dataclass(frozen=True)
class Command:
    module: str
    function: str
    help: str
    # The module serves several commands with one parser and takes the command name as its
    # first argument (its subcommand).
    forward: bool = False


COMMANDS: dict[str, Command | dict[str, Command]] = {
    "pretrain": Command("nralns.training.pretrain", "main",
                        "pretrain the backbone with the repair head (Section 3.7, Appendix C)"),
    "train-head": Command("nralns.training.heads", "main",
                          "train one destroy head, intensifier or diversifier (Section 3.7)"),
    "select-head": Command("nralns.training.head_selection", "main",
                           "select a one-step-reward head checkpoint on the held-out probe "
                           "(Section 5.3, Table 7)"),
    "assemble": Command("nralns.training.assemble", "main",
                        "assemble the solver checkpoint from a backbone and trained heads "
                        "(Section 3.7)", forward=True),
    "assemble-check": Command("nralns.training.assemble", "main",
                              "check an assembled solver: head reproduction, null splice, "
                              "frozen tensors", forward=True),
    "splice-repair": Command("nralns.training.assemble", "main",
                             "replace the repair head of a solver checkpoint (Section 5.9.2)",
                             forward=True),
    "panel": {
        "uniform": Command("nralns.panels.uniform", "main",
                           "a uniform random panel (Section 4.1, Table 3)"),
        "import": Command("nralns.panels.cvrplib", "main",
                          "a panel from CVRPLIB .vrp / .sol files (Section 4.3)", forward=True),
        "xml100": Command("nralns.panels.cvrplib", "main",
                          "the XML100 benchmark panel (Section 4.3, Table 3)", forward=True),
        "x": Command("nralns.panels.cvrplib", "main",
                     "the CVRPLIB X benchmark panels (Section 4.3, Table 3)", forward=True),
    },
    "evaluate": Command("nralns.evaluation.paired", "main",
                        "equal-iteration paired evaluation on a panel (Section 4.4, Tables 5-9)"),
    "equal-time": Command("nralns.evaluation.equal_time", "main",
                          "equal-time comparison with classical ALNS (Section 5.6, Table 10)"),
    "hgs": Command("nralns.references.hgs", "main",
                   "HGS reference at the common time limits (Section 5.8, Table 11)"),
    "polish": Command("nralns.references.local_search", "main",
                      "PyVRP local-search polish of dumped best routes (Section 5.8)"),
    "report": Command("nralns.report.cli", "main",
                      "the paper's tables, figure and inline numbers from result data (Section 5)"),
    "reproduce": Command("nralns.reproduce", "main",
                         "the commands that reproduce one table, figure or protocol of the paper"),
}

_GROUP_HELP = {
    "panel": "build an evaluation panel: uniform, CVRPLIB import, XML100, X (Sections 4.1 and 4.3, Table 3)",
}


def _usage(prog: str, table: Mapping[str, Command | Mapping[str, Command]]) -> str:
    width = max(len(name) for name in table)
    lines = [f"usage: {prog} <command> [args ...]", "", "commands:"]
    for name, entry in table.items():
        text = entry.help if isinstance(entry, Command) else _GROUP_HELP[name]
        lines.append(f"  {name:<{width}}  {text}")
    lines += ["", f"`{prog} <command> --help` shows the help of one command."]
    return "\n".join(lines)


def _dispatch(prog: str, table: Mapping[str, Command | Mapping[str, Command]],
              argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage(prog, table), file=sys.stdout if argv else sys.stderr)
        return 0 if argv else 2
    name, rest = argv[0], argv[1:]
    entry = table.get(name)
    if entry is None:
        print(_usage(prog, table), file=sys.stderr)
        print(f"{prog}: unknown command {name!r}", file=sys.stderr)
        return 2
    if not isinstance(entry, Command):
        return _dispatch(f"{prog} {name}", entry, rest)
    run = getattr(importlib.import_module(entry.module), entry.function)
    try:
        return int(run([name, *rest] if entry.forward else rest) or 0)
    except Refusal as exc:
        print(f"{prog} {name}: error: {exc}", file=sys.stderr)
        return 2


def main(argv: list[str] | None = None) -> int:
    return _dispatch("nralns", COMMANDS, sys.argv[1:] if argv is None else list(argv))
