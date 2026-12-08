"""The ``nralns`` command line: every command and sub-command answers ``--help`` under its
own name, and an unknown command is a usage error."""

from __future__ import annotations

import pytest
from support import nralns

from nralns.cli import COMMANDS, Command

# Every leaf command: ``nralns <command>`` or ``nralns <group> <command>``.
LEAVES = [(name,) for name, entry in COMMANDS.items() if isinstance(entry, Command)] + [
    (name, sub) for name, entry in COMMANDS.items() if not isinstance(entry, Command)
    for sub in entry]
GROUPS = {name: entry for name, entry in COMMANDS.items() if not isinstance(entry, Command)}

REPORT_SUBCOMMANDS = (
    "list", "table", "seeds", "curve", "shaw-removal", "reference-gaps", "slim",
    "equal-time-per-instance", "anytime", "time-limits", "nlns-timer", "h1-ablation",
    "learned-repair")


def help_of(capsys: pytest.CaptureFixture[str], *path: str) -> str:
    assert nralns(*path, "--help") == 0
    return capsys.readouterr().out


def test_top_level_help_lists_every_command(capsys: pytest.CaptureFixture[str]) -> None:
    out = help_of(capsys)
    assert out.startswith("usage: nralns <command>")
    for name in COMMANDS:
        assert f"\n  {name} " in out, name


@pytest.mark.parametrize("path", LEAVES, ids=" ".join)
def test_command_help(capsys: pytest.CaptureFixture[str], path: tuple[str, ...]) -> None:
    assert help_of(capsys, *path).startswith(f"usage: nralns {' '.join(path)} ")


@pytest.mark.parametrize("group", GROUPS)
def test_group_help_lists_its_commands(capsys: pytest.CaptureFixture[str], group: str) -> None:
    out = help_of(capsys, group)
    assert out.startswith(f"usage: nralns {group} <command>")
    for sub in GROUPS[group]:
        assert f"\n  {sub} " in out, sub


def test_report_help_lists_its_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    out = help_of(capsys, "report")
    for sub in REPORT_SUBCOMMANDS:
        assert f"\n    {sub}" in out, sub


@pytest.mark.parametrize("sub", REPORT_SUBCOMMANDS)
def test_report_subcommand_help(capsys: pytest.CaptureFixture[str], sub: str) -> None:
    assert help_of(capsys, "report", sub).startswith(f"usage: nralns report {sub} ")


@pytest.mark.parametrize("argv", [("no-such-command",), ("panel", "no-such-panel"), ()],
                         ids=["command", "panel command", "none"])
def test_unknown_or_missing_command_is_a_usage_error(
        capsys: pytest.CaptureFixture[str], argv: tuple[str, ...]) -> None:
    assert nralns(*argv) == 2
    assert "usage: nralns" in capsys.readouterr().err
