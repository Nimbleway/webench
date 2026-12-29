"""`webench` typed wrong: a missing required option, an invalid value, and a missing subcommand. No network, no keys."""

# ruff: noqa: F811  (tests take the imported fixture as an argument)
from typing import NamedTuple

import pytest

from tests.test_cli import ROOT, FakeApi, ValidateApi, fake, validating  # noqa: F401  (fake and validating are fixtures)
from webench.cli import __main__ as cli

# What the CLI accepts at each level, keyed by the words typed before it.
LEVELS = {
    "": [
        "datasets",
        "run",
        "judge",
        "board",
        "summary",
        "check",
        "costs",
        "router",
        "judge-check",
        "validate",
        "agent",
        "release",
        "site",
    ],
    "router": ["build", "eval", "e2e"],
    "router build": ["plan-providers", "plan-tools", "plan-depth"],
    "judge-check": ["pairwise", "closed-book", "planted-errors"],
}


class Typed(NamedTuple):
    code: int
    out: str
    err: str


def typed(capsys: pytest.CaptureFixture[str], command: str) -> Typed:
    code = cli.run(command.split(), root=ROOT)
    captured = capsys.readouterr()
    return Typed(code=code, out=captured.out, err=captured.err)


# --- a missing required option ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "lines"),
    [
        # pydantic-settings reports this one as the whole command missing.
        ("check", ["webench: check needs --run; see `webench check --help`"]),
        (
            "agent --arm alone",
            [
                "webench: agent needs --model; see `webench agent --help`",
                "webench: agent needs --suite; see `webench agent --help`",
            ],
        ),
        (
            "release benchmark --out x",
            ["webench: release benchmark needs --max-usd; see `webench release benchmark --help`"],
        ),
        (
            "router build plan-tools",
            [
                "webench: router build plan-tools needs --datasets; see `webench router build plan-tools --help`",
                "webench: router build plan-tools needs --out; see `webench router build plan-tools --help`",
            ],
        ),
    ],
)
def test_each_missing_required_option_is_named_with_its_command_and_help(
    fake: FakeApi, capsys: pytest.CaptureFixture[str], command: str, lines: list[str]
) -> None:
    result = typed(capsys, command)
    assert sorted(result.err.splitlines()) == lines
    assert (result.code, result.out, fake.calls) == (2, "", [])


def test_an_empty_positional_is_named_as_the_usage_names_it(
    validating: ValidateApi, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.run(["validate", "", "--suite", "x"], root=ROOT) == 2
    assert capsys.readouterr().err == "webench: validate needs STAGE; see `webench validate --help`\n"
    assert validating.calls == []


def test_an_invalid_value_keeps_its_own_message(fake: FakeApi, capsys: pytest.CaptureFixture[str]) -> None:
    both = typed(capsys, "judge --workers z")
    needs = [line for line in both.err.splitlines() if "needs" in line]
    others = [line for line in both.err.splitlines() if "needs" not in line]
    assert needs == ["webench: judge needs --run; see `webench judge --help`"]
    assert len(others) == 1 and "workers" in others[0] and "valid integer" in others[0]

    invalid_only = typed(capsys, "judge --run x --workers z")
    assert invalid_only.err.splitlines() == others
    assert (both.code, invalid_only.code, fake.calls) == (2, 2, [])


def test_an_unknown_stage_is_refused_in_one_line_naming_all_four(
    validating: ValidateApi, capsys: pytest.CaptureFixture[str]
) -> None:
    result = typed(capsys, "validate pilt --suite x")
    assert len(result.err.splitlines()) == 1 and result.err.startswith("webench:"), result.err
    assert all(f"'{stage}'" in result.err for stage in ("pilot", "half", "full", "replay")), result.err
    assert (result.code, validating.calls) == (2, [])


# --- a missing subcommand ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("level", "names"), LEVELS.items(), ids=[level or "webench" for level in LEVELS])
def test_no_subcommand_lists_the_names_the_cli_accepts(
    fake: FakeApi, capsys: pytest.CaptureFixture[str], level: str, names: list[str]
) -> None:
    command = f"webench {level}".strip()
    result = typed(capsys, level)
    assert result.err == f"{command} needs a subcommand: {', '.join(names)}; see `{command} --help`\n"
    assert (result.code, result.out, fake.calls) == (2, "", [])
