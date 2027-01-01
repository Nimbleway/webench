"""`webench`: list options take space-separated and comma-separated values, looked up per command. Only parses: nothing
runs."""

from pathlib import Path
from typing import Any

import pytest
from pydantic_settings import get_subcommand

from webench.cli import __main__ as cli
from webench.cli.settings import Webench

AGENT = ["agent", "--model", "m", "--arm", "nimble-mcp", "--suite", "s", "--harness", "codex"]
BENCHMARK = ["release", "benchmark", "--out", "o", "--max-usd", "1"]


def parse(argv: list[str]) -> Any:
    return get_subcommand(Webench(_cli_parse_args=cli.join_lists(argv)), is_required=True)


@pytest.mark.parametrize(
    ("argv", "option", "expected"),
    [
        pytest.param([*AGENT, "--ids", "q7", "q8", "q9", "--limit", "3"], "ids", ["q7", "q8", "q9"], id="ids-middle"),
        pytest.param([*AGENT, "--name", "run", "--ids", "a", "b"], "ids", ["a", "b"], id="ids-after-a-value-named-run"),
        pytest.param(
            ["agent", "--budgets-ids", "a", "b", "--ids", "c", "d", *AGENT[1:]],
            "budgets_ids",
            ["a", "b"],
            id="budgets-before-ids",
        ),
        pytest.param(
            [*BENCHMARK, "--limit", "1", "--skip-vendors", "linkup", "brave"],
            "skip_vendors",
            ["linkup", "brave"],
            id="skip-vendors-last",
        ),
    ],
)
def test_list_options_read_spaces_like_commas(argv: list[str], option: str, expected: list[str]) -> None:
    start = argv.index("--" + option.replace("_", "-")) + 1
    commas = [*argv[:start], ",".join(expected), *argv[start + len(expected) :]]
    for form in (argv, commas):
        sub = parse(form)
        command = sub.benchmark if argv[0] == "release" else sub
        assert getattr(command, option) == expected


def test_run_ids_stays_one_csv_path_beside_the_tool() -> None:
    command = parse(["run", "--ids", "x.csv", "search", "--suite", "s", "--dry-run"])
    assert command.tool == "search"
    assert command.ids == Path("x.csv")
    assert command.suite == "s"
    assert command.dry_run is True


def test_check_run_takes_one_folder_per_flag(capsys: pytest.CaptureFixture[str]) -> None:
    assert parse(["check", "--rules", "r", "--run", "a", "--run", "b"]).run == [Path("a"), Path("b")]
    with pytest.raises(SystemExit):
        parse(["check", "--rules", "r", "--run", "a", "b"])
    assert "unrecognized arguments: b" in capsys.readouterr().err
