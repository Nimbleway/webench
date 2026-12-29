"""`webench`: list options take space-separated and comma-separated values, looked up per command. ``dispatch`` is
replaced by a recorder, so nothing runs. No network, no keys."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from webench.cli import __main__ as cli
from webench.cli import commands, env

ROOT = Path(__file__).resolve().parents[1]
AGENT = ["agent", "--model", "m", "--arm", "nimble-mcp", "--suite", "s", "--harness", "codex"]
BENCHMARK = ["release", "benchmark", "--out", "o", "--max-usd", "1"]


class Recorder:
    """Stands in for ``commands.dispatch``: keeps each parsed command and runs nothing."""

    def __init__(self) -> None:
        self.parsed: list[Any] = []

    def dispatch(self, sub: Any, root: Path, run_env: Mapping[str, str]) -> int:
        self.parsed.append(sub)
        return 0

    def parse(self, argv: list[str]) -> Any:
        """The one command ``argv`` parses to. The parser exits on a value it can't place: that is a failure here."""
        try:
            code: object = cli.run(argv, root=ROOT)
        except SystemExit as e:
            code = f"parser exit {e.code}"
        assert code == 0, f"webench {' '.join(argv)}"
        return self.parsed.pop()


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(commands, "dispatch", recorder.dispatch)
    monkeypatch.setattr(env, "run_env", lambda root: {})  # never the developer's own key files
    return recorder


@pytest.mark.parametrize(
    ("argv", "option", "expected"),
    [
        pytest.param([*AGENT, "--ids", "a", "b"], "ids", ["a", "b"], id="ids-last"),
        pytest.param([*AGENT, "--ids", "q7", "q8", "q9", "--limit", "3"], "ids", ["q7", "q8", "q9"], id="ids-middle"),
        pytest.param(["agent", "--ids", "a", "b", *AGENT[1:]], "ids", ["a", "b"], id="ids-first"),
        pytest.param([*AGENT, "--name", "run", "--ids", "a", "b"], "ids", ["a", "b"], id="ids-after-a-value-named-run"),
        pytest.param(
            [*AGENT, "--cost-budget", "told", "--budgets-ids", "a", "b"], "budgets_ids", ["a", "b"], id="budgets-last"
        ),
        pytest.param(
            [*AGENT, "--budgets-ids", "p1", "p2", "p3", "--cost-budget", "told"],
            "budgets_ids",
            ["p1", "p2", "p3"],
            id="budgets-middle",
        ),
        pytest.param(
            ["agent", "--budgets-ids", "a", "b", "--ids", "c", "d", *AGENT[1:]],
            "budgets_ids",
            ["a", "b"],
            id="budgets-before-ids",
        ),
        pytest.param(
            ["agent", "--budgets-ids", "a", "b", "--ids", "c", "d", *AGENT[1:]],
            "ids",
            ["c", "d"],
            id="ids-after-budgets",
        ),
        pytest.param(
            [*BENCHMARK, "--limit", "1", "--skip-vendors", "linkup", "brave"],
            "skip_vendors",
            ["linkup", "brave"],
            id="skip-vendors-last",
        ),
        pytest.param(
            ["release", "benchmark", "--skip-vendors", "exa", "tavily", "jina", *BENCHMARK[2:], "--limit", "1"],
            "skip_vendors",
            ["exa", "tavily", "jina"],
            id="skip-vendors-first",
        ),
    ],
)
def test_list_options_read_spaces_like_commas(
    recorder: Recorder, argv: list[str], option: str, expected: list[str]
) -> None:
    start = argv.index("--" + option.replace("_", "-")) + 1
    commas = [*argv[:start], ",".join(expected), *argv[start + len(expected) :]]
    for form in (argv, commas):
        sub = recorder.parse(form)
        command = sub.benchmark if argv[0] == "release" else sub
        assert getattr(command, option) == expected


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["run", "--ids", "x.csv", "search", "--suite", "s", "--dry-run"], id="ids-before-tool"),
        pytest.param(["run", "search", "--ids", "x.csv", "--suite", "s", "--dry-run"], id="ids-after-tool"),
    ],
)
def test_run_ids_stays_one_csv_path_beside_the_tool(recorder: Recorder, argv: list[str]) -> None:
    command = recorder.parse(argv)
    assert command.tool == "search"
    assert command.ids == Path("x.csv")
    assert command.suite == "s"
    assert command.dry_run is True
