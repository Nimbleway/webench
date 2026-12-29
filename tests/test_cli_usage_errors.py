"""`webench` typed incompletely: a missing required option, and a missing subcommand. No network, no keys."""

import re
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from webench import api as real_api
from webench.cli import __main__ as cli
from webench.cli import commands, env

ROOT = Path(__file__).resolve().parents[1]
ENV = {"EXA_API_KEY": "exa-secret-value-123456", "VALAR_API_KEY": "valar-secret-value-123456"}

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
    "router build": ["plan-tools", "plan-depth", "plan-providers"],
    "costs": ["reconcile"],
    "judge-check": ["pairwise", "closed-book", "planted-errors"],
    "release": ["run", "report", "benchmark"],
    "site": ["export"],
}
# Names no sentence would hold by chance, so one listed at another level is a mistake.
DISTINCTIVE = {
    *("datasets", "costs", "router", "judge-check", "validate", "site", "e2e", "eval", "reconcile", "benchmark"),
    *("plan-tools", "plan-depth", "plan-providers", "pairwise", "closed-book", "planted-errors"),
}


class FakeApi:
    """Records the calls a command would start and refuses them; rules, models and errors are the real api's."""

    STARTS = ("suites", "plan", "checks", "run", "plan_judge", "judge", "board", "summary", "reconcile_costs")

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> Any:
        if name not in self.STARTS:
            return getattr(real_api, name)

        def refuse(*args: Any, **kwargs: Any) -> None:
            self.calls.append(name)
            raise real_api.WebenchError(f"{name} was started")

        return refuse


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    api = FakeApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: dict(ENV))  # never the developer's own key files
    return api


class Typed(NamedTuple):
    code: int
    out: str
    err: str


def typed(capsys: pytest.CaptureFixture[str], command: str) -> Typed:
    """What a shell sees: like Python itself, a SystemExit holding a text prints it to stderr and exits 1."""
    extra = ""
    try:
        code = cli.run(command.split(), root=ROOT)
    except SystemExit as e:
        if isinstance(e.code, str):
            code, extra = 1, e.code
        else:
            code = e.code or 0
    captured = capsys.readouterr()
    return Typed(code=code, out=captured.out, err=captured.err + extra)


# --- a missing required option ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "lines"),
    [
        ("judge", ["webench: judge needs --run; see `webench judge --help`"]),
        ("summary", ["webench: summary needs --run; see `webench summary --help`"]),
        (
            "judge-check pairwise",
            ["webench: judge-check pairwise needs --run; see `webench judge-check pairwise --help`"],
        ),
        (
            "judge-check closed-book",
            ["webench: judge-check closed-book needs --suite; see `webench judge-check closed-book --help`"],
        ),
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
        (
            "site export --board b --base c --out d",
            ["webench: site export needs --run-date; see `webench site export --help`"],
        ),
    ],
)
def test_each_missing_required_option_is_named_with_its_command_and_help(
    fake: FakeApi, capsys: pytest.CaptureFixture[str], command: str, lines: list[str]
) -> None:
    result = typed(capsys, command)
    assert sorted(result.err.splitlines()) == lines
    assert (result.code, result.out, fake.calls) == (2, "", [])


def test_an_invalid_value_keeps_its_own_message(fake: FakeApi, capsys: pytest.CaptureFixture[str]) -> None:
    both = typed(capsys, "judge --workers z")
    needs = [line for line in both.err.splitlines() if "needs" in line]
    others = [line for line in both.err.splitlines() if "needs" not in line]
    assert needs == ["webench: judge needs --run; see `webench judge --help`"]
    assert len(others) == 1 and "workers" in others[0] and "valid integer" in others[0]

    invalid_only = typed(capsys, "judge --run x --workers z")
    assert invalid_only.err.splitlines() == others
    assert (both.code, invalid_only.code, fake.calls) == (2, 2, [])


def test_a_bare_check_names_its_required_option(fake: FakeApi, capsys: pytest.CaptureFixture[str]) -> None:
    result = typed(capsys, "check")
    assert result.err.splitlines() == ["webench: check needs --run; see `webench check --help`"]
    assert (result.code, result.out, fake.calls) == (2, "", [])


# --- a missing subcommand ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("level", "names"), LEVELS.items(), ids=[level or "webench" for level in LEVELS])
def test_no_subcommand_lists_the_names_the_cli_accepts(
    fake: FakeApi, capsys: pytest.CaptureFixture[str], level: str, names: list[str]
) -> None:
    result = typed(capsys, level)
    pointer = f"webench {level} --help".replace("  ", " ")
    assert pointer in result.err
    assert (result.code, result.out, fake.calls) == (2, "", [])

    words = set(re.findall(r"[\w-]+", result.err.replace(pointer, ""))) - set(level.split())
    assert set(names) <= words
    assert words & DISTINCTIVE == set(names) & DISTINCTIVE
    assert not {word for word in words if "_" in word or word == "validation"}

    for name in names:
        shown = typed(capsys, f"{level} {name} --help")
        assert shown.code == 0, f"`webench {level} {name}` is listed but refused: {shown.err}"
        path = ["usage:", "webench", *level.split(), name]
        assert shown.out.split()[: len(path)] == path
