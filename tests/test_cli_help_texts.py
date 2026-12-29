"""What `webench --help` tells a reader: every value, option and positional is explained. No network, no keys."""

import re
from collections.abc import Iterator
from typing import get_args

import pytest
from pydantic import BaseModel

from tests.test_cli import ROOT, ValidateApi, validating  # noqa: F401  (validating is a fixture)
from webench.cli import __main__ as cli
from webench.cli.settings import Webench

SPENDING = {
    ("run",),
    ("judge",),
    ("judge-check", "pairwise"),
    ("judge-check", "closed-book"),
    ("judge-check", "planted-errors"),
    ("validate",),
    ("agent",),
    ("release", "run"),
    ("release", "benchmark"),
}
SPENDING_GROUPS = {("judge-check",), ("release",)}
STAGES = ("pilot", "half", "full", "replay")


@pytest.fixture
def wide(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "1000")  # argparse would otherwise also wrap inside names like judge-check


def help_of(path: tuple[str, ...], capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit) as exited:
        cli.run([*path, "--help"], root=ROOT)
    assert exited.value.code == 0
    return capsys.readouterr().out


def command_text(path: tuple[str, ...], capsys: pytest.CaptureFixture[str]) -> str:
    """What --help says of the command itself: after the usage, before the first list of arguments."""
    out = help_of(path, capsys)
    found = re.search(r"\n\n(.*?)^(?:positional arguments|options|subcommands):", out, flags=re.MULTILINE | re.DOTALL)
    assert found, out
    return " ".join(found.group(1).split())


def top_level_rows(capsys: pytest.CaptureFixture[str]) -> dict[str, str]:
    """Each command `webench --help` lists, with its text."""
    listed = help_of((), capsys).split("\nsubcommands:\n")[1]
    rows = re.findall(r"^    (\S+)(.*?)(?=^    \S|\Z)", listed, flags=re.MULTILINE | re.DOTALL)
    return {name: " ".join(text.split()) for name, text in rows}


def command_models(
    model: type[BaseModel], path: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], type[BaseModel]]]:
    """Every command and group below ``model``, by the path a user types."""
    for name, field in model.model_fields.items():
        for arg in get_args(field.annotation):
            if isinstance(arg, type) and issubclass(arg, BaseModel):
                below = (*path, (field.alias or name).replace("_", "-"))
                yield below, arg
                yield from command_models(arg, below)


def positional_help(command: str, capsys: pytest.CaptureFixture[str]) -> str:
    """The "positional arguments" section of the command's --help, on one line."""
    out = help_of((command,), capsys)
    section = re.search(r"^positional arguments:\n(.*?)^options:", out, flags=re.MULTILINE | re.DOTALL)
    assert section, out
    return " ".join(section.group(1).split())


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text))


def test_help_describes_every_tool_and_stage_with_its_question_count(capsys: pytest.CaptureFixture[str]) -> None:
    tool = positional_help("run", capsys)
    assert {"search", "research"} <= words(tool), tool

    stage = positional_help("validate", capsys)
    assert set(STAGES) <= words(stage), stage
    assert re.search(r"\bquestions?\b", stage) and re.search(r"\b(each|per) tool\b", stage), stage
    # What is said of a stage is the text from its first mention to the next stage's name.
    parts = re.split(rf"\b({'|'.join(STAGES)})\b", stage)
    said: dict[str, set[str]] = {}
    for name, text in zip(parts[1::2], parts[2::2], strict=True):
        said.setdefault(name, words(text))
    assert "2" in said["pilot"], stage
    assert "13" in said["half"], stage
    assert "all" in said["full"], stage
    assert said["replay"] & {"none", "no"} and "free" in said["replay"], stage


@pytest.mark.parametrize("stage", ["pilt", "Full", "replays"])
def test_an_unknown_stage_is_refused_in_one_line_naming_all_four(
    validating: ValidateApi,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
    stage: str,
) -> None:
    assert cli.run(["validate", stage, "--suite", "x"], root=ROOT) == 2
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1, lines
    assert lines[0].startswith("webench:")
    assert set(STAGES) <= words(lines[0]), lines
    assert validating.calls == []


def test_every_option_and_positional_of_every_command_has_a_help_text() -> None:
    models: dict[tuple[str, ...], type[BaseModel]] = {(): Webench, **dict(command_models(Webench))}
    helps = {
        (*path, name): (field.description or "").strip()
        for path, model in models.items()
        for name, field in model.model_fields.items()
        if (*path, (field.alias or name).replace("_", "-")) not in models
    }
    # The walk reached top-level, nested and twice-nested commands, positionals included.
    assert {
        ("run", "tool"),
        ("validate", "stage"),
        ("judge", "workers"),
        ("judge-check", "pairwise", "run"),
        ("costs", "reconcile", "run"),
        ("router", "build", "plan-tools", "datasets"),
    } <= helps.keys()

    # A help that only repeats the option's name tells a reader nothing.
    unexplained = [
        " ".join(path) for path, text in helps.items() if words(text.lower()) <= {path[-1], *path[-1].split("_")}
    ]
    assert unexplained == []

    for repeated in (("check", "run"), ("site", "export", "board")):
        assert "repeat" in helps[repeated].lower(), f"{' '.join(repeated)}: {helps[repeated]}"


@pytest.mark.usefixtures("wide")
def test_exactly_the_commands_that_take_a_spend_cap_say_they_spend_money(capsys: pytest.CaptureFixture[str]) -> None:
    models = dict(command_models(Webench))
    assert {path for path, model in models.items() if "max_usd" in model.model_fields} == SPENDING
    assert models.keys() >= SPENDING_GROUPS

    texts = {path: command_text(path, capsys) for path in models}
    says_so = {path for path, text in texts.items() if "spends money" in text.lower()}
    assert says_so == SPENDING | SPENDING_GROUPS

    rows = top_level_rows(capsys)
    assert rows.keys() == {path[0] for path in models}
    assert {name for name, text in rows.items() if "spends money" in text.lower()} == {
        "run",
        "judge",
        "judge-check",
        "validate",
        "agent",
        "release",
    }

    for text in (texts[("validate",)], rows["validate"]):
        assert re.search(r"\breplay\b[^.]*\bfree\b|\bfree\b[^.]*\breplay\b", text), text


@pytest.mark.parametrize(
    ("command", "option", "named"),
    [
        ("run", None, "webench judge --run"),
        ("run", "--vendor-configs", "vendor_configs.toml"),
        ("run", "--dry-run", "judging"),
        ("judge", None, "webench board"),
        ("agent", "--max-usd", "--harness"),
        ("agent", "--model", "harness_configs.toml"),
    ],
)
def test_help_names_what_a_reader_needs_before_running(
    capsys: pytest.CaptureFixture[str], wide: None, command: str, option: str | None, named: str
) -> None:
    if option:
        field = dict(command_models(Webench))[(command,)].model_fields[option.removeprefix("--").replace("-", "_")]
        text = field.description or ""
    else:
        text = command_text((command,), capsys)
    assert named in text
