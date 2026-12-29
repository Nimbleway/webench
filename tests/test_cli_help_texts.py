"""What `webench --help` tells a reader: every value, option and positional is explained. No network, no keys."""

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic import BaseModel

from webench import api as real_api
from webench.cli import __main__ as cli
from webench.cli import commands, env
from webench.cli.settings import Webench

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("pilot", "half", "full", "replay")


class FakeApi:
    """Records any stage the CLI starts; models and errors are the real api's."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(real_api, name)

    def validate(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append("validate")
        raise real_api.WebenchError("a refused command must not start a stage")


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    api = FakeApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: {})  # never the developer's own key files
    return api


def positional_help(command: str, capsys: pytest.CaptureFixture[str]) -> str:
    """The "positional arguments" section of the command's --help, on one line."""
    with pytest.raises(SystemExit) as exited:
        cli.run([command, "--help"], root=ROOT)
    assert exited.value.code == 0
    out = capsys.readouterr().out
    section = re.search(r"^positional arguments:\n(.*?)^options:", out, flags=re.MULTILINE | re.DOTALL)
    assert section, out
    return " ".join(section.group(1).split())


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text))


def options(model: type[BaseModel], path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], str]]:
    """Each option and positional below ``model``, as (command path and field name, help text)."""
    for name, field in model.model_fields.items():
        subcommands = [
            arg for arg in get_args(field.annotation) if isinstance(arg, type) and issubclass(arg, BaseModel)
        ]
        for subcommand in subcommands:
            yield from options(subcommand, (*path, field.alias or name))
        if not subcommands:
            yield (*path, name), (field.description or "").strip()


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
    fake: FakeApi, capsys: pytest.CaptureFixture[str], stage: str
) -> None:
    assert cli.run(["validate", stage, "--suite", "x"], root=ROOT) == 2
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1, lines
    assert lines[0].startswith("webench:")
    assert set(STAGES) <= words(lines[0]), lines
    assert fake.calls == []


def test_every_option_and_positional_of_every_command_has_a_help_text() -> None:
    helps = dict(options(Webench))
    # The walk reached top-level, nested and twice-nested commands, positionals included.
    assert {
        ("run", "tool"),
        ("validate", "stage"),
        ("judge", "workers"),
        ("judge_check", "pairwise", "run"),
        ("costs", "reconcile", "run"),
        ("router", "build", "plan_tools", "datasets"),
    } <= helps.keys()

    # A help that only repeats the option's name tells a reader nothing.
    unexplained = [
        " ".join(path) for path, text in helps.items() if words(text.lower()) <= {path[-1], *path[-1].split("_")}
    ]
    assert unexplained == []

    for repeated in (("check", "run"), ("site", "export", "board")):
        assert "repeat" in helps[repeated].lower(), f"{' '.join(repeated)}: {helps[repeated]}"
