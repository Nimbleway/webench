"""``webench validate`` prints what the gate noted, whatever its verdict: gate.json's notes and nothing else."""

import json
from pathlib import Path
from typing import Any

import pytest

from tests.test_validation_commands import runtime_of
from tests.test_validation_fixed_thresholds import make_repo, set_gate
from tests.test_validation_time_limit import SlowerOnOneQuestion
from tests.validation_fakes import FakeWorker, Workers
from webench.api import validation as validation_api
from webench.cli import env
from webench.cli.__main__ import run as run_cli
from webench.models import AgentConfig


class DearerAndSlowerOnOneQuestion(SlowerOnOneQuestion):
    """``SlowerOnOneQuestion`` whose candidate also costs twice the base on every question."""

    async def __call__(self, config: AgentConfig) -> FakeWorker:
        worker = await super().__call__(config)
        worker.cost = 0.02 if config.side == "candidate" else 0.01
        return worker


def validated(root: Path, monkeypatch: pytest.MonkeyPatch, stage: str, workers: Workers) -> tuple[int, dict[str, Any]]:
    """The exit code of ``webench validate <stage>`` and the gate.json it wrote."""
    monkeypatch.setattr(env, "run_env", lambda root: {})
    monkeypatch.setattr(validation_api, "validation_runtime", lambda *_, **__: runtime_of(workers))
    args = ["validate", stage, "--suite", "fresh", "--baseline", "0.18.0", "--models", "gpt-6.1-sol", "--out", "mine"]
    code = run_cli([*args, "--candidate-checkout", "webrouter", "--candidate-release", "0.2.0"], root)
    gate: dict[str, Any] = json.loads((root / "mine" / "stages" / stage / "gate.json").read_bytes())
    return code, gate


def printed_notes(printed: str) -> list[str]:
    return [line.split("note: ", 1)[1] for line in printed.splitlines() if "note: " in line]


@pytest.mark.parametrize(
    ("stage", "min_group_questions", "verdict", "at_least"),
    [("half", 20, "passed", 3), ("half", 2, "failed", 1), ("full", 21, "not_shown", 3)],
    ids=["half passes", "half fails", "full not shown"],
)
def test_validate_prints_each_note_of_the_gate_file_on_a_line_of_its_own_whatever_the_verdict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stage: str,
    min_group_questions: int,
    verdict: str,
    at_least: int,
) -> None:
    """Every answer costs the candidate twice as much, which only enough questions let fail, and one slow answer puts
    its summed time past the limit without showing it."""
    root = make_repo(tmp_path, 20)
    set_gate(root, f"max_cost_rise = 0.1\nmax_time_rise = 0.2\nmin_group_questions = {min_group_questions}\n")
    code, gate = validated(root, monkeypatch, stage, DearerAndSlowerOnOneQuestion())
    assert (gate["verdict"], code) == (verdict, 0 if verdict == "passed" else 1)
    assert len(gate["notes"]) >= at_least
    assert printed_notes(capsys.readouterr().out) == gate["notes"]


def test_validate_prints_no_note_line_when_the_gate_noted_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_repo(tmp_path, 20)
    set_gate(root, "max_cost_rise = 0.1\nmax_time_rise = 0.2\n")
    code, gate = validated(root, monkeypatch, "pilot", DearerAndSlowerOnOneQuestion())
    assert (code, gate["passed"], gate["notes"]) == (0, True, [])
    printed = capsys.readouterr().out
    assert "gate (pilot): passed" in printed and "note:" not in printed.lower()
