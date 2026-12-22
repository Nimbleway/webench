"""The gate's failure lines state a fractional threshold as the dry run does, and the dry run names the pilot
threshold only for the pilot, the one stage the gate applies it to."""

from pathlib import Path
from typing import Any

import pytest

from tests.test_cli import VALIDATE, ValidateApi, v3
from tests.test_validation_commands import request, runtime_of
from tests.test_validation_release import OneQuestionFails, gate_file, make_root, with_gate
from webench.cli import commands, env
from webench.validation.commands import validate


def test_a_gate_failure_states_a_fractional_threshold_unrounded(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    (root / "release.toml").write_text(with_gate("min_answered = 0.955\nmin_judged = 0.5\n"))
    outcome = validate(root, request(root), {}, runtime_of(OneQuestionFails()))
    failures = gate_file(outcome)["failures"]
    assert failures and all("under 95.5%" in line for line in failures if "answered" in line)
    assert any("87.5% answered" in line for line in failures)


@pytest.fixture
def cli_api(monkeypatch: pytest.MonkeyPatch) -> ValidateApi:
    api = ValidateApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: {})
    return api


@pytest.mark.parametrize(("stage", "named"), [("pilot", True), ("half", False), ("full", False)])
def test_dry_run_names_the_pilot_threshold_only_for_the_pilot(
    cli_api: Any, capsys: pytest.CaptureFixture[str], stage: str, named: bool
) -> None:
    argv = [stage if word == "pilot" else word for word in VALIDATE]
    assert v3(*argv, "--dry-run") == 0
    assert ("pilot difference" in capsys.readouterr().out) is named
