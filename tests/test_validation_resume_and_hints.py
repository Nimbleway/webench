"""An ``--out`` folder an interrupted first run left resumes, a missing release file never says to pass the flag
given, and the dry run prints each gate threshold as the gate applies it."""

from pathlib import Path
from typing import Any

import pytest

from tests.test_cli import VALIDATE, ValidateApi, v3
from tests.test_validation_commands import request, runtime_of
from tests.test_validation_release import make_root
from tests.validation_fakes import Workers
from webench import api as real_api
from webench.cli import commands, env
from webench.errors import NotARunFolder, UnreadableRelease
from webench.release import read_check_release
from webench.validation.commands import validate
from webench.validation.thresholds import Thresholds


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def test_an_out_folder_left_with_only_prompts_by_an_interrupted_first_run_resumes(root: Path) -> None:
    out = root / "runs" / "release" / "r1" / "validation"
    (out / "locks").mkdir(parents=True)
    (out / "prompts.jsonl").write_text("")
    outcome = validate(root, request(root, out=out), {}, runtime_of(Workers()))
    assert outcome.run_dir == out and (out / "validation.json").is_file()


def test_an_out_folder_with_any_other_file_is_still_refused(root: Path) -> None:
    out = root / "runs" / "release" / "r1" / "validation"
    out.mkdir(parents=True)
    (out / "prompts.jsonl").write_text("")
    (out / "notes.txt").write_text("mine\n")
    with pytest.raises(NotARunFolder):
        validate(root, request(root, out=out), {}, runtime_of(Workers()))


def test_check_with_a_missing_release_file_does_not_say_to_pass_release(tmp_path: Path) -> None:
    with pytest.raises(UnreadableRelease) as refused:
        read_check_release(tmp_path / "missing.toml")
    assert "missing.toml" in str(refused.value) and "pass --release" not in str(refused.value)


class PlanWithThresholds(ValidateApi):
    def plan_validation(self, root: Path, req: Any) -> Any:
        plan = super().plan_validation(root, req)
        held = Thresholds(min_answered=0.955, min_judged=0.999)
        return real_api.ValidatePlan.model_validate({**plan.model_dump(), "thresholds": held})


def test_dry_run_prints_thresholds_as_the_gate_applies_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(commands, "real_api", PlanWithThresholds())
    monkeypatch.setattr(env, "run_env", lambda root: {})
    assert v3(*VALIDATE, "--dry-run") == 0
    printed = capsys.readouterr().out
    assert "95.5%" in printed and "99.9%" in printed
