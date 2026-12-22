"""An ``--out`` folder holding only hidden files (``.DS_Store``, an interrupted write's temp file) counts as empty,
``--release`` naming a folder says so, and the dry run states the pilot threshold in points, as the gate does."""

from pathlib import Path
from typing import Any

import pytest

from tests.test_cli import VALIDATE, ValidateApi, v3
from tests.test_validation_commands import plan_of, request, runtime_of
from tests.test_validation_release import make_root
from tests.validation_fakes import Workers
from webench import api as real_api
from webench.cli import commands, env
from webench.errors import UnreadableRelease
from webench.validation.commands import validate
from webench.validation.thresholds import Thresholds


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def test_an_out_folder_holding_only_hidden_files_is_used(root: Path) -> None:
    out = root / "runs" / "release" / "r1" / "validation"
    out.mkdir(parents=True)
    (out / ".DS_Store").write_bytes(b"\0")
    (out / ".prompts.jsonl.ab12.tmp").write_text("")
    outcome = validate(root, request(root, out=out), {}, runtime_of(Workers()))
    assert outcome.run_dir == out and (out / "validation.json").is_file()


def test_release_naming_a_folder_says_it_is_a_folder(root: Path) -> None:
    (root / "a-folder").mkdir()
    with pytest.raises(UnreadableRelease, match="a directory"):
        plan_of(root, request(root, release=Path("a-folder"), max_usd=5.0))


class PlanWithPilotDiff(ValidateApi):
    def plan_validation(self, root: Path, req: Any) -> Any:
        plan = super().plan_validation(root, req)
        held = Thresholds(pilot_min_diff=-0.03)
        return real_api.ValidatePlan.model_validate({**plan.model_dump(), "thresholds": held})


def test_dry_run_states_the_pilot_threshold_in_points(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(commands, "real_api", PlanWithPilotDiff())
    monkeypatch.setattr(env, "run_env", lambda root: {})
    assert v3(*VALIDATE, "--dry-run") == 0
    assert "-3.0 points" in capsys.readouterr().out
