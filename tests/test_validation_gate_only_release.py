"""A release file may hold ``[validation.gate]`` without ``[validation.max_usd]``: its thresholds are read, the cap
comes from ``--max-usd``, and with no cap at all validate refuses with SpendCapMissing before any paid call."""

from pathlib import Path

import pytest

from tests.judge_fakes import FakeJudge
from tests.test_validation_commands import request, runtime_of
from tests.test_validation_final_failures import FailsForGood
from tests.test_validation_release import gate_file, make_root, run, thresholds
from tests.validation_fakes import Workers
from webench.errors import SpendCapMissing, UnreadableRelease
from webench.release import read_validation_release
from webench.validation.commands import plan_validation, validate

TIGHT = "[validation.gate]\npilot_min_diff = 0.5\n"
LOOSE = "[validation.gate]\nmin_answered = 0.85\nmin_judged = 0.85\n"


def test_gate_only_release_file_gives_thresholds_with_max_usd_and_spend_cap_missing_without(tmp_path: Path) -> None:
    root = make_root(tmp_path / "repo")
    (root / "gate_only.toml").write_text("[validation.gate]\nmin_answered = 0.9\n")
    assert thresholds(read_validation_release(root / "gate_only.toml").gate) == (0.9, 0.95, 1.10, -0.05)
    (root / "tight.toml").write_text(TIGHT)
    assert thresholds(read_validation_release(root / "tight.toml").gate) == (0.95, 0.95, 1.10, 0.5)

    by_default = run(root, Workers())
    assert by_default.gate.passed and by_default.exit_code == 0

    flagged = request(root, release=Path("tight.toml"), max_usd=5.0)
    assert plan_validation(root, flagged, runtime_of()).max_usd == 5.0
    tightened = validate(root, flagged, {}, runtime_of(Workers()))
    assert not tightened.gate.passed and tightened.gate.failures and tightened.exit_code == 1
    assert gate_file(tightened)["passed"] is False

    repo_root = make_root(tmp_path / "repo_file")
    assert not run(repo_root, FailsForGood()).gate.passed
    (repo_root / "release.toml").write_text(LOOSE)
    assert plan_validation(repo_root, request(repo_root, max_usd=5.0), runtime_of()).max_usd == 5.0
    loosened = run(repo_root, FailsForGood(), max_usd=5.0)
    assert loosened.gate.passed and loosened.gate.failures == [] and loosened.exit_code == 0

    for capless_root, capless in ((root, request(root, release=Path("tight.toml"))), (repo_root, request(repo_root))):
        workers, judge = Workers(), FakeJudge()
        runs_before = sorted((capless_root / "runs").rglob("*")) if (capless_root / "runs").exists() else []
        with pytest.raises(SpendCapMissing) as refused:
            validate(capless_root, capless, {}, runtime_of(workers, judge))
        assert not isinstance(refused.value, UnreadableRelease)
        with pytest.raises(SpendCapMissing):
            plan_validation(capless_root, capless, runtime_of(workers, judge))
        assert workers.sessions == {} and judge.gathered == []
        runs_after = sorted((capless_root / "runs").rglob("*")) if (capless_root / "runs").exists() else []
        assert runs_after == runs_before
