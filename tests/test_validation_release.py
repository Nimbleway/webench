"""``validate`` reads its spend cap and gate thresholds from a release file: ``--release`` or the repo's release.toml,
against fake workers and a fake judge."""

import json
from pathlib import Path
from typing import Any

import pytest

from tests.judge_fakes import FakeJudge
from tests.test_validation_commands import CAPS, FOUR_PER_TOOL, PICKS, SETTINGS, request, runtime_of
from tests.validation_fakes import FakeWorker, Workers, built_from_nothing, checkout, data_sets
from webench.api import validation as validation_api
from webench.cli.__main__ import run as run_cli
from webench.errors import SpendCapMissing, UnreadableRelease, WebenchError
from webench.release import read_validation_release
from webench.validation.commands import ValidateOutcome, plan_validation, validate
from webench.validation.thresholds import Thresholds

DEFAULTS = (0.95, 0.95, 1.10, -0.05)


def make_root(path: Path) -> Path:
    """A repo root with the agent settings, four pick questions then four test questions per tool, release.toml's
    spend caps and no gate table, and a WebRouter checkout for the candidate."""
    path.mkdir(parents=True, exist_ok=True)
    data_sets(path, [*PICKS, *FOUR_PER_TOOL])
    (path / "agent_configs.toml").write_text(SETTINGS)
    (path / "release.toml").write_text(CAPS)
    checkout(path / "webrouter")
    built_from_nothing(path)
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


class FailsOn(FakeWorker):
    """A worker that answers every job but those in ``failing``, which it reports as failed."""

    def __init__(self, failing: set[str], **how: Any) -> None:
        super().__init__(**how)
        self.failing = failing

    def _answer(self, job: Any) -> None:
        self.ok = job.prompt_id not in self.failing
        super()._answer(job)


class OneQuestionFails(Workers):
    """Every agent config fails question s1 and answers the other seven of the pilot: 87.5% answered on both
    sides, so candidate and base stay level."""

    async def __call__(self, config: Any) -> FakeWorker:
        self.sessions[config.name] = FailsOn({"s1"}, **self.how)
        return self.sessions[config.name]


def gate_file(outcome: ValidateOutcome) -> dict[str, Any]:
    return json.loads((outcome.run_dir / "stages" / outcome.gate.stage / "gate.json").read_text())  # type: ignore[no-any-return]


def with_gate(table: str) -> str:
    return CAPS + "\n[validation.gate]\n" + table


def thresholds(found: Thresholds) -> tuple[float, float, float, float]:
    return (found.min_answered, found.min_judged, found.max_web_spend_of_budget, found.pilot_min_diff)


def run(root: Path, workers: Workers, judge: FakeJudge | None = None, **over: Any) -> ValidateOutcome:
    return validate(root, request(root, **over), {}, runtime_of(workers, judge))


def test_gate_table_loosens_and_tightens_the_pilot_verdict(root: Path) -> None:
    by_default = run(root, OneQuestionFails())
    assert not by_default.gate.passed and by_default.exit_code == 1
    assert any("answered" in failure for failure in by_default.gate.failures)

    (root / "release.toml").write_text(with_gate("min_answered = 0.85\nmin_judged = 0.85\n"))
    loosened = run(root, OneQuestionFails())
    assert loosened.gate.passed and loosened.gate.failures == []
    assert gate_file(loosened)["passed"] is True and gate_file(loosened)["stage"] == "pilot"

    (root / "release.toml").write_text(with_gate("min_answered = 0.85\n"))
    judged_still_default = run(root, OneQuestionFails())
    assert not judged_still_default.gate.passed

    healthy_root = make_root(root / "healthy")
    healthy = run(healthy_root, Workers())
    assert healthy.gate.passed and healthy.exit_code == 0
    (healthy_root / "release.toml").write_text(with_gate("pilot_min_diff = 0.5\n"))
    tightened = run(healthy_root, Workers())
    assert not tightened.gate.passed and tightened.gate.failures and tightened.exit_code == 1
    assert gate_file(tightened)["passed"] is False and gate_file(tightened)["failures"]


def test_absent_table_file_or_key_gives_defaults_and_todays_verdict(root: Path) -> None:
    no_table = root / "no_table.toml"
    no_table.write_text(CAPS)
    empty_table = root / "empty_table.toml"
    empty_table.write_text(with_gate(""))
    partial = root / "partial.toml"
    partial.write_text(with_gate("min_judged = 0.5\n"))
    assert thresholds(read_validation_release(no_table).gate) == DEFAULTS
    assert thresholds(read_validation_release(empty_table).gate) == DEFAULTS
    assert thresholds(read_validation_release(root / "nowhere.toml").gate) == DEFAULTS
    assert thresholds(read_validation_release(partial).gate) == (0.95, 0.5, 1.10, -0.05)

    with_file = run(root, OneQuestionFails())
    assert not with_file.gate.passed and with_file.exit_code == 1
    assert any("answered" in failure for failure in with_file.gate.failures)
    assert set(gate_file(with_file)) >= {"stage", "passed", "failures"}

    (root / "release.toml").unlink()
    without_file = run(root, OneQuestionFails(), max_usd=5.0)
    assert not without_file.gate.passed and without_file.exit_code == 1
    assert any("answered" in failure for failure in without_file.gate.failures)


REFUSED = [
    ("min_answerd = 0.9", "min_answerd"),
    ("min_answered = 1.0001", "min_answered"),
    ("min_answered = -0.0001", "min_answered"),
    ("min_judged = 1.0001", "min_judged"),
    ("min_judged = -0.0001", "min_judged"),
    ("max_web_spend_of_budget = 0", "max_web_spend_of_budget"),
    ("max_web_spend_of_budget = -1.0", "max_web_spend_of_budget"),
    ("pilot_min_diff = -1.01", "pilot_min_diff"),
    ("pilot_min_diff = 1.01", "pilot_min_diff"),
]
ACCEPTED = [
    ("min_judged = 0", (0.95, 0.0, 1.10, -0.05)),
    ("min_judged = 1", (0.95, 1.0, 1.10, -0.05)),
    ("min_answered = 0.0", (0.0, 0.95, 1.10, -0.05)),
    ("min_answered = 1", (1.0, 0.95, 1.10, -0.05)),
    ("max_web_spend_of_budget = 0.0001", (0.95, 0.95, 0.0001, -0.05)),
    ("pilot_min_diff = -1", (0.95, 0.95, 1.10, -1.0)),
    ("pilot_min_diff = 1", (0.95, 0.95, 1.10, 1.0)),
]


@pytest.mark.parametrize(
    ("line", "refused_key", "accepted"),
    [(line, key, None) for line, key in REFUSED] + [(line, None, values) for line, values in ACCEPTED],
)
def test_unknown_gate_key_or_out_of_range_value_is_refused_before_any_paid_call(
    root: Path, line: str, refused_key: str | None, accepted: tuple[float, float, float, float] | None
) -> None:
    (root / "release.toml").write_text(with_gate(line + "\n"))
    if accepted is not None:
        assert thresholds(read_validation_release(root / "release.toml").gate) == accepted
        return
    assert refused_key is not None
    with pytest.raises(UnreadableRelease) as read_error:
        read_validation_release(root / "release.toml")
    assert refused_key in str(read_error.value) and "release.toml" in str(read_error.value)
    assert isinstance(read_error.value, WebenchError)

    workers, judge = Workers(), FakeJudge()
    with pytest.raises(UnreadableRelease, match=refused_key):
        run(root, workers, judge)
    assert workers.sessions == {} and judge.gathered == [] and not (root / "runs").exists()


def test_release_flag_feeds_the_spend_cap_and_thresholds_from_a_root_relative_path(root: Path) -> None:
    other = "[validation.max_usd]\npilot = 3.0\nhalf = 80.0\nfull = 260.0\n\n[validation.gate]\npilot_min_diff = 0.5\n"
    (root / "other.toml").write_text(other)
    assert not (Path.cwd() / "other.toml").exists()
    assert plan_validation(root, request(root), runtime_of()).max_usd == 15.0
    assert plan_validation(root, request(root, release=Path("other.toml")), runtime_of()).max_usd == 3.0

    assert run(root, Workers()).gate.passed
    from_other = run(root, Workers(), release=Path("other.toml"))
    assert not from_other.gate.passed and from_other.gate.failures and from_other.exit_code == 1


@pytest.mark.parametrize(("max_usd", "cap"), [(2.0, 2.0), (7.0, 3.0)])
def test_max_usd_lowers_the_release_files_cap_and_never_raises_it(root: Path, max_usd: float, cap: float) -> None:
    (root / "other.toml").write_text("[validation.max_usd]\npilot = 3.0\nhalf = 80.0\nfull = 260.0\n")
    planned = plan_validation(root, request(root, release=Path("other.toml"), max_usd=max_usd), runtime_of())
    assert planned.max_usd == cap


def test_without_release_flag_the_repo_release_toml_is_read_and_may_be_absent_with_max_usd(root: Path) -> None:
    (root / "release.toml").write_text(with_gate("pilot_min_diff = 0.5\n"))
    from_repo = run(root, Workers())
    assert not from_repo.gate.passed and from_repo.exit_code == 1

    (root / "release.toml").unlink()
    with_cap = run(root, Workers(), max_usd=5.0)
    assert with_cap.gate.passed and with_cap.exit_code == 0 and with_cap.gate.failures == []

    workers = Workers()
    with pytest.raises(SpendCapMissing):
        run(root, workers)
    with pytest.raises(SpendCapMissing):
        plan_validation(root, request(root), runtime_of(workers))
    assert workers.sessions == {}


@pytest.mark.parametrize("cap", [None, 5.0])
def test_a_missing_explicit_release_file_is_refused_before_any_paid_call(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], cap: float | None
) -> None:
    workers, judge = Workers(), FakeJudge()
    for missing in (Path("missing.toml"), root / "elsewhere" / "missing.toml"):
        with pytest.raises(UnreadableRelease, match="missing.toml"):
            validate(root, request(root, release=missing, max_usd=cap), {}, runtime_of(workers, judge))
        with pytest.raises(UnreadableRelease, match="missing.toml"):
            plan_validation(root, request(root, release=missing, max_usd=cap), runtime_of(workers, judge))
    assert workers.sessions == {} and judge.gathered == [] and not (root / "runs").exists()

    monkeypatch.setattr(validation_api, "validation_runtime", lambda *_, **__: runtime_of(workers, judge))
    args = ["validate", "pilot", "--suite", "fresh", "--candidate-checkout", "webrouter"]
    args += ["--candidate-release", "0.2.0", "--baseline", "0.18.0", "--release", "missing.toml"]
    args += [] if cap is None else ["--max-usd", str(cap)]
    assert run_cli(args, root) == 2
    assert "missing.toml" in capsys.readouterr().err
    assert workers.sessions == {} and judge.gathered == [] and not (root / "runs").exists()
