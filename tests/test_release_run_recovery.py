"""What ``webench release run`` does with a finished run's damaged files, a judge that faults, inputs or libraries that
change under it, and what it checks before paying."""

from collections.abc import Callable
from dataclasses import replace
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from typing import Any

import pytest

from tests import test_validation_release
from tests.judge_fakes import FakeJudge
from tests.method_table_fakes import SEARCH, board_file, metric
from tests.release_run_fakes import (
    NEXT_DAY,
    PAIRS,
    Outside,
    ServedBaseline,
    attempt,
    golden_baseline,
    make_root,
    snapshot,
    stop_at_the_cap,
    written,
)
from tests.release_run_targets_fakes import RESULTS, FullBaseline, StoredOutside, boards_of, make_full_root, planned
from tests.storage_fakes import MemoryStore
from tests.test_release_run_cli import SECRET, ReleaseApi, release_run
from tests.test_release_run_upload import BUILT, RECORDS, assert_finished_upload
from tests.test_validation_commands import SETTINGS, request, runtime_of
from tests.validation_fakes import FakeWorker, Workers
from webench.agent.loop import Call
from webench.agent.wire import AnswerLine
from webench.errors import ReleaseInputsChanged, ScorerNotConfigured, TrainExtraMissing, WebenchError
from webench.validation.candidate_build import Baseline
from webench.validation.commands import validate

run_or_plan = pytest.mark.parametrize("act", [attempt, planned], ids=["run", "plan"])


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return make_root(tmp_path)


class FaultsAtFirst(FakeJudge):
    """A FakeJudge whose first ``faults`` judgements fail, each with its own error."""

    def __init__(self, faults: int) -> None:
        super().__init__()
        self.faults = faults

    def score(self, item: Any, evidence: Any) -> Any:
        if len(self.scored) < self.faults:
            self.scored.append(item.answer)
            raise RuntimeError(f"judge fault {len(self.scored)}")
        return super().score(item, evidence)


class ServedByExa(FakeWorker):
    """A FakeWorker each of whose answers made one web call, which exa served."""

    async def receive(self) -> Any:
        line = await super().receive()
        call = Call("q", method="search", served_by="search:exa", fee_usd=0.0)
        return replace(line, calls=[call]) if isinstance(line, AnswerLine) else line


class ExaWorkers(Workers):
    async def __call__(self, config: Any) -> FakeWorker:
        self.sessions[config.name] = ServedByExa(**self.how)
        return self.sessions[config.name]


class RaisesABudget(ServedBaseline):
    """A ServedBaseline whose fetch, which comes after the agent settings are checked, raises a model's budget there."""

    def __init__(self, settings: Path) -> None:
        super().__init__()
        self.settings = settings

    def fetch(self, version: str, cache: Path) -> Baseline:
        self.settings.write_text(SETTINGS.replace("budget_usd = 0.36", "budget_usd = 0.40"))
        return super().fetch(version, cache)


class RewritesABoard(FullBaseline):
    """A FullBaseline whose fetch, which comes after the boards are checked, rewrites ``board``."""

    def __init__(self, board: Path) -> None:
        super().__init__()
        self.board = board

    def fetch(self, version: str, cache: Path) -> Baseline:
        board_file(self.board, "search", [metric(SEARCH, n_vendor_error=1, n_answered=8)])
        return super().fetch(version, cache)


@pytest.mark.parametrize("damaged", [b'{"schema_version": 2, "arti', b"\xff\xfe{}"], ids=["broken-json", "not-utf-8"])
@pytest.mark.parametrize(("first_cap", "first_verdict"), [(None, "passed"), (0.10, "incomplete")])
def test_an_unreadable_candidate_json_is_made_again_without_asking_an_answered_question(
    root: Path, first_cap: float | None, first_verdict: str, damaged: bytes
) -> None:
    store = MemoryStore()
    first = StoredOutside(store=store)
    stopped = attempt(root, first, results=RESULTS, max_usd=first_cap)
    assert stopped.result.result == first_verdict
    (root / "out" / "candidate" / "candidate.json").write_bytes(damaged)

    second = StoredOutside(store=store, day=NEXT_DAY)
    outcome = attempt(root, second, results=RESULTS)

    assert outcome.result.result == "passed"
    assert outcome.result.candidate_release == stopped.result.candidate_release
    assert len(first.asked()) + len(second.asked()) == PAIRS
    assert_finished_upload(root, second.uploaded(), RECORDS | BUILT)


def test_agent_settings_edited_after_they_were_checked_dont_reach_the_pilot(root: Path) -> None:
    settings = root / "agent_configs.toml"
    first = Outside(baseline=RaisesABudget(settings))
    assert attempt(root, first, max_usd=0.10).result.result == "incomplete"
    assert settings.read_text() != SETTINGS

    settings.write_text(SETTINGS)
    second = Outside()
    assert attempt(root, second).result.result == "passed"
    assert len(first.asked()) + len(second.asked()) == PAIRS


@pytest.mark.parametrize("damage", ["changed", "deleted"])
@pytest.mark.parametrize("name", ["tool_table.json", "router_eval.json"])
@pytest.mark.parametrize("verdict", ["passed", "unchanged"])
def test_a_finished_run_whose_built_file_was_damaged_makes_it_again_before_uploading(
    root: Path, verdict: str, name: str, damage: str
) -> None:
    store = MemoryStore()

    def outside(**over: Any) -> StoredOutside:
        baseline = golden_baseline() if verdict == "unchanged" else ServedBaseline()
        return StoredOutside(store=store, baseline=baseline, **over)

    assert attempt(root, outside(), results=RESULTS).result.result == verdict
    path = root / "out" / "candidate" / name
    made = path.read_bytes()
    if damage == "deleted":
        path.unlink()
    else:
        path.write_bytes(made + b"\n")

    second = outside(day=NEXT_DAY)
    assert attempt(root, second, results=RESULTS).result.result == verdict

    assert path.read_bytes() == made and second.asked() == []
    assert_finished_upload(root, second.uploaded(), RECORDS | BUILT)


def test_an_answer_whose_judging_failed_makes_the_run_incomplete_and_the_next_attempt_judges_it(root: Path) -> None:
    first = attempt(root, Outside(judge=FaultsAtFirst(1)))
    assert (first.exit_code, first.result.result) == (1, "incomplete")
    assert (first.result.lost, first.result.not_asked, first.result.stopped) == (0, 0, None)
    assert any("judged" in failure for failure in first.result.failures)

    second = Outside()
    assert attempt(root, second).result.result == "passed"
    assert second.asked() == [] and len(second.judge.scored) == 1


def test_a_gate_that_passes_without_the_answer_whose_judging_failed_is_a_pass(root: Path) -> None:
    with (root / "release.toml").open("a") as release:
        release.write("\n[validation.gate]\nmin_judged = 0.85\n")
    assert attempt(root, Outside(judge=FaultsAtFirst(1))).result.result == "passed"


def test_answers_no_vendor_can_neutrally_check_fail_the_gate_since_running_again_changes_nothing(root: Path) -> None:
    judge = FakeJudge()
    judge.providers = ["exa"]
    result = attempt(root, Outside(judge=judge, workers=ExaWorkers())).result
    assert result.result == "gate_failed" and any("judged" in failure for failure in result.failures)


@pytest.mark.parametrize("error", [WebenchError, RuntimeError])
def test_the_cli_prints_an_errors_notes_with_a_key_in_them_redacted(
    root: Path, capsys: pytest.CaptureFixture[str], error: type[Exception]
) -> None:
    fake = ReleaseApi()
    fake.error = error("the pilot crashed")
    fake.error.add_note(f"uploading out to {RESULTS} also failed: key {SECRET}")
    assert release_run(fake, root) == 2
    printed = capsys.readouterr()
    assert "the pilot crashed" in printed.err and f"uploading out to {RESULTS} also failed" in printed.err
    assert SECRET not in printed.out + printed.err


def test_the_cli_says_where_an_unexpected_error_was_raised(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake = ReleaseApi()
    fake.error = RuntimeError("worker pool fell over")
    assert release_run(fake, root) == 2
    assert Path(__file__).with_name("test_release_run_cli.py").name in capsys.readouterr().err


def unconfigured() -> FakeJudge:
    judge = FakeJudge()
    judge.not_configured = "VALAR_API_KEY is not set"
    return judge


def test_a_judge_that_isnt_configured_stops_the_run_before_anything_is_asked(root: Path) -> None:
    outside = Outside(judge=unconfigured())
    with pytest.raises(ScorerNotConfigured, match="VALAR_API_KEY"):
        attempt(root, outside)
    assert outside.started == 0 and not (root / "out" / "release_result.json").exists()


def test_validate_refuses_a_judge_that_isnt_configured_before_anything_is_asked(tmp_path: Path) -> None:
    root = test_validation_release.make_root(tmp_path)
    workers, out = Workers(), root / "mine"
    with pytest.raises(ScorerNotConfigured, match="VALAR_API_KEY"):
        validate(root, request(root, out=out), {}, runtime_of(workers, unconfigured()))
    assert workers.sessions == {} and not out.exists()


def test_a_board_that_changes_after_it_was_checked_stops_the_run_before_the_pilot(tmp_path: Path) -> None:
    root = make_full_root(tmp_path)
    board = root / "boards" / "search.json"
    checked = board.read_bytes()
    outside = StoredOutside(baseline=RewritesABoard(board))
    with pytest.raises(ReleaseInputsChanged, match="boards"):
        attempt(root, outside, boards=boards_of(root))
    assert outside.started == 0

    board.write_bytes(checked)
    assert attempt(root, StoredOutside(baseline=FullBaseline()), boards=boards_of(root)).result.result == "passed"
    clean = make_full_root(tmp_path / "clean")
    attempt(clean, StoredOutside(baseline=FullBaseline()), boards=boards_of(clean))
    built = Path("out") / "candidate" / "method_table.json"
    assert (root / built).read_bytes() == (clean / built).read_bytes()


@run_or_plan
def test_another_webrouter_version_than_the_folder_was_started_with_is_refused_by_name(
    root: Path, monkeypatch: pytest.MonkeyPatch, act: Callable[..., Any]
) -> None:
    stop_at_the_cap(root)
    before, outside = snapshot(root / "out"), StoredOutside()
    monkeypatch.setattr("webench.api.router_build.version", lambda name: "9.9.9")
    with pytest.raises(ReleaseInputsChanged, match="libraries"):
        act(root, outside)
    assert snapshot(root / "out") == before and outside.started == 0


@run_or_plan
def test_depth_without_the_training_packages_is_refused_before_the_folder_is_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, act: Callable[..., Any]
) -> None:
    root = make_full_root(tmp_path)

    def missing(name: str) -> str:
        raise PackageNotFoundError(name)

    monkeypatch.setattr("webench.router.stage2.version", missing)
    with pytest.raises(TrainExtraMissing):
        act(root, StoredOutside(baseline=FullBaseline()), depth=True)
    assert not (root / "out").exists()


def test_the_record_names_the_training_libraries_only_when_the_depth_model_is_built(tmp_path: Path) -> None:
    root = make_full_root(tmp_path)
    planned(root, StoredOutside(baseline=FullBaseline()))
    assert set(written(root, "release_run.json")["inputs"]["libraries"]) == {"webrouter"}
    planned(root, StoredOutside(baseline=FullBaseline()), depth=True, out=root / "deep")
    deep = (root / "deep" / "release_run.json").read_text()
    assert all(f'"{library}"' in deep for library in ("webrouter", "scikit-learn", "numpy", "scipy"))
