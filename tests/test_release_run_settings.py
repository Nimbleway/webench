"""What ``webench release run`` settles before it pays: the judge's keys and the settings it read; and what a refused,
failed or crashed attempt leaves of the one before it."""

from pathlib import Path
from typing import Any

import pytest

from tests import test_validation_release
from tests.judge_fakes import FakeJudge, FakeJudgeNotConfigured, scorer
from tests.release_run_fakes import NEXT_DAY, PAIRS, attempt, make_root, snapshot
from tests.release_run_targets_fakes import BUCKET, RESULTS, StoredOutside
from tests.storage_fakes import MemoryStore
from tests.test_release_run_cli import ReleaseApi, release_run
from tests.test_validation_commands import SETTINGS, request, runtime_of
from tests.test_validation_final_failures import FailsForGood, says_to_run_again
from tests.test_validation_release import OneQuestionFails
from tests.validation_fakes import Workers
from webench.api import ReleaseResult
from webench.errors import CorruptRecord, ScorerNotConfigured
from webench.scoring.policy import DEFAULT_POLICY, EvidencePolicy
from webench.scoring.web_evals import WebEvalsScorer
from webench.validation.commands import validate


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return make_root(tmp_path)


def without_exas_key(judge: FakeJudge, policy: EvidencePolicy = DEFAULT_POLICY) -> WebEvalsScorer:
    """A scorer whose judge is ready, but whose tools for exa can't be made."""

    def tools_for(vendor: str) -> str:
        if vendor == "exa":
            raise FakeJudgeNotConfigured("exa API key missing: set EXA_API_KEY")
        return vendor

    made = scorer(judge, policy=policy)
    made.tools_for = tools_for
    return made


class NoExaKey(StoredOutside):
    def scorer(self, env: Any, policy: Any) -> WebEvalsScorer:
        return without_exas_key(self.judge, policy)


class EditsSettings(MemoryStore):
    """An object store that rewrites ``settings`` with a raised budget when its first object is read."""

    def __init__(self, settings: Path) -> None:
        super().__init__()
        self.settings = settings
        self.edited = False

    def get(self, bucket: str, key: str) -> bytes:
        if not self.edited:
            self.settings.write_text(SETTINGS.replace("budget_usd = 0.36", "budget_usd = 0.40"))
            self.edited = True
        return super().get(bucket, key)


def test_a_missing_evidence_key_stops_a_release_run_before_anything_is_asked(root: Path) -> None:
    outside = NoExaKey()
    with pytest.raises(ScorerNotConfigured, match="EXA_API_KEY"):
        attempt(root, outside)
    assert outside.started == 0


def test_validate_refuses_a_missing_evidence_key_before_anything_is_asked(tmp_path: Path) -> None:
    root = test_validation_release.make_root(tmp_path)
    workers, out = Workers(), root / "mine"
    runtime = runtime_of(workers, scorer=lambda env, policy: without_exas_key(FakeJudge(), policy))
    with pytest.raises(ScorerNotConfigured, match="EXA_API_KEY"):
        validate(root, request(root, out=out), {}, runtime)
    assert workers.sessions == {} and not out.exists()


def test_an_excluded_evidence_vendor_needs_no_key() -> None:
    judge = FakeJudge()
    judge.providers = ["nimble", "parallel"]
    without_exas_key(judge).check_evidence()


@pytest.mark.parametrize(
    ("workers", "cap", "verdict"), [(OneQuestionFails, None, "incomplete"), (Workers, 0.10, "incomplete")]
)
def test_a_judge_refusal_leaves_the_last_result_and_its_upload(
    root: Path, workers: type[Workers], cap: float | None, verdict: str
) -> None:
    store = MemoryStore()
    first = attempt(root, StoredOutside(store=store, workers=workers()), results=RESULTS, max_usd=cap)
    assert first.result.result == verdict
    folder, uploaded = snapshot(root / "out"), dict(store.objects)

    with pytest.raises(ScorerNotConfigured):
        attempt(root, NoExaKey(store=store, day=NEXT_DAY), results=RESULTS)

    assert snapshot(root / "out") == folder
    assert store.objects == uploaded


def test_settings_edited_while_the_dataset_is_fetched_dont_reach_the_run_or_its_record(root: Path) -> None:
    settings = root / "agent_configs.toml"
    store = EditsSettings(settings)
    for path in (root / "data").rglob("*"):
        if path.is_file():
            store.put(BUCKET, f"data/{path.relative_to(root / 'data').as_posix()}", path.read_bytes())
    datasets = f"s3://{BUCKET}/data"
    first = StoredOutside(store=store)
    assert attempt(root, first, datasets=datasets, max_usd=0.10).result.result == "incomplete"
    assert settings.read_text() != SETTINGS

    settings.write_text(SETTINGS)
    second = StoredOutside(store=store)
    assert attempt(root, second, datasets=datasets).result.result == "passed"
    assert len(first.asked()) + len(second.asked()) == PAIRS


def test_an_attempt_that_crashes_takes_away_the_last_uploaded_result(root: Path) -> None:
    store = MemoryStore()
    first = StoredOutside(store=store, workers=OneQuestionFails())
    assert attempt(root, first, results=RESULTS).result.result == "incomplete"

    def crash() -> None:
        raise RuntimeError("no worker")

    second = StoredOutside(store=store, on_start=crash)
    with pytest.raises(RuntimeError, match="no worker"):
        attempt(root, second, results=RESULTS)
    uploaded = second.uploaded()
    assert "release_run.json" in uploaded and not {"index.json", "release_result.json"} & set(uploaded)


def test_a_run_record_that_isnt_utf_8_is_named(root: Path) -> None:
    assert attempt(root, StoredOutside(), max_usd=0.10).result.result == "incomplete"
    (root / "out" / "release_run.json").write_bytes(b"\xff\xfe{}")
    with pytest.raises(CorruptRecord, match="release_run.json.*UTF-8"):
        attempt(root, StoredOutside())


def test_a_result_counts_the_failed_answers(root: Path) -> None:
    outcome = attempt(root, StoredOutside(workers=FailsForGood()))
    assert (outcome.result.result, outcome.result.failed) == ("gate_failed", 6)


def test_final_failures_are_printed_with_their_count_and_no_line_to_run_again(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = ReleaseApi()
    fake.result = ReleaseResult(result="gate_failed", baseline="0.18.0", failed=4)
    assert release_run(fake, tmp_path) == 1
    out = capsys.readouterr().out.replace(str(tmp_path), "")
    assert "4 failed" in out and not says_to_run_again(out)
