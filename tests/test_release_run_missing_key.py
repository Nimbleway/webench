"""``webench release run`` without a key the pilot of the candidate on disk needs: refused before it takes away the
result another candidate got, or its upload."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from tests.release_run_fakes import attempt, golden_baseline, make_root, written
from tests.release_run_targets_fakes import RESULTS, StoredOutside, planned
from tests.storage_fakes import MemoryStore
from tests.test_release_report_own_candidate import leave_another_candidate, reported_candidate
from tests.test_release_run_cli import release_run
from tests.test_release_run_errors import LiveApi
from tests.test_release_run_own_candidate import (
    BUILDER,
    COUNTS,
    OTHER_COUNTS,
    RESULT_FILES,
    baseline_of,
    changed_builder,
    put_on_disk,
    recorded,
    result_files,
    table_of,
    uploads,
)
from tests.test_release_run_recovery import unconfigured
from tests.test_release_run_settings import NoExaKey
from tests.test_release_run_upload import BUILT, PILOTED, RECORDS, assert_finished_upload
from webench.api.router_build import build_tool_table
from webench.validation.commands import ValidationRuntime


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return make_root(tmp_path)


class NoModelKey(StoredOutside):
    """A StoredOutside in which the models to ask, when there are any, have no key."""

    def runtime(self) -> ValidationRuntime:
        return replace(super().runtime(), missing_model_keys=lambda models, env: ["OPENAI_API_KEY"] if models else [])


def no_judge_key(store: MemoryStore) -> StoredOutside:
    return StoredOutside(store=store, judge=unconfigured())


def no_evidence_key(store: MemoryStore) -> StoredOutside:
    return NoExaKey(store=store)


def no_model_key(store: MemoryStore) -> StoredOutside:
    return NoModelKey(store=store)


Keyless = Callable[[MemoryStore], StoredOutside]


@pytest.mark.parametrize(
    ("keyless", "key"),
    [(no_judge_key, "VALAR_API_KEY"), (no_evidence_key, "EXA_API_KEY"), (no_model_key, "OPENAI_API_KEY")],
    ids=["the judge's", "an evidence vendor's", "a model's"],
)
@pytest.mark.parametrize("verdict", ["passed", "gate_failed", "unchanged"])
def test_a_missing_key_leaves_the_result_and_upload_of_the_candidate_before_the_one_on_disk(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    verdict: str,
    keyless: Keyless,
    key: str,
) -> None:
    store, baseline = MemoryStore(), baseline_of(verdict)
    recorded(root, verdict, store)
    new = leave_another_candidate(root, monkeypatch, baseline)
    held, uploaded = result_files(root), uploads(store)
    assert None not in held and "index.json" in StoredOutside(store=store).uploaded()

    refused = keyless(store)
    refused.baseline = baseline
    assert release_run(LiveApi(refused), root, "--results", RESULTS) == 2  # type: ignore[arg-type]
    assert key in capsys.readouterr().err and refused.asked() == []
    assert result_files(root) == held and uploads(store) == uploaded

    with_keys = StoredOutside(store=store, baseline=baseline)
    assert attempt(root, with_keys, results=RESULTS).result.result == "passed"
    assert reported_candidate(root) == new
    assert_finished_upload(root, with_keys.uploaded(), RECORDS | BUILT | PILOTED | set(RESULT_FILES))


def test_another_candidate_that_changes_nothing_needs_no_key(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The baseline ships what the changed builder makes, so the first candidate was piloted and the new one isn't."""
    store, baseline = MemoryStore(), golden_baseline(COUNTS, OTHER_COUNTS)
    first = StoredOutside(store=store, baseline=baseline)
    assert attempt(root, first, results=RESULTS).result.result == "passed"
    monkeypatch.setattr(BUILDER, changed_builder)
    table_of(root).unlink()
    assert planned(root, StoredOutside(baseline=baseline)).pilot is None

    keyless = no_judge_key(store)
    keyless.baseline = baseline
    assert attempt(root, keyless, results=RESULTS).result.result == "unchanged"


@pytest.mark.parametrize("keyless", [no_evidence_key, no_model_key], ids=["an evidence vendor's", "a model's"])
def test_another_candidate_whose_pilot_is_answered_and_judged_needs_no_key_to_ask_or_check_facts_with(
    root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory, keyless: Keyless
) -> None:
    """The first candidate is put back after the second was piloted: its answers and verdicts are all there."""
    store = MemoryStore()
    recorded(root, "passed", store)
    candidate, kept = reported_candidate(root), tmp_path_factory.mktemp("kept") / "candidate"
    (root / "out" / "candidate").rename(kept)
    monkeypatch.setattr(BUILDER, changed_builder)
    assert attempt(root, StoredOutside(store=store), results=RESULTS).result.result == "passed"
    assert reported_candidate(root) != candidate
    put_on_disk(root, kept)
    monkeypatch.setattr(BUILDER, build_tool_table)

    again = keyless(store)
    assert attempt(root, again, results=RESULTS).result.result == "passed"
    assert again.asked() == [] and written(root, "release_result.json")["result"] == "passed"
    assert reported_candidate(root) == candidate
