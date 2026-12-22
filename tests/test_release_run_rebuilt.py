"""A candidate someone rebuilt by hand inside a release run's folder, and which keys judging a stage needs."""

from datetime import date
from pathlib import Path

import pytest

from tests import test_validation_release
from tests.judge_fakes import FakeJudge, FakeJudgeNotConfigured, scorer
from tests.release_run_fakes import (
    NEXT_DAY,
    PAIRS,
    TEST_ROWS,
    Outside,
    ServedBaseline,
    attempt,
    golden_baseline,
    make_root,
    written,
)
from tests.router_fakes import GOLDEN_TRAIN_ROWS, INPUT_FILES, write_golden_datasets, write_jsonl, write_manifest
from tests.test_release_run_settings import without_exas_key
from tests.test_validation_commands import request, runtime_of
from tests.validation_fakes import Workers
from webench.api.router_build import BuildToolTableRequest, build_tool_table
from webench.errors import ScorerNotConfigured
from webench.router.eval import RouterEvalRequest, evaluate_router
from webench.scoring.web_evals import WebEvalsScorer
from webench.validation.commands import validate


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return make_root(tmp_path)


def other_data(root: Path) -> Path:
    """A dataset with one training row fewer than the run's."""
    folder = root / "other"
    write_golden_datasets(folder)
    write_jsonl(folder / "train.jsonl", GOLDEN_TRAIN_ROWS[:-1])
    write_jsonl(folder / "test.jsonl", TEST_ROWS)
    write_manifest(folder, [*INPUT_FILES, "test.jsonl"])
    return folder


def rebuild_by_hand(root: Path, datasets: Path, trained_at: date) -> None:
    """What ``router build plan-tools`` then ``router eval`` do to the run's candidate."""
    candidate, release, cache = root / "out" / "candidate", root / "release.toml", root / ".cache"
    for path in candidate.iterdir():
        path.unlink()
    build = BuildToolTableRequest(
        out=candidate, release=release, datasets=str(datasets), cache=cache, trained_at=trained_at
    )
    build_tool_table(root, build)
    evaluate_router(RouterEvalRequest(candidate=candidate, release=release, datasets=str(datasets), cache=cache))


@pytest.mark.parametrize("other", ["date", "dataset"])
@pytest.mark.parametrize("verdict", ["passed", "unchanged"])
def test_a_candidate_rebuilt_by_hand_is_made_again_as_the_run_recorded_it(root: Path, verdict: str, other: str) -> None:
    baseline = golden_baseline() if verdict == "unchanged" else ServedBaseline()
    first = Outside(baseline=baseline)
    done = attempt(root, first)
    assert done.result.result == verdict
    table = (root / "out" / "candidate" / "tool_table.json").read_bytes()
    recorded = date.fromisoformat(written(root, "release_run.json")["trained_at"])

    by_date = other == "date"
    rebuild_by_hand(root, root / "data" if by_date else other_data(root), NEXT_DAY.date() if by_date else recorded)
    second = Outside(day=NEXT_DAY, baseline=baseline)
    again = attempt(root, second)

    assert again.result.result == verdict
    assert again.result.candidate_release == done.result.candidate_release
    assert (root / "out" / "candidate" / "tool_table.json").read_bytes() == table
    assert second.asked() == [] and len(first.asked()) == (PAIRS if verdict == "passed" else 0)


def test_a_judged_stage_run_again_needs_no_evidence_key(tmp_path: Path) -> None:
    root = test_validation_release.make_root(tmp_path)
    asked = request(root, out=root / "mine")
    first = validate(root, asked, {}, runtime_of())
    assert first.scored and not first.unscored

    runtime = runtime_of(scorer=lambda env, policy: without_exas_key(FakeJudge(), policy))
    again = validate(root, asked, {}, runtime)
    assert (again.scored, again.unscored, again.stopped) == (first.scored, 0, None)


def test_a_stage_with_an_answer_still_to_judge_needs_the_evidence_keys(tmp_path: Path) -> None:
    root = test_validation_release.make_root(tmp_path)
    out = root / "mine"
    validate(root, request(root, out=out, judge=False), {}, runtime_of())
    runtime = runtime_of(scorer=lambda env, policy: without_exas_key(FakeJudge(), policy))
    with pytest.raises(ScorerNotConfigured, match="EXA_API_KEY"):
        validate(root, request(root, out=out), {}, runtime)


def without_any_key(judge: FakeJudge) -> WebEvalsScorer:
    def tools_for(vendor: str) -> str:
        raise FakeJudgeNotConfigured(f"set {vendor.upper()}_API_KEY")

    judge.not_configured = "set VALAR_API_KEY"
    made = scorer(judge)
    made.tools_for = tools_for
    return made


def test_every_missing_key_is_named_at_once(tmp_path: Path) -> None:
    root = test_validation_release.make_root(tmp_path)
    workers = Workers()
    with pytest.raises(ScorerNotConfigured) as refused:
        runtime = runtime_of(workers, scorer=lambda env, policy: without_any_key(FakeJudge()))
        validate(root, request(root, out=root / "mine"), {}, runtime)
    names = ("VALAR_API_KEY", "NIMBLE_API_KEY", "EXA_API_KEY", "PARALLEL_API_KEY")
    assert [name for name in names if name not in str(refused.value)] == []
    assert workers.sessions == {}
