"""The scorer: failures are explicit errors, never scores, and the dimensions are graded concurrently with the same
blob as one after another."""

from __future__ import annotations

import random
import threading
import time
import zlib

import pytest

from fakes import V1, FakeRuntime, ScriptedModel, judge_call, text_reply
from web_evals import JudgeError
from web_evals.clients.models.base import ProviderCallError
from web_evals.clients.models.bedrock_client import BedrockClient
from web_evals.clients.models.usage import ModelUsage, llm_usage_meter
from web_evals.scoring import scorer
from web_evals.scoring.evidence.evidence_report import EvidenceReport
from web_evals.scoring.replies import DimensionGrade
from web_evals.scoring.scorer import grade_prompt, score_answer
from web_evals.types import Dimension

pytestmark = pytest.mark.usefixtures("no_backoff")


def test_transient_errors_are_retried_then_succeed() -> None:
    model = ScriptedModel(
        [
            ProviderCallError("throttled", error_type="provider_transient"),
            ProviderCallError("read timed out", error_type="provider_transient", timed_out=True),
            '{"score": 7, "text": "ok"}',
        ]
    )
    grade = grade_prompt(
        "p",
        judge=judge_call(model),
        texts=V1.scoring,
    )
    assert (grade.score, len(model.calls)) == (7.0, 3)


@pytest.mark.parametrize("bug", [TypeError("bad request shape"), KeyError("index"), ValueError("not json")])
def test_an_error_that_isnt_the_hosts_is_raised_at_once(bug: Exception) -> None:
    """A client wraps its host's failures (``ProviderCallError``); anything else is a bug, never retried as a blip."""
    model = ScriptedModel([bug, '{"score": 7, "text": "ok"}'])
    with pytest.raises(type(bug)):
        grade_prompt("p", judge=judge_call(model), texts=V1.scoring)
    assert len(model.calls) == 1


def test_transient_errors_exhausted_raise_judge_error_not_a_score() -> None:
    model = ScriptedModel([ProviderCallError("throttled", error_type="provider_transient")] * 5)
    with pytest.raises(JudgeError) as exc:
        grade_prompt(
            "p",
            judge=judge_call(model),
            texts=V1.scoring,
        )
    assert exc.value.error_type == "provider_transient"
    assert exc.value.attempts == 5


def test_fatal_errors_are_not_retried() -> None:
    model = ScriptedModel(
        [ProviderCallError("access denied", error_type="provider_fatal"), '{"score": 7, "text": "x"}']
    )
    with pytest.raises(JudgeError) as exc:
        grade_prompt(
            "p",
            judge=judge_call(model),
            texts=V1.scoring,
        )
    assert (exc.value.error_type, len(model.calls)) == ("provider_fatal", 1)


@pytest.mark.parametrize("bad", ["not json", '{"text": "no score"}', '{"score": 14, "text": "out of range"}'])
def test_unparseable_reply_gets_one_strict_reask_then_parse_error(bad: str) -> None:
    model = ScriptedModel([bad, bad])
    with pytest.raises(JudgeError) as exc:
        grade_prompt(
            "p",
            judge=judge_call(model),
            texts=V1.scoring,
        )
    assert (exc.value.error_type, len(model.calls)) == ("parse", 2)


def test_reask_recovers() -> None:
    model = ScriptedModel(["garbage", '{"score": 6, "text": "fine"}'])
    assert (
        grade_prompt(
            "p",
            judge=judge_call(model),
            texts=V1.scoring,
        ).score
        == 6.0
    )


def test_dimension_grade_rejects_out_of_range_instead_of_clamping() -> None:
    with pytest.raises(ValueError):
        DimensionGrade(score=0, text="")
    with pytest.raises(ValueError):
        DimensionGrade(score=11, text="")


def test_a_request_refused_for_its_content_is_this_answers_error_and_not_retried() -> None:
    model = ScriptedModel(
        [ProviderCallError("invalid request", error_type="provider_rejected"), '{"score": 7, "text": "x"}']
    )
    with pytest.raises(JudgeError) as exc:
        grade_prompt(
            "p",
            judge=judge_call(model),
            texts=V1.scoring,
        )
    assert (exc.value.error_type, len(model.calls)) == ("provider_rejected", 1)


def test_a_boolean_is_not_a_score() -> None:
    model = ScriptedModel(['{"score": true, "text": "yes"}', '{"score": 6, "text": "ok"}'])
    grade = grade_prompt(
        "p",
        judge=judge_call(model),
        texts=V1.scoring,
    )
    assert (grade.score, len(model.calls)) == (6.0, 2)


REPORT = {
    "verification": {
        "claims": [
            {"claim": "NVIDIA FY25 revenue $130.5B", "verdict": "supported", "evidence_url": "https://ir.nvidia.com"}
        ],
        "citation_checks": [],
        "missed_items": [],
        "hallucinations": [],
        "summary": "Mostly right.",
    },
}


def _score(judge) -> dict[str, Dimension]:
    return score_answer(
        question="Q?",
        answer="A.",
        grade=judge,
        version_file=V1,
        evidence=EvidenceReport.model_validate(REPORT),
    )


def _sequential(monkeypatch: pytest.MonkeyPatch, judge) -> dict[str, Dimension]:
    with monkeypatch.context() as m:
        m.setattr(scorer, "DIMENSION_CONCURRENCY", 1)
        return _score(judge)


@pytest.fixture
def prompts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The judge prompts score_answer sends, in dimension order."""
    seen: list[str] = []
    _sequential(monkeypatch, lambda _d, p: seen.append(p) or DimensionGrade(score=5, text="ok"))
    return seen


_JITTER = random.Random(0)


def _graded_by_prompt(_dimension: str, prompt: str) -> DimensionGrade:
    # Deterministic per prompt, with jitter so concurrent calls finish out of order.
    time.sleep(_JITTER.uniform(0, 0.03))
    return DimensionGrade(score=1 + zlib.crc32(prompt.encode()) % 10, text=f"rationale {len(prompt)}")


def test_dimensions_are_graded_at_the_same_time(prompts: list[str]) -> None:
    assert len(prompts) >= 5
    barrier = threading.Barrier(len(prompts), timeout=10)  # only passes if every call is in flight together

    def judge(_dimension: str, prompt: str) -> DimensionGrade:
        barrier.wait()
        return DimensionGrade(score=7, text="ok")

    _score(judge)


def test_concurrent_blob_matches_sequential_key_order_and_content(monkeypatch: pytest.MonkeyPatch) -> None:
    sequential = _sequential(monkeypatch, _graded_by_prompt)
    for _ in range(3):
        concurrent = _score(_graded_by_prompt)
        assert list(concurrent) == list(sequential)
        assert concurrent == sequential


def test_a_failed_dimension_is_an_error_entry_and_the_others_still_score(prompts: list[str]) -> None:
    def judge(_dimension: str, prompt: str) -> DimensionGrade:
        if prompt == prompts[1]:
            raise JudgeError("judge reply unparseable", error_type="parse", attempts=2)
        time.sleep(0.02)
        return DimensionGrade(score=6, text="ok")

    blob = _score(judge)
    dims = [k for k, v in blob.items() if v.status != "not_applicable"]
    errored = [k for k in dims if blob[k].status == "error"]
    assert len(errored) == 1
    assert blob[errored[0]] == Dimension(
        score=None, text="", status="error", error_type="parse", error="judge reply unparseable"
    )
    assert all(blob[k] == Dimension(score=6.0, text="ok", status="scored") for k in dims if k not in errored)


def test_provider_fatal_still_aborts_the_call(prompts: list[str]) -> None:
    def judge(_dimension: str, prompt: str) -> DimensionGrade:
        if prompt == prompts[2]:
            raise JudgeError("access denied", error_type="provider_fatal")
        return DimensionGrade(score=6, text="ok")

    with pytest.raises(JudgeError) as exc:
        _score(judge)
    assert exc.value.error_type == "provider_fatal"


def test_a_fatal_error_does_not_wait_for_slower_dimensions() -> None:
    release = threading.Event()

    def grade(dimension: str, _prompt: str) -> DimensionGrade:
        if dimension == "fatal":
            raise JudgeError("access denied", error_type="provider_fatal")
        assert release.wait(30)
        return DimensionGrade(score=6, text="ok")

    try:
        with pytest.raises(JudgeError):
            scorer._grade_concurrently(grade, [("slow", ""), ("fatal", "")], 2)
        assert not release.is_set()
    finally:
        release.set()


def test_unexpected_judge_exception_propagates() -> None:
    def judge(_dimension: str, _prompt: str) -> DimensionGrade:
        raise RuntimeError("bug in the judge")

    with pytest.raises(RuntimeError, match="bug in the judge"):
        _score(judge)


def _slow_grade(request: dict) -> dict:
    time.sleep(0.02)
    return text_reply('{"score": 8, "text": "ok"}', usage={"inputTokens": 100, "outputTokens": 10})


def test_usage_counts_every_call_made_on_worker_threads(prompts: list[str]) -> None:
    n = len(prompts)
    client = FakeRuntime(reply=_slow_grade)
    with llm_usage_meter() as outer, llm_usage_meter() as inner:
        _score(
            lambda _d, p: grade_prompt(
                p,
                judge=judge_call(BedrockClient(client)),
                texts=V1.scoring,
            )
        )

    assert any(t.startswith("web-evals-dimension") for t in client.threads)  # really ran off the caller's thread
    assert inner.records() == [
        ModelUsage(
            model="m",
            calls=n,
            input_tokens=100 * n,
            output_tokens=10 * n,
            cache_read_tokens=0,
            cache_write_tokens=0,
            served_as=(),
        )
    ]
    assert outer.records()[0].calls == n  # an enclosing meter sees them too


def test_a_concurrency_of_one_grades_on_the_callers_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scorer, "DIMENSION_CONCURRENCY", 1)
    threads: set[str] = set()
    _score(lambda _d, _p: threads.add(threading.current_thread().name) or DimensionGrade(score=5, text="ok"))
    assert threads == {threading.current_thread().name}


def test_an_unusable_reply_keeps_its_cause() -> None:
    model = ScriptedModel(["no json here", "still none"])
    with pytest.raises(JudgeError) as raised:
        grade_prompt("p", judge=judge_call(model), texts=V1.scoring)
    assert isinstance(raised.value.__cause__, ValueError)
