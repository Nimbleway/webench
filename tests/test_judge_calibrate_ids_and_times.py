"""`webench judge-check calibrate`: an id or a time is one in every form hosts write it, a model's tag is neither, and
a refused key stops `webench judge` too, whatever the refusal says. Offline: fake judges, invented answers."""

from pathlib import Path

import pytest

from tests.judge_fakes import FakeJudge, scorer, vendor_of
from tests.test_judge_calibrate import A, B
from tests.test_judge_calibrate_max_tries import assert_final
from tests.test_judge_calibrate_one_outage import TroubledWorld, assert_not_stopped, assert_stopped_for
from tests.test_score_run import answered, run_with
from webench.errors import ScoringStopped
from webench.scoring.run import score_run

ONE_ERROR: dict[str, tuple[str, str, str]] = {
    "a time as the id": (
        "Valar HTTP 503: overloaded, request_id=2026-12-28T10:15:02Z",
        "Valar HTTP 503: overloaded, request_id=2026-12-28T10:15:09Z",
        "Valar HTTP 503: overloaded, request_id=2026-12-28T10:16:31Z",
    ),
    "a time as an id without a label": (
        "Valar HTTP 503: overloaded (req-2026-12-28T10:15:02Z)",
        "Valar HTTP 503: overloaded (req-2026-12-28T10:15:09Z)",
        "Valar HTTP 503: overloaded (req-2026-12-28T10:16:31Z)",
    ),
    "other signs inside a labelled id": (
        "Valar HTTP 503: overloaded (trace-id: qZ/8t+K:w)",
        "Valar HTTP 503: overloaded (trace-id: hs/YmR+c)",
        "Valar HTTP 503: overloaded (trace-id: bT:nZx/D)",
    ),
    "a dot inside an id without a label": (
        "Valar HTTP 503: overloaded (req_ab.cd), try again",
        "Valar HTTP 503: overloaded (req_ef.gh), try again",
        "Valar HTTP 503: overloaded (req_ij.kl), try again",
    ),
    "JSON inside a string": (
        r'Valar HTTP 503: {"body":"{\"error\":\"overloaded\",\"request_id\":\"7f3a9b2c\"}"}',
        r'Valar HTTP 503: {"body":"{\"error\":\"overloaded\",\"request_id\":\"c07e91d4\"}"}',
        r'Valar HTTP 503: {"body":"{\"error\":\"overloaded\",\"request_id\":\"qfhs\"}"}',
    ),
    "wide spaces and line breaks": (
        'Valar HTTP 503: {"error": "overloaded",\n  "request_id" :  "7f3a"}',
        'Valar HTTP 503: {"error": "overloaded",\n  "request_id" :  "c07e"}',
        'Valar HTTP 503: {"error": "overloaded",\n  "request_id" :  "qfhs"}',
    ),
    "cut off right behind the label": (
        'Valar HTTP 503: {"error":"overloaded","request_id":"',
        'Valar HTTP 503: {"error":"overloaded","request_id":"r',
        'Valar HTTP 503: {"error":"overloaded","request_id":"req_0',
    ),
}


@pytest.mark.parametrize("kind", ONE_ERROR)
def test_an_id_or_a_time_in_any_form_is_no_difference(tmp_path: Path, kind: str) -> None:
    errors = list(ONE_ERROR[kind])
    w = TroubledWorld(tmp_path)
    for case, error in enumerate(errors):
        w.go_wrong(A, case, "returned", error)
    out = w.run(workers=1)
    assert w.judged() == {A: 3, B: 0}
    assert_stopped_for(out, errors)


# The first and the third are one error, the second is another.
DIFFERENT: dict[str, tuple[str, str, str]] = {
    "a model's tag": (
        "Valar HTTP 503: no capacity for llama3:70b",
        "Valar HTTP 503: no capacity for llama2:13b",
        "Valar HTTP 503: no capacity for llama3:70b",
    ),
    "a model's tag of digits": ("no capacity for m3:7000", "no capacity for m2:1300", "no capacity for m3:7000"),
    "a tag behind two digits": ("no capacity for m13:70b", "no capacity for m12:30b", "no capacity for m13:70b"),
    "other words behind a bare id and a space": (
        "Valar HTTP 503: request_id=7f3a overloaded",
        "Valar HTTP 503: request_id=c07e unavailable",
        "Valar HTTP 503: request_id=1b9d overloaded",
    ),
    "other words behind a quoted id in a string": (
        r"Valar HTTP 503: {\"request_id\":\"7f3a\",\"error\":\"overloaded\"}",
        r"Valar HTTP 503: {\"request_id\":\"c07e\",\"error\":\"bad gateway\"}",
        r"Valar HTTP 503: {\"request_id\":\"1b9d\",\"error\":\"overloaded\"}",
    ),
}


@pytest.mark.parametrize("kind", DIFFERENT)
def test_a_models_tag_and_the_words_behind_an_id_are_a_difference(tmp_path: Path, kind: str) -> None:
    w = TroubledWorld(tmp_path)
    for case, error in enumerate(DIFFERENT[kind]):
        w.go_wrong(A, case, "returned", error)
    assert_not_stopped(w, w.run(workers=1), failed={A: 3, B: 0})


def test_a_reply_that_quotes_a_refused_evidence_key_uses_up_a_try(tmp_path: Path) -> None:
    """The judge's wording for one counts only where the judge puts it, at the start: an answer can hold it too."""
    error = "not a JSON object: 'the page says: Nimble rejected the request (401): prompt is too long'"
    w = TroubledWorld(tmp_path, max_tries=1)
    w.go_wrong(B, 3, "returned", error)
    assert_final(w, w.run(workers=1), B)


def test_webench_judge_stops_for_a_refused_key_that_speaks_of_length(tmp_path: Path) -> None:
    error = "Nimble rejected the request (401): prompt is too long to serve without a key"
    folder = run_with(tmp_path, [answered(f"p{i}", f"answer {i}") for i in range(1, 5)])
    judge = FakeJudge()
    judge.fatal["answer 1"] = error
    with pytest.raises(ScoringStopped) as stopped:
        score_run(folder, scorer(judge), vendor_of=vendor_of, workers=1)
    assert (stopped.value.summary.stopped, judge.scored) == (error, ["answer 1"])


@pytest.mark.parametrize(
    "error", ["Valar HTTP 400: prompt is too long: 213455 tokens > 200000 maximum", "Valar HTTP 413: request too large"]
)
def test_webench_judge_goes_on_after_one_answer_that_is_too_long(tmp_path: Path, error: str) -> None:
    folder = run_with(tmp_path, [answered(f"p{i}", f"answer {i}") for i in range(1, 5)])
    judge = FakeJudge()
    judge.fatal["answer 1"] = error
    summary = score_run(folder, scorer(judge), vendor_of=vendor_of, workers=1)
    assert (summary.stopped, summary.errors, summary.scored) == (None, 1, 3)
