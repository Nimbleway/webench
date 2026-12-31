"""`webench judge-check calibrate`: a refused evidence key is ours whatever the body of the refusal says, and a value
behind a label for a request's id is an id whatever it looks like, while errors that differ in anything else stay
different. Offline: fake judges, invented answers; the wording of a refused key is the judge's own."""

from pathlib import Path

import pytest
from web_evals.clients.evidence.retries import CallFailed, with_retries

from tests.test_judge_calibrate import A, B
from tests.test_judge_calibrate_decided_and_protected import saved
from tests.test_judge_calibrate_max_tries import assert_final, assert_open
from tests.test_judge_calibrate_one_outage import TroubledWorld, Way, assert_not_stopped, assert_stopped_for
from webench.api import exit_code_for_check

# --- a refused evidence key is ours whatever the body says ------------------------------------------------------------

REFUSED_KEY_TOO_LONG = {
    "too many tokens": 'Nimble rejected the request (401): {"error":"too many tokens in the Authorization header"}',
    "too large": "Exa rejected the request (401): request too large for an anonymous caller",
    "too long": "Parallel rejected the request (401): prompt is too long to serve without a key",
    "another vendor": "linkup rejected the request (401): prompt is too long: 213455 tokens > 200000 maximum",
}


@pytest.mark.parametrize("way", ["refused in scoring", "refused in gathering"])
@pytest.mark.parametrize("error", REFUSED_KEY_TOO_LONG.values(), ids=REFUSED_KEY_TOO_LONG)
def test_a_refused_key_whose_body_speaks_of_length_stops_the_run_at_once_and_uses_up_no_try(
    tmp_path: Path, error: str, way: Way
) -> None:
    w = TroubledWorld(tmp_path, max_tries=1)
    w.go_wrong(A, 3, way, error)
    out = w.run(workers=1)
    assert (out.stopped, exit_code_for_check(out)) == (error, 1)
    assert {version: len(judge.gathered) for version, judge in w.judges.items()} == {A: 4, B: 0}
    for _ in range(2):  # and no number of refusals adds up to a try
        assert error in w.saved_error(A, 3)
        assert saved(out)["failed_a_try"] == saved(out)["out_of_tries"] == {A: 0, B: 0}
        out = w.run(workers=1)
        assert (out.stopped, exit_code_for_check(out)) == (error, 1)
    w.recover()
    out = w.run(workers=1)
    assert (out.stopped, exit_code_for_check(out), saved(out)["missing"]) == (None, 0, {A: 0, B: 0})
    assert w.choice()["chosen"] == B


@pytest.mark.parametrize("way", ["refused in scoring", "returned", "no evidence"])
@pytest.mark.parametrize(
    "error",
    [
        "Valar HTTP 400: prompt is too long: 213455 tokens > 200000 maximum",
        "Valar HTTP 400: prompt is too long: 200401 tokens > 200000 maximum",  # 401 is no status here
        "Valar HTTP 413: request too large",
    ],
)
def test_an_answer_refused_as_too_long_without_a_401_uses_up_a_try_and_the_run_goes_on(
    tmp_path: Path, error: str, way: Way
) -> None:
    w = TroubledWorld(tmp_path, max_tries=2)
    w.go_wrong(B, 3, way, error)
    out = w.run(workers=1)
    assert out.stopped is None
    assert_open(w, out, left=1)  # every other answer is judged
    assert saved(out)["failed_a_try"] == {A: 0, B: 1}
    assert error in w.saved_error(B, 3)
    out = w.run(workers=1)
    assert_final(w, out, B)
    assert saved(out)["out_of_tries"] == {A: 0, B: 1}


# --- an id with a label is an id --------------------------------------------------------------------------------------

LABELLED = [
    "request_id=<it>",
    '{"request_id": "<it>"}',
    "{'request_id': '<it>'}",
    "request-id: <it>",
    "Request ID: <it>",
    "request id=<it>",
    '{"requestId":"<it>"}',
    "x-request-id:<it>",
    "X-Request-ID: <it>",
    "trace_id=<it>",
    "trace-id: <it>",
    '{"traceId":"<it>"}',
    "correlation_id=<it>",
    "Correlation-ID: <it>",
    "cf-ray=<it>",
    "CF-RAY: <it>",
    "Ray ID: <it>",
    "ray id: <it>",
]
# No digit; two letters; every character an id may hold inside.
ODD = ("KpLzwVbNqTdX", "qf", "bTn-Zx_Dv.Lk=P;aU")

# How a host words one error, and what it makes up for each of three requests.
ONE_ERROR: dict[str, tuple[str, tuple[str, str, str]]] = {
    **{form: (f"Valar HTTP 503: overloaded ({form}), try again later", ODD) for form in LABELLED},
    "no digit, or short": (
        'Valar HTTP 503: {"error":"overloaded","request_id":"<it>"}',
        ("req_KpLzwVbNqTdX", "7f3a9b2c", "c07e91d4"),
    ),
    "dashes and underscores": (
        "Valar HTTP 503: overloaded (request id: <it>)",
        ("q8Zt-_kPv3Lw_xRm-eYb", "Jw-8", "_7T-_"),
    ),
    "a trace of several parts": (
        "Valar HTTP 503: overloaded, x-amzn-trace-id=<it>",
        (
            "Root=1-67891233-abcdef012345678912345678",
            "Root=1-67891240-0a1b2c3d4e5f60718293a4b5;Parent=53995c3f42cd8ad8;Sampled=1",
            "Self=1-67891251-9f8e7d6c5b4a39281706f5e4;Root=1-67891251-77aa88bb99cc00dd11ee22ff",
        ),
    ),
    "a place behind a dash": (
        "Valar HTTP 503: cf-ray: <it>",
        ("8f2b1c3d4e5f6a7b-TLV", "8f2b1c9907aed142-FRA", "9e-AMS"),
    ),
    "cut off": ('Valar HTTP 503: {"error":"overloaded","request_id":"<it>', ("req_011Cac", "req_9Kp", "req_0")),
    "cut off, of another form": ('Valar HTTP 503: {"error":"overloaded","traceId":"<it>', ("7f3a9b2c-", "c0", "x")),
    "req_ without a label": (
        "Valar HTTP 503: overloaded (<it>), try again later",
        ("req_KpLzwVbNqTdX", "req_qf", "req_bTn-Zx_Dv"),
    ),
    "req- without a label": ("Valar HTTP 503: overloaded for <it>", ("req-KpLzwVbNqTdX", "req-7", "req-bTn-Zx_Dv")),
    "an hour of one digit": ("Valar HTTP 503: overloaded since <it>", ("9:15:02", "9:59:58", "10:00:03")),
}


@pytest.mark.parametrize("kind", ONE_ERROR)
def test_three_errors_in_a_row_that_differ_only_in_a_labelled_id_or_a_time_stop_the_run(
    tmp_path: Path, kind: str
) -> None:
    words, made_up = ONE_ERROR[kind]
    errors = [words.replace("<it>", it) for it in made_up]
    assert len(set(errors)) == 3
    w = TroubledWorld(tmp_path)
    for case, error in enumerate(errors):
        w.go_wrong(A, case, "returned", error)
    out = w.run(workers=1)
    assert w.judged() == {A: 3, B: 0}
    assert_stopped_for(out, errors)
    assert [error in w.saved_error(A, case) for case, error in enumerate(errors)] == [True] * 3


# --- different errors stay different ----------------------------------------------------------------------------------

# The first and the third are one error, the second is another: only when all three count as one does the run stop.
DIFFERENT: dict[str, tuple[str, str, str]] = {
    "other words behind a quoted id": (
        'Valar HTTP 503: {"request_id":"7f3a9b2c","error":"overloaded"}',
        'Valar HTTP 503: {"request_id":"c07e91d4","error":"bad gateway"}',
        'Valar HTTP 503: {"request_id":"1b9d4f7a","error":"overloaded"}',
    ),
    "other words behind a bare id": (
        "Valar HTTP 503: trace-id=7f3a9b2c,error=overloaded",
        "Valar HTTP 503: trace-id=c07e91d4,error=unavailable",
        "Valar HTTP 503: trace-id=1b9d4f7a,error=overloaded",
    ),
    "other words behind an id without a label": (
        "Valar HTTP 503: (req_KpLzwVbNqTdX) overloaded",
        "Valar HTTP 503: (req_qfHsYmRcJgWe) unavailable",
        "Valar HTTP 503: (req_bTnZxDvLkPaU) overloaded",
    ),
    "other words before the label": (
        'Valar HTTP 503: {"error":"overloaded","request_id":"7f3a9b2c"}',
        'Valar HTTP 503: {"error":"bad gateway","request_id":"c07e91d4"}',
        'Valar HTTP 503: {"error":"overloaded","request_id":"1b9d4f7a"}',
    ),
    "another status": ("HTTP 503 (request id: KpLz)", "HTTP 500 (request id: qfHs)", "HTTP 503 (request id: bTnZ)"),
    "a bare label": ("HTTP 503: request id missing", "HTTP 503: request id malformed", "HTTP 503: request id missing"),
    "a label for something else": (
        "Valar HTTP 503: no capacity, model_id=judge-large",
        "Valar HTTP 503: no capacity, model_id=judge-small",
        "Valar HTTP 503: no capacity, model_id=judge-large",
    ),
    "a word like freq_high": ("no capacity for freq_high", "no capacity for freq_low", "no capacity for freq_high"),
    "a date inside a model's name": (
        "the model m-2026-01-31 does not exist",
        "the model m-2026-02-28 does not exist",
        "the model m-2026-01-31 does not exist",
    ),
    "long words without a digit": (
        "Valar HTTP 503: InternalServerErrorException",
        "Valar HTTP 503: ServiceUnavailableException",
        "Valar HTTP 503: InternalServerErrorException",
    ),
    "a number of nine digits": ("used 104857600 bytes", "used 209715200 bytes", "used 104857600 bytes"),
}


@pytest.mark.parametrize("kind", DIFFERENT)
def test_errors_in_a_row_that_differ_in_more_than_an_id_are_no_outage(tmp_path: Path, kind: str) -> None:
    w = TroubledWorld(tmp_path)
    for case, error in enumerate(DIFFERENT[kind]):
        w.go_wrong(A, case, "returned", error)
    assert_not_stopped(w, w.run(workers=1), failed={A: 3, B: 0})
    assert [error in w.saved_error(A, case) for case, error in enumerate(DIFFERENT[kind])] == [True] * 3


# --- the wording is the judge's own -----------------------------------------------------------------------------------


def said_by_the_judge(vendor: str, status: int) -> str:
    """The text the judge's own web calls fail with when an evidence vendor answers with this status."""

    def call() -> None:
        raise CallFailed(status, detail='{"error":"no"}', last="the last attempt failed")

    with pytest.raises(RuntimeError) as raised:
        with_retries(call, name=vendor, failure="search failed")
    return str(raised.value)


@pytest.mark.parametrize("vendor", ["nimble", "Exa"])
@pytest.mark.parametrize(("status", "way", "used"), [(401, "refused in gathering", 0), (403, "no evidence", 1)])
def test_the_judges_own_error_for_a_refused_key_uses_up_no_try_and_the_one_for_a_refused_page_does(
    tmp_path: Path, status: int, way: Way, used: int, vendor: str
) -> None:
    error = said_by_the_judge(vendor, status)
    w = TroubledWorld(tmp_path, max_tries=1)
    w.go_wrong(B, 3, way, error)
    out = w.run(workers=1)
    assert error in w.saved_error(B, 3)
    assert saved(out)["failed_a_try"] == saved(out)["out_of_tries"] == {A: 0, B: used}
