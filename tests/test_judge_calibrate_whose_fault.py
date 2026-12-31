"""`webench judge-check calibrate`: expired AWS credentials and an account's own spend limit are ours, as a refused key
is, and the parts of an id or a time that no other test needs. Offline: fake judges, invented answers."""

from pathlib import Path

import pytest

from tests.test_judge_calibrate import A, B
from tests.test_judge_calibrate_decided_and_protected import saved
from tests.test_judge_calibrate_max_tries import assert_final
from tests.test_judge_calibrate_one_outage import TroubledWorld, assert_not_stopped, assert_stopped_for
from webench.api import exit_code_for_check

BEDROCK = "bedrock:judge-large converse failed (fatal): An error occurred ({}) when calling the Converse operation: {}"

OURS = {
    "expired AWS credentials": BEDROCK.format(
        "ExpiredTokenException", "The security token included in the request is expired"
    ),
    "unknown AWS credentials": BEDROCK.format(
        "UnrecognizedClientException", "The security token included in the request is invalid."
    ),
    "a billing limit": "HTTP 400: Billing hard limit has been reached",
    "a proxy's budget": "HTTP 400: Budget has been exceeded! Current cost: 10.2, Max budget: 10.0",
}


@pytest.mark.parametrize("error", OURS.values(), ids=OURS)
def test_a_refusal_of_our_account_uses_up_no_try_and_the_run_finishes_once_it_is_repaired(
    tmp_path: Path, error: str
) -> None:
    w = TroubledWorld(tmp_path, max_tries=1)
    w.go_wrong(A, 3, "refused in scoring", error)
    for _ in range(2):
        out = w.run(workers=1)
        assert (out.stopped, exit_code_for_check(out)) == (error, 1)
        assert saved(out)["failed_a_try"] == saved(out)["out_of_tries"] == {A: 0, B: 0}
    w.recover()
    out = w.run(workers=1)
    assert (out.stopped, saved(out)["missing"]) == (None, {A: 0, B: 0})


@pytest.mark.parametrize(
    "error",
    [
        "not a JSON object: 'The page says that your session token is expired'",
        "not a JSON object: 'The budget has been exceeded by 3 million euros'",
        "Valar HTTP 422: the answer says a hard limit has been reached",
    ],
)
def test_an_answer_that_speaks_of_a_token_a_budget_or_a_limit_uses_up_a_try(tmp_path: Path, error: str) -> None:
    w = TroubledWorld(tmp_path, max_tries=1)
    w.go_wrong(B, 3, "returned", error)
    assert_final(w, w.run(workers=1), B)


ONE_ERROR = {
    "a time without seconds": [f"Valar HTTP 503: overloaded since {t}, try later" for t in ("9:15", "10:16", "10:47")],
    "a time without seconds behind a date": [f"HTTP 503: down since 2026-12-28T10:{m}Z" for m in ("15", "16", "47")],
    "a time with a comma": [f"HTTP 503: down since 10:15:{s}" for s in ("02,123", "09,4", "31,77")],
    "a Unix time": [f"HTTP 503: retry at {t}" for t in ("1798453476", "1798453477.123", "1798453502.7")],
    "an escaped line break behind a label": [
        rf'HTTP 503: {{"body":"overloaded\nrequest id:\n{i}"}}' for i in ("ab-cd", "q", "x_y")
    ],
}


@pytest.mark.parametrize("kind", ONE_ERROR)
def test_errors_that_differ_only_in_a_time_or_an_id_stop_the_run(tmp_path: Path, kind: str) -> None:
    w = TroubledWorld(tmp_path)
    for case, error in enumerate(ONE_ERROR[kind]):
        w.go_wrong(A, case, "returned", error)
    out = w.run(workers=1)
    assert w.judged() == {A: 3, B: 0}
    assert_stopped_for(out, ONE_ERROR[kind])


def test_a_word_that_ends_in_ray_is_no_label(tmp_path: Path) -> None:
    w = TroubledWorld(tmp_path)
    for case, name in enumerate(("east", "west", "east")):
        w.go_wrong(A, case, "returned", f"HTTP 503: no capacity in array id={name}")
    assert_not_stopped(w, w.run(workers=1), failed={A: 3, B: 0})
