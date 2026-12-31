"""Whose failure a refusal is when a policy or the account is behind it. A request refused under a policy stands and
isn't asked again. An account that is closed, on hold, out of quota or not let in fails every request, whatever its
error says of a policy."""

from pathlib import Path

import pytest

from tests.test_validation_commands import root
from tests.test_validation_final_failures import CANDIDATE, Scripted, a_try, final, run_stage, sent
from webench.vendors.errors import fails_one_request_only

__all__ = ["root"]

REFUSED_400 = (
    "BadRequestError: Error code: 400 - {{'error': {{'message': 'This request was declined.', 'type': "
    "'invalid_request_error', 'param': None, 'code': '{code}'}}}}"
)
FAILED_REPLY = "ReplyFailed: {code}: This request was declined."
POLICY_CODES = (
    "cyber_policy",
    "bio_policy",
    "misalignment_policy_violation",
    "image_content_policy_violation",
    "content_policy_violation",
    "ResponsibleAIPolicyViolation",
)
DISABLED = (
    "BadRequestError: Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'This "
    "organization has been disabled for violating our Usage Policy.'}}"
)


@pytest.mark.parametrize("code", POLICY_CODES)
@pytest.mark.parametrize("text", [REFUSED_400, FAILED_REPLY], ids=["refused", "failed reply"])
def test_a_request_refused_with_a_policys_code_fails_alone(text: str, code: str) -> None:
    assert fails_one_request_only(text.format(code=code))


@pytest.mark.parametrize(
    "text",
    [
        "BadRequestError: Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': "
        "'Output blocked by content filtering policy'}}",
        "ValidationException: An error occurred (ValidationException) when calling the Converse operation: Output "
        "blocked by content filtering policy",
    ],
    ids=["400", "ValidationException"],
)
def test_an_answer_blocked_by_the_content_filtering_policy_fails_alone(text: str) -> None:
    assert fails_one_request_only(text)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(DISABLED, id="disabled"),
        pytest.param(
            "BadRequestError: Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', "
            "'message': 'Requests are paused while we look into use against our usage policy.', 'details': "
            "{'error_code': 'organization_on_hold'}}}",
            id="on hold",
        ),
        pytest.param(
            "BadRequestError: Error code: 400 - Your account has been deactivated for violating our usage policy.",
            id="deactivated",
        ),
        pytest.param(
            "AccessDeniedException: An error occurred (AccessDeniedException) when calling the Converse operation: "
            "Access was suspended under the usage policy.",
            id="access denied",
        ),
        pytest.param(
            "ServiceQuotaExceededException: An error occurred (ServiceQuotaExceededException) when calling the "
            "Converse operation: Too many tokens for this account.",
            id="service quota",
        ),
        pytest.param(
            "APIError: Request too large for gpt-6.1-sol on tokens per day (TPD): Limit 90000, Requested 91000",
            id="tokens per day",
        ),
    ],
)
def test_an_account_that_cant_be_served_isnt_one_requests_failure(text: str) -> None:
    assert not fails_one_request_only(text)


@pytest.mark.parametrize(
    "account",
    [
        "organization has been disabled",
        "organization_on_hold",
        "account has been deactivated",
        "AccessDenied",
        "ServiceQuotaExceeded",
        "tokens per day",
    ],
)
def test_no_word_of_a_refused_request_makes_an_accounts_failure_one_requests(account: str) -> None:
    refusals = "; ".join([*POLICY_CODES, "content filtering policy", "usage policy", "prompt is too long"])
    assert not fails_one_request_only(f"BadRequestError: Error code: 400 - {refusals}; {account}")
    assert not fails_one_request_only(f"BadRequestError: Error code: 400 - {account}: {refusals}")


@pytest.mark.parametrize(
    ("text", "alone"),
    [
        pytest.param("AuthenticationError: Error code: 401 - Ended under our usage policy.", False, id="401"),
        pytest.param("PermissionDeniedError: Error code: 403 - Closed under our usage policy.", False, id="403"),
        pytest.param("Valar HTTP 413: the body is over 32 MB", True, id="HTTP 413"),
        pytest.param(
            "BadRequestError: Error code: 400 - Your data retention policy doesn't allow this endpoint",
            False,
            id="another policy",
        ),
        pytest.param("ReplyFailed: invalid_prompt: The prompt was rejected.", False, id="no policy named"),
        pytest.param(
            "BadRequestError: Error code: 400 - Rejected as a result of our safety system.", False, id="safety system"
        ),
        pytest.param(
            "BadRequestError: Error code: 400 - prompt is too long for your organization's account: 900 tokens",
            True,
            id="too long, naming the organization",
        ),
        pytest.param("BadRequestError: Error code: 400 - bad request", False, id="nothing said"),
    ],
)
def test_every_other_refusal_stays_whose_it_was(text: str, alone: bool) -> None:
    assert fails_one_request_only(text) is alone


@pytest.mark.parametrize(
    ("error", "status", "asked_again"),
    [
        pytest.param(FAILED_REPLY.format(code="cyber_policy"), "vendor_error", [], id="a request refused by policy"),
        pytest.param(DISABLED, "our_error", [(CANDIDATE, "s1")], id="a disabled organization"),
    ],
)
def test_validate_keeps_a_request_refused_by_policy_and_asks_a_closed_accounts_again(
    root: Path, error: str, status: str, asked_again: list[tuple[str, str]]
) -> None:
    first = run_stage(root, Scripted({CANDIDATE: {"s1": (a_try((1.0, 0.0), error=error),)}}))
    assert final(first, CANDIDATE, "s1").status == status
    workers = Scripted()
    run_stage(root, workers)
    assert sent(workers) == asked_again
