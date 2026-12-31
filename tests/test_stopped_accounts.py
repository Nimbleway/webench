"""An account that is on hold, disabled, deactivated, suspended or terminated fails every request on it. Its error is
ours, to be asked again later, whichever part of the recorded text says so: the words, the code or the error's class
name, and whatever it says of a policy beside it."""

import pytest

from tests.test_agent_policy_codes import refused, statuses
from webench.agent.loop import ERROR_CHARS
from webench.vendors.errors import fails_one_request_only

UNDER_REVIEW = "Requests are paused while we look into use against our usage policy."


@pytest.mark.parametrize(
    "text",
    [
        "BadRequestError: Error code: 400 - Your account is on hold while we look into use against our usage policy.",
        "BadRequestError: Error code: 400 - Your organization was suspended for violating our usage policy.",
        "BadRequestError: Error code: 400 - Under our usage policy, this account has been terminated.",
        "BadRequestError: cyber_policy: Error code: 400 - Your account is suspended.",
        "ReplyFailed: content_filter: This organization has been terminated.",
        "ReplyFailed: bio_policy: This organisation is disabled.",
        "BadRequestError: Error code: 400 - {'error': {'message': 'Your account was deactivated.', 'code': "
        "'content_policy_violation'}}",
    ],
    ids=[
        "on hold, usage policy",
        "suspended, usage policy",
        "terminated, usage policy",
        "suspended, a policy's code",
        "terminated, a policy's code",
        "disabled, a policy's code",
        "deactivated, a policy's code",
    ],
)
def test_an_account_said_in_words_to_be_stopped_isnt_one_requests_failure(text: str) -> None:
    assert not fails_one_request_only(text)


@pytest.mark.parametrize("name", ["OrganizationOnHoldError", "AccountSuspendedError", "OrganizationDisabledError"])
async def test_an_account_only_the_errors_class_name_says_is_stopped_is_ours(name: str) -> None:
    """The text is as anthropic 2.18's ``OrganizationOnHoldError`` gives it, the code last. That SDK is only in the
    agent workers' environments, so the class is made here."""
    error = type(name, (Exception,), {})(
        f"400 {UNDER_REVIEW} {'e' * ERROR_CHARS} (error_code: organization_on_hold, path: /v1/messages, type: "
        "invalid_request_error)"
    )
    assert "organization_on_hold" not in str(error)[:ERROR_CHARS]
    assert await statuses(error) == ["our_error"]


@pytest.mark.parametrize(
    "code",
    [
        "organization_on_hold",
        "account_suspended",
        "organization_suspended",
        "account_terminated",
        "account_deactivated",
        "organization_disabled",
    ],
)
async def test_an_account_only_the_code_says_is_stopped_is_ours(code: str) -> None:
    assert await statuses(refused(code, UNDER_REVIEW)) == ["our_error"]


@pytest.mark.parametrize(
    "text",
    [
        "BadRequestError: cyber_policy: Error code: 400 - This request from your account was declined.",
        "BadRequestError: Error code: 400 - Your organization agreed to our usage policy, which this request violates.",
        "ReplyFailed: content_filter: A question about a suspended bridge was declined.",
        "BadRequestError: Error code: 400 - prompt is too long: 'Who signed the terminated contract ...'",
        "BadRequestError: Error code: 400 - 'How long was the call on hold?' was flagged under our usage policy.",
        "BadRequestError: cyber_policy: Error code: 400 - Your account asked too much. The bridge is suspended.",
    ],
    ids=[
        "an account, a policy's code",
        "an organization, usage policy",
        "a suspended bridge, a policy's code",
        "a terminated contract, too long",
        "a call on hold, usage policy",
        "an account in the sentence before",
    ],
)
def test_a_refused_request_that_doesnt_say_its_account_is_stopped_fails_alone(text: str) -> None:
    assert fails_one_request_only(text)


async def test_an_answer_refused_by_policy_for_a_question_about_something_suspended_stands() -> None:
    assert await statuses(refused("cyber_policy", "A question about a suspended bridge was declined.")) == [
        "vendor_error"
    ]
