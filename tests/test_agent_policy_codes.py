"""A model's host may put the code of a refusal in its error's class alone, as the openai SDK does. The loop records it
with the message, so a request refused by policy is that request's own failure wherever the host put the code, and an
account's failure stays the account's."""

import asyncio
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import httpx2
import openai
import pytest

from tests.agent_fakes import LIMITS, FakeSession
from tests.test_agent_failed_reply import answered, failed_reply, stored, web
from tests.test_validation_commands import root
from tests.test_validation_final_failures import Scripted, final, run_stage, sent
from webench.agent.loop import Attempt, answer, attempt
from webench.agent.models import new_session
from webench.vendors.errors import fails_one_request_only

__all__ = ["root"]

GPT = "gpt-6.1-sol"
DECLINED = "This request was declined."
KEY = "-".join(["sk", "proj", "k" * 40])
CLASSES: dict[int, type[openai.APIStatusError]] = {
    400: openai.BadRequestError,
    401: openai.AuthenticationError,
    403: openai.PermissionDeniedError,
    429: openai.RateLimitError,
}
REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/responses")


def refused(code: str | None, message: str = DECLINED, *, status: int = 400) -> openai.APIStatusError:
    """The SDK's error for a refused request: its text is the status and the message, and only its class has the
    code."""
    response, body = httpx2.Response(status, request=REQUEST), {"code": code, "message": message}
    return CLASSES[status](f"Error code: {status} - {message}", response=response, body=body)


def broken_off(code: str, message: str = DECLINED) -> openai.APIError:
    """The SDK's error for a reply that ends on one: its text is the message alone."""
    return openai.APIError(message, REQUEST, body={"code": code, "message": message})


async def recorded(error: Exception) -> str | None:
    made = await attempt(FakeSession(error), web(), LIMITS, redact=lambda text: text.replace(KEY, "***"))
    return made.error


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(
            refused("cyber_policy"),
            "BadRequestError: cyber_policy: Error code: 400 - This request was declined.",
            id="after the status",
        ),
        pytest.param(
            broken_off("cyber_policy"), "APIError: cyber_policy: This request was declined.", id="the message alone"
        ),
        pytest.param(
            refused("cyber_policy", f"{'e' * 250} key {KEY} {'f' * 100}"),
            "BadRequestError: " + f"cyber_policy: Error code: 400 - {'e' * 250} key *** {'f' * 100}"[:300],
            id="redacted, then cut to 300 characters",
        ),
    ],
)
async def test_a_code_only_the_errors_class_carries_is_recorded_before_the_message(
    error: Exception, expected: str
) -> None:
    assert await recorded(error) == expected


async def test_a_code_the_message_holds_past_the_300_characters_kept_isnt_cut_off() -> None:
    message = "e" * 300
    response = httpx2.Response(400, request=REQUEST)
    body = {"message": message, "type": "invalid_request_error", "param": None, "code": "cyber_policy"}
    error = openai.BadRequestError(f"Error code: 400 - {{'error': {body}}}", response=response, body=body)
    made = await recorded(error)
    assert made is not None and "cyber_policy" in made
    assert len(made) == len("BadRequestError: ") + 300


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(refused(None), "BadRequestError: Error code: 400 - This request was declined.", id="no code"),
        pytest.param(
            HTTPError("https://example.com", 403, "Forbidden", None, None),  # type: ignore[arg-type]
            "HTTPError: HTTP Error 403: Forbidden",
            id="a code that is a number",
        ),
        pytest.param(
            broken_off("cyber_policy", "Declined (cyber_policy)."),
            "APIError: Declined (cyber_policy).",
            id="a code the message holds",
        ),
    ],
)
async def test_an_error_with_no_other_code_to_tell_is_recorded_as_before(error: Exception, expected: str) -> None:
    assert await recorded(error) == expected


async def statuses(error: Exception) -> list[str]:
    """The status of every try of an answer whose every try ends on ``error``, in a run whose failed answers stand."""
    return [*stored(await answer(lambda: FakeSession(error), web(), LIMITS, sleep=None))]


@pytest.mark.parametrize(
    ("code", "status", "message"),
    [
        ("cyber_policy", 400, "This request is unauthorized."),
        ("bio_policy", 400, "This kind of request is forbidden by our policy."),
        ("misalignment_policy_violation", 400, "The model tried an action of unknown effect."),
        ("content_policy_violation", 400, "The model gpt-6.1-sol is not supported for this request."),
        ("image_content_policy_violation", 403, DECLINED),
        ("content_filter", 400, DECLINED),
        ("ResponsibleAIPolicyViolation", 400, DECLINED),
    ],
)
async def test_a_request_refused_with_a_policys_code_in_the_errors_class_stands(
    code: str, status: int, message: str
) -> None:
    assert await statuses(refused(code, message, status=status)) == ["vendor_error"]


@pytest.mark.parametrize(
    "text",
    [
        "ReplyFailed: misalignment_policy_violation: This kind of request is forbidden by our policy.",
        "PermissionDeniedError: Error code: 403 - {'error': {'message': 'The model tried an action of unknown effect.',"
        " 'type': 'invalid_request_error', 'param': None, 'code': 'content_filter'}}",
    ],
    ids=["a failed reply", "status 403"],
)
def test_a_request_refused_with_a_policys_code_in_the_text_fails_alone_whatever_else_it_says(text: str) -> None:
    assert fails_one_request_only(text)


@pytest.mark.parametrize(
    ("code", "message"),
    [
        pytest.param("cyber_policy", "Your credit balance is too low to access the API.", id="out of credit"),
        pytest.param(
            "content_filter", "This organization has been disabled for violating our Usage Policy.", id="disabled"
        ),
        pytest.param(
            "organization_on_hold",
            "Requests are paused while we look into use against our usage policy.",
            id="on hold, by its own code",
        ),
    ],
)
async def test_an_account_out_of_credit_closed_or_on_hold_is_ours_beside_a_policy(code: str, message: str) -> None:
    assert await statuses(refused(code, message)) == ["our_error"]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            broken_off("insufficient_quota", "Please check your plan and billing details."), id="insufficient_quota"
        ),
        pytest.param(
            broken_off("rate_limit_exceeded", "Request too large for gpt-6.1-sol. Its tokens must be reduced."),
            id="rate_limit_exceeded",
        ),
        pytest.param(refused("invalid_api_key", "Incorrect API key provided.", status=401), id="invalid_api_key"),
    ],
)
async def test_an_error_with_an_accounts_code_in_its_class_is_ours(error: Exception) -> None:
    assert set(await statuses(error)) == {"our_error"}


async def test_a_reply_refused_by_policy_whose_text_reads_as_a_rate_limit_is_tried_again_as_before() -> None:
    """The loop has always tried an error that holds "rate" again, "generated" too. The code is in this one's text."""
    replies = [failed_reply(("content_filter", "The reply could not be generated.")) for _ in range(3)]
    made, waited = await answered(*replies)
    assert (made.attempts, waited, stored(made)[-1]) == (3, [30, 60], "vendor_error")


def refused_by_the_host(status: int, error: dict[str, Any]) -> Attempt:
    """What the loop makes of a first request the host refuses, as the installed SDK tells it. No network."""

    async def ask() -> Attempt:
        transport = httpx2.MockTransport(lambda request: httpx2.Response(status, json={"error": error}))
        http = openai.DefaultAsyncHttpxClient(transport=transport)
        async with openai.AsyncOpenAI(api_key="test", max_retries=0, http_client=http) as client:
            return await attempt(new_session({"openai": client}, GPT, "alone", "Who?"), web(), LIMITS)

    return asyncio.run(ask())


def test_a_question_refused_by_policy_in_the_pilot_isnt_asked_again_and_the_stage_finishes(root: Path) -> None:
    error = {"message": "This request is unauthorized.", "type": "invalid_request_error", "code": "cyber_policy"}
    made = refused_by_the_host(403, error)
    candidate = f"{GPT}@candidate"

    first = run_stage(root, Scripted({candidate: {"s1": (made,)}}), models=[GPT])
    assert final(first, candidate, "s1").status == "vendor_error"
    assert (first.failed, first.lost, first.unfinished) == (1, 0, False)

    workers = Scripted()
    again = run_stage(root, workers, models=[GPT])
    assert sent(workers) == []
    assert (again.failed, again.lost, again.unfinished) == (1, 0, False)
