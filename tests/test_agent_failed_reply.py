"""An OpenAI reply that arrives saying it failed is a failed turn with the reply's own error, not an empty answer."""

import dataclasses
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

import pytest

from tests.agent_fakes import LIMITS, FakeClock, FakeRouter
from tests.fixtures import T0, agent_config
from tests.test_agent_models import FakeCreate, function_call, gpt, gpt_reply
from webench.agent.loop import Answer, ModelReply, TurnFailed, answer, attempt
from webench.agent.models import GptSession, new_session
from webench.agent.web import WebTool
from webench.agent.wire import AnswerLine
from webench.hashing import agent_config_hash
from webench.models import ResponseStatus
from webench.validation.records import responses_of

SERVER_ERROR = ("server_error", "The server had an error while processing your request. Sorry about that!")
RATE_LIMITED = ("rate_limit_exceeded", "You have sent too much this minute. Try again in 6s.")
TOO_LARGE_A_MINUTE = (
    "rate_limit_exceeded",
    "Request too large for gpt-6.1-sol on tokens per min (TPM): Limit 30000, Requested 41000.",
)
REFUSED = ("invalid_prompt", "Invalid prompt: it was flagged as potentially violating our usage policy.")
Tokens = tuple[int, int]
BILLED = (900, 70)
BILLED_USD = 900 * 2.0 / 1e6 + 70 * 10.0 / 1e6


def failed_reply(error: tuple[str, str] | None, tokens: Tokens | None = BILLED, output: Sequence[Any] = ()) -> Any:
    """A Responses reply with ``status: "failed"`` and that error code and message, and no usage for no ``tokens``."""
    return SimpleNamespace(
        id="resp-1",
        output=list(output),
        output_text="",
        status="failed",
        error=None if error is None else SimpleNamespace(code=error[0], message=error[1]),
        incomplete_details=None,
        usage=None if tokens is None else SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]),
    )


def web() -> WebTool:
    return WebTool(FakeRouter(), max_calls=LIMITS.max_calls, clock=FakeClock())


@pytest.mark.parametrize("error", [SERVER_ERROR, RATE_LIMITED, REFUSED, None], ids=lambda error: error and error[0])
async def test_a_reply_that_says_it_failed_is_a_failed_turn_with_what_it_was_billed(
    error: tuple[str, str] | None,
) -> None:
    create = FakeCreate(failed_reply(error))
    with pytest.raises(TurnFailed) as failed:
        await gpt(create).turn(None)
    assert (failed.value.tokens_in, failed.value.tokens_out, failed.value.searches) == (900, 70, 0)
    assert all(said in str(failed.value.error) for said in error or ())
    assert len(create.calls) == 1


@pytest.mark.parametrize(
    ("tokens", "spent"),
    [pytest.param(BILLED, (900, 70, BILLED_USD), id="usage"), pytest.param(None, (0, 0, 0.0), id="no usage")],
)
async def test_a_try_that_ended_on_a_failed_reply_has_its_error_and_its_spend(
    tokens: Tokens | None, spent: tuple[int, int, float]
) -> None:
    made = await attempt(gpt(FakeCreate(failed_reply(SERVER_ERROR, tokens))), web(), LIMITS)
    assert made.text == ""
    assert made.error is not None and all(said in made.error for said in SERVER_ERROR)
    assert [(turn.tokens_in, turn.tokens_out, turn.cost_usd) for turn in made.turns] == [pytest.approx(spent)]


async def test_a_reply_that_failed_after_a_web_call_keeps_what_came_before_it() -> None:
    first = gpt_reply("resp-1", function_call("c1", '{"request": "a"}'), tokens=(400, 20))
    made = await attempt(gpt(FakeCreate(first, failed_reply(SERVER_ERROR))), web(), LIMITS)
    assert [(turn.tokens_in, turn.tokens_out) for turn in made.turns] == [(400, 20), (900, 70)]
    assert [call.request for call in made.calls] == ["a"]
    assert made.error is not None and "server_error" in made.error


async def test_a_failed_reply_keeps_the_fee_of_the_searches_it_ran() -> None:
    searches = [SimpleNamespace(type="web_search_call", action=SimpleNamespace(type="search")) for _ in range(2)]
    create = FakeCreate(failed_reply(SERVER_ERROR, output=searches))
    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    session = new_session({"openai": client}, "gpt-6.1-sol", "native", "Who?")
    made = await attempt(session, web(), dataclasses.replace(LIMITS, search_fee_usd=0.01))
    (turn,) = made.turns
    assert turn.searches == 2
    assert turn.cost_usd == pytest.approx(BILLED_USD + 0.02)
    assert made.error is not None and "server_error" in made.error


async def answered(*replies: Any) -> tuple[Answer, list[float]]:
    """The answer when each try gets the next of ``replies``, and the waits between them."""
    waited: list[float] = []

    async def sleep(seconds: float) -> None:
        waited.append(seconds)

    sessions: Callable[[], GptSession] = iter([gpt(FakeCreate(reply)) for reply in replies]).__next__
    return await answer(sessions, web(), LIMITS, sleep=sleep), waited


def stored(made: Answer) -> list[ResponseStatus]:
    """The status of every try of an answer in a run whose failed answers stand."""
    config = agent_config("gpt-6.1-sol")
    line = AnswerLine.of("q1", made)
    responses = responses_of(line, config, agent_config_hash(config), started_at=T0, redact=str, failures_stand=True)
    return [response.status for response in responses]


@pytest.mark.parametrize("tokens", [BILLED, None], ids=["usage", "no usage"])
@pytest.mark.parametrize("error", [SERVER_ERROR, RATE_LIMITED], ids=lambda error: error[0])
async def test_a_reply_that_failed_on_the_vendors_side_is_tried_again_after_a_wait(
    error: tuple[str, str], tokens: Tokens | None
) -> None:
    made, waited = await answered(failed_reply(error, tokens), gpt_reply("resp-2", text="Paris."))
    assert (made.ok, made.text, made.attempts, waited) == (True, "Paris.", 2, [30])
    assert [tried.error is not None and error[0] in tried.error for tried in made.discarded] == [True]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(SERVER_ERROR, id="server error"),
        pytest.param(RATE_LIMITED, id="rate limit"),
        pytest.param(TOO_LARGE_A_MINUTE, id="too large for the rate limit"),
    ],
)
async def test_an_answer_that_ends_on_one_is_ours_in_validate(error: tuple[str, str]) -> None:
    made, waited = await answered(*(failed_reply(error) for _ in range(3)))
    assert (made.ok, made.attempts, waited) == (False, 3, [30, 60])
    assert made.error is not None and error[0] in made.error
    assert stored(made) == ["our_error"] * 3


async def test_a_reply_that_failed_on_what_was_asked_is_final_and_stands_in_validate() -> None:
    made, waited = await answered(failed_reply(REFUSED), gpt_reply("resp-2", text="Paris."))
    assert (made.ok, made.attempts, waited) == (False, 1, [])
    assert stored(made) == ["vendor_error"]


@pytest.mark.parametrize("status", ["completed", "incomplete", "in_progress", "cancelled", "queued", None])
@pytest.mark.parametrize("text", ["So far.", ""])
async def test_a_reply_with_any_other_status_is_read_as_it_is(status: str | None, text: str) -> None:
    reply = gpt_reply("resp-1", text=text)
    reply.status = status
    assert await gpt(FakeCreate(reply)).turn(None) == ModelReply(text, [], 900, 70, 0)


async def test_a_reply_that_names_no_status_is_read_as_it_is() -> None:
    reply = gpt_reply("resp-1", function_call("c1", '{"request": "a"}'), text="Looking.")
    del reply.status
    read = await gpt(FakeCreate(reply)).turn(None)
    assert (read.text, [call.request for call in read.requests], read.tokens_in) == ("Looking.", ["a"], 900)
