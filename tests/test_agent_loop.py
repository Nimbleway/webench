"""The agent loop: turns, the budget left, limits, and attempts."""

import hashlib

import pytest

from tests.agent_fakes import LIMITS, FakeClock, FakeRouter, FakeSession, asks, hit, says, search_response
from webench.agent import prompt
from webench.agent.loop import Call, Limits, ModelReply, answer, attempt
from webench.agent.web import BUDGET_USED, CALL_LIMIT, WebTool


def tool(router: FakeRouter | None = None, limits: Limits = LIMITS) -> WebTool:
    return WebTool(router or FakeRouter(), max_calls=limits.max_calls, clock=FakeClock())


async def test_an_answer_with_no_call_is_one_turn() -> None:
    session = FakeSession(says("Paris."))
    made = await attempt(session, tool(), LIMITS, clock=FakeClock(2.0))
    assert (made.text, made.error, made.calls) == ("Paris.", None, [])
    (turn,) = made.turns
    assert (turn.tokens_in, turn.tokens_out, turn.latency_s) == (1000, 100, 2.0)
    assert turn.cost_usd == pytest.approx(1000 * 2.0 / 1e6 + 100 * 10.0 / 1e6)
    assert session.given == [None]


async def test_tool_results_go_back_to_the_model_by_id() -> None:
    session = FakeSession(asks("a", "b"), says("Done."))
    made = await attempt(session, tool(), LIMITS)
    results = session.given[1]
    assert results is not None and [result.id for result in results] == ["call-0", "call-1"]
    assert all(result.text.startswith("[1] Title 1") for result in results)
    assert [call.request for call in made.calls] == ["a", "b"] and made.text == "Done."


async def test_the_budget_left_counts_tokens_and_fees() -> None:
    router = FakeRouter(search_response(hit(1), cost=0.05))
    session = FakeSession(
        asks("first", tokens_in=10_000, tokens_out=1_000), asks("second", tokens_in=20_000, tokens_out=0), says("x")
    )
    await attempt(session, tool(router), LIMITS)
    first_turn = 10_000 * 2.0 / 1e6 + 1_000 * 10.0 / 1e6
    second_turn = 20_000 * 2.0 / 1e6
    assert [left for _, left in router.asked] == pytest.approx(
        [0.36 - first_turn, 0.36 - first_turn - second_turn - 0.05]
    )


async def test_an_unknown_fee_takes_nothing_from_the_budget() -> None:
    router = FakeRouter(search_response(hit(1), cost=None, decision=None))
    session = FakeSession(asks("a", "b", tokens_in=0, tokens_out=0), says("x"))
    await attempt(session, tool(router), LIMITS)
    assert [left for _, left in router.asked] == [0.36, 0.36]


async def test_with_the_budget_used_the_model_is_told_to_answer() -> None:
    router = FakeRouter(search_response(hit(1), cost=0.4))
    session = FakeSession(
        asks("first", tokens_in=0, tokens_out=0), asks("second", tokens_in=0, tokens_out=0), says("Answer.")
    )
    made = await attempt(session, tool(router), LIMITS)
    assert len(router.asked) == 1 and len(made.calls) == 1
    assert session.given[2] is not None and session.given[2][0].text == BUDGET_USED


async def test_past_the_call_limit_the_model_is_told_to_answer() -> None:
    limits = Limits(budget_usd=10.0, price_in_per_m=0.0, price_out_per_m=0.0, max_calls=3, max_turns=14)
    session = FakeSession(asks("a", "b"), asks("c", "d"), says("Answer."))
    made = await attempt(session, tool(limits=limits), limits)
    assert [call.request for call in made.calls] == ["a", "b", "c"]
    assert session.given[2] is not None and [result.text for result in session.given[2]][1] == CALL_LIMIT


async def test_the_turn_limit_ends_the_loop_after_running_the_last_calls() -> None:
    """A model that keeps calling stops at the turn limit. The last turn's calls still run (and are paid for), as in
    the run this loop reproduces; the answer is the last turn's text."""
    limits = Limits(budget_usd=10.0, price_in_per_m=0.0, price_out_per_m=0.0, max_calls=10, max_turns=3)
    session = FakeSession(asks("again", text="so far"))
    made = await attempt(session, tool(limits=limits), limits)
    assert len(made.turns) == 3 and len(made.calls) == 3 and made.text == "so far"


async def test_a_failed_call_does_not_end_the_loop() -> None:
    router = FakeRouter(RuntimeError("500"), search_response(hit(1)))
    session = FakeSession(asks("a"), asks("b"), says("Answer."))
    made = await attempt(session, tool(router), LIMITS)
    assert [call.error is None for call in made.calls] == [False, True] and made.text == "Answer."


async def test_a_crash_keeps_the_turns_and_calls_made_before_it() -> None:
    session = FakeSession(asks("a"), RuntimeError("connection reset"))
    made = await attempt(session, tool(), LIMITS)
    assert made.error == "RuntimeError: connection reset" and made.text == ""
    assert [turn.tokens_in for turn in made.turns] == [1000, 0] and len(made.calls) == 1


@pytest.mark.parametrize(
    ("replies", "ok", "attempts", "sleeps"),
    [
        ([says("Paris.")], True, 1, []),
        ([RuntimeError("HTTP 429"), RuntimeError("Overloaded"), RuntimeError("rate limit")], False, 3, [30, 60]),
        ([RuntimeError("429 Too Many Requests"), says("Answer.")], True, 2, [30]),
        ([RuntimeError("invalid api key"), says("never")], False, 1, []),  # any other error is final
        ([says("  "), says("  "), says("never")], False, 2, []),  # an empty answer is tried once more, then stands
    ],
    ids=["ok", "three rate limits", "rate limit then answer", "other error", "empty twice"],
)
async def test_attempts(replies: list[ModelReply | Exception], ok: bool, attempts: int, sleeps: list[int]) -> None:
    waited: list[float] = []

    async def sleep(seconds: float) -> None:
        waited.append(seconds)

    sessions = iter([FakeSession(asks("a"), reply) for reply in replies])
    result = await answer(lambda: next(sessions), tool(), LIMITS, sleep=sleep)
    assert (result.ok, result.attempts, waited, len(result.discarded)) == (ok, attempts, sleeps, attempts - 1)
    assert all(len(tried.calls) == 1 for tried in result.discarded)  # what an attempt spent is kept


async def test_an_attempts_error_is_redacted_then_cut_at_300_characters() -> None:
    """Cutting first could leave half a key, which no longer matches the value to redact."""
    key = "sk-" + "k" * 40
    made = await attempt(
        FakeSession(RuntimeError("e" * 280 + f" key {key}")), tool(), LIMITS, redact=lambda t: t.replace(key, "***")
    )
    assert made.error == "RuntimeError: " + "e" * 280 + " key ***"
    made = await attempt(FakeSession(RuntimeError("e" * 400)), tool(), LIMITS)
    assert made.error == "RuntimeError: " + "e" * 300


def test_the_prompt_and_tool_are_the_pinned_text() -> None:
    """The prompt, the tool's description and its schema are what the published runs used: changing any of them
    changes every answer, so it takes a new loop version and a new pin here."""
    assert prompt.AGENT_PROMPT.format(q="Who?") == (
        "Answer the question. Use your web tool to find current facts. Be specific, give the exact facts asked "
        "for, and cite the URLs you rely on.\n\nQuestion:\nWho?"
    )
    assert prompt.TOOL_NAME == "web" and prompt.TOOL_SCHEMA["required"] == ["request"]
    assert hashlib.sha256(prompt.TOOL_DESCRIPTION.encode()).hexdigest() == prompt.TOOL_DESCRIPTION_SHA256
    assert prompt.prompt_sha256() == prompt.PROMPT_SHA256
    assert (prompt.RESULT_CHARS, prompt.HIT_CHARS, prompt.LOOP_VERSION) == (30_000, 2_500, "6")


async def test_an_answer_records_its_latency_and_net_latency_without_our_own_waits() -> None:
    """A call that waited 5 s in our queue: the answer's net latency leaves those 5 s out."""
    clock = FakeClock(1.0)

    class Queued(WebTool):
        async def call(self, request: str, left_usd: float, calls: list[Call]) -> str:
            text = await super().call(request, left_usd, calls)
            calls[-1].wait_s = 5.0
            clock.now += 5.0
            return text

    session = FakeSession(asks("a"), says("Done."))
    made = await answer(lambda: session, Queued(FakeRouter(), max_calls=10, clock=clock), LIMITS, clock=clock)
    assert made.calls[0].wait_s == 5.0
    assert made.latency_s > 5.0
    assert made.latency_net_s == pytest.approx(made.latency_s - 5.0)
