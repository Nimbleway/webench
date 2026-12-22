"""An answer line from the worker, as the responses it is stored as."""

import json

from tests.fixtures import T0, agent_config
from webench.agent.loop import Attempt, Call, Turn
from webench.agent.wire import AnswerLine, parse_reply
from webench.hashing import agent_config_hash
from webench.models import Response
from webench.rules import final_responses
from webench.validation.records import EMPTY_ANSWER, lost_response, responses_of

CONFIG = agent_config()
TURN = Turn(latency_s=2.1, tokens_in=812, tokens_out=140, cost_usd=0.003)
CALL = Call("the price of a PS5", 1.4, "search", "search:parallel", "data-driven 0.1.3", "why", 0.005, "reported")
ANSWER = AnswerLine("q1", True, "It costs $499.", None, 1, [TURN, TURN], [CALL])


def stored(answer: AnswerLine) -> list[Response]:
    redact = lambda text: text.replace("sk-secret", "***")  # noqa: E731
    return responses_of(answer, CONFIG, agent_config_hash(CONFIG), started_at=T0, redact=redact)


def test_an_answer_is_one_ok_response_with_its_turns_then_its_calls() -> None:
    (response,) = stored(ANSWER)
    assert (response.status, response.text, response.attempts, response.started_at) == ("ok", ANSWER.text, 1, T0)
    assert (response.vendor_config, response.vendor_config_hash) == (CONFIG.name, agent_config_hash(CONFIG))
    turn, _, call = response.steps
    assert (turn.kind, turn.model, turn.tokens_in, turn.cost_usd, turn.cost_source) == (
        "model_turn", "claude-sonnet-5-5", 812, 0.003, "estimated",
    )  # fmt: skip
    assert (call.kind, call.request, call.served_by, call.router, call.reason) == (
        "web_call", CALL.request, CALL.served_by, CALL.router, "why",
    )  # fmt: skip
    assert (call.cost_usd, call.cost_source) == (0.005, "reported")


def test_a_fee_that_isnt_known_is_no_cost() -> None:
    unknown = Call("r", fee_usd=None, fee_source=None)
    call = stored(AnswerLine("q1", True, "x", calls=[unknown]))[0].steps[-1]
    assert (call.cost_usd, call.cost_source) == (None, None)


def test_a_failed_answer_is_a_vendor_error_that_keeps_its_steps_with_errors_redacted() -> None:
    failed_call = Call("r", error="AuthError: sk-secret")
    (response,) = stored(AnswerLine("q1", False, "", "RuntimeError: key sk-secret refused", 3, [TURN], [failed_call]))
    assert (response.status, response.text, response.attempts) == ("vendor_error", None, 3)
    assert response.error == "RuntimeError: key *** refused" and response.steps[-1].error == "AuthError: ***"
    (empty,) = stored(AnswerLine("q1", False, "  "))
    assert (empty.error, empty.steps) == (EMPTY_ANSWER, [])


def test_discarded_attempts_are_stored_before_the_answer_that_counts() -> None:
    discarded = Attempt(error="RuntimeError: HTTP 429", turns=[TURN], calls=[CALL])
    first, final = stored(AnswerLine("q1", True, "x", None, 2, [TURN], [], [discarded]))
    assert (first.status, first.error, first.attempts, len(first.steps)) == ("vendor_error", discarded.error, 1, 2)
    assert (final.status, final.attempts) == ("ok", 2)
    assert final_responses([first, final])[("q1", agent_config_hash(CONFIG))] is final


def test_an_answer_that_never_came_is_our_error() -> None:
    response = lost_response("q1", CONFIG, agent_config_hash(CONFIG), "no answer within 1800 s", started_at=T0)
    assert (response.status, response.error, response.steps) == ("our_error", "no answer within 1800 s", [])


def test_a_webrouter_call_keeps_its_wait_and_its_model_turn_has_no_native_count() -> None:
    call = Call("r", latency_s=7.0, wait_s=5.0)
    model_turn, web_call = stored(AnswerLine("q1", True, "x", turns=[TURN], calls=[call]))[0].steps
    assert (model_turn.web_searches, web_call.wait_s) == (None, 5.0)


def test_native_search_count_keeps_zero_distinct_from_a_historical_omission() -> None:
    config = agent_config(side=None, arm="native", webrouter=None, router=None, release=None)
    sent = json.loads(AnswerLine("q1", True, "x", turns=[TURN, TURN, TURN]).to_line())
    sent["turns"][0]["searches"] = 0
    sent["turns"][1]["searches"] = 3
    del sent["turns"][2]["searches"]
    answer = parse_reply(json.dumps(sent))
    assert isinstance(answer, AnswerLine)
    (response,) = responses_of(answer, config, agent_config_hash(config), started_at=T0, redact=str)
    assert [step.web_searches for step in response.steps] == [0, 3, None]
