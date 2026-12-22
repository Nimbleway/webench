"""The worker protocol: each record writes its own line and is parsed back the same."""

import json

import pytest

from webench.agent.loop import Attempt, Call, Turn
from webench.agent.wire import AnswerLine, BadReply, Hello, Job, NotAJob, parse_reply

JOB = Job("q1", "Who?", "claude-sonnet-5-5", 0.36, 2.0, 10.0, max_calls=10, max_turns=14)
TURN = Turn(latency_s=2.1, tokens_in=812, tokens_out=140, cost_usd=0.003)
CALL = Call(request="a", latency_s=1.4, method="search", served_by="search:exa", fee_usd=0.005, fee_source="reported")


def test_a_job_is_parsed_back_from_its_line() -> None:
    assert Job.parse(JOB.to_line()) == JOB


def test_a_job_line_missing_a_field_is_not_a_job_and_keeps_its_prompt_id() -> None:
    sent = json.loads(JOB.to_line())
    del sent["max_turns"]
    with pytest.raises(NotAJob, match="max_turns") as raised:
        Job.parse(json.dumps(sent))
    assert raised.value.prompt_id == "q1"


def test_a_hello_is_parsed_back_from_its_line() -> None:
    hello = Hello(webrouter="0.18.0", router="data-driven")
    assert parse_reply(hello.to_line()) == hello


def test_an_answer_is_parsed_back_with_its_turns_calls_and_discarded_attempts() -> None:
    discarded = Attempt(text="", error="RuntimeError: HTTP 429", turns=[TURN], calls=[CALL])
    answer = AnswerLine("q1", True, "Paris.", None, 2, [TURN, TURN], [CALL], [discarded])
    assert parse_reply(answer.to_line()) == answer


def test_a_failed_job_is_an_answer_with_nothing_spent() -> None:
    assert parse_reply(AnswerLine.failed("q1", "RuntimeError: no client").to_line()) == AnswerLine(
        "q1", False, "", "RuntimeError: no client", 1, [], [], []
    )


@pytest.mark.parametrize("line", ["not json", "[1, 2]", '"text"'])
def test_a_line_that_isnt_a_json_object_is_skipped(line: str) -> None:
    assert parse_reply(line) is None


@pytest.mark.parametrize(
    "sent",
    [
        {"prompt_id": "q1", "ok": True},  # an ok answer with no text
        {"ok": False},  # no prompt id
        {"hello": {"webrouter": "0.18.0"}},  # a hello missing fields
        {"prompt_id": "q1", "ok": False, "turns": [{"latency_s": 1.0, "stop": "end_turn"}]},
    ],
)
def test_an_object_that_is_neither_a_hello_nor_an_answer_is_a_bad_reply(sent: dict[str, object]) -> None:
    with pytest.raises(BadReply):
        parse_reply(json.dumps(sent))


def test_a_job_names_its_arm_and_the_prompt_is_that_arms() -> None:
    native = Job("q1", "Who?", "gpt-6.1-sol", 0.1, 2.0, 10.0, 10, 14, arm="native", search_fee_usd=0.01)
    assert Job.parse(native.to_line()) == native
    assert native.prompt().startswith("Answer the question. Use your web search tool")
    assert native.limits().search_fee_usd == 0.01


def test_a_job_line_from_before_arms_is_the_webrouter_arm() -> None:
    sent = json.loads(JOB.to_line())
    del sent["arm"], sent["search_fee_usd"]
    assert Job.parse(json.dumps(sent)).arm == "webrouter"


def test_an_answer_keeps_its_latency_net_latency_searches_and_waits() -> None:
    turn = Turn(latency_s=3.0, tokens_in=1, tokens_out=1, cost_usd=0.02, searches=2)
    call = Call(request="a", latency_s=7.0, wait_s=5.0)
    answer = AnswerLine("q1", True, "x", None, 1, [turn], [call], latency_s=10.0, latency_net_s=5.0)
    assert parse_reply(answer.to_line()) == answer
