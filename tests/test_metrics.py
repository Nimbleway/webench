"""Metrics per vendor config."""

import pytest

from tests.fixtures import (
    SCORER,
    agent_config,
    agent_response,
    config_hash,
    model_turn,
    prompt,
    response,
    verdict,
    web_call,
)
from webench.hashing import agent_config_hash
from webench.metrics import AgentConfigResult, VendorConfigResult, agent_config_result, vendor_config_result
from webench.models import Prompt, Response, Verdict
from webench.rules import counted_verdicts, final_responses

CFG = "exa.research@high"


def result(prompts: list[Prompt], responses: list[Response], verdicts: list[Verdict]) -> VendorConfigResult:
    finals = final_responses(responses)
    return vendor_config_result(
        prompts, finals, verdicts=counted_verdicts(verdicts, finals, SCORER), vendor_config_hash=config_hash(CFG)
    )


def test_only_pending_counts_as_not_run() -> None:
    ok = response("q2")
    r = result([prompt("q1"), prompt("q2")], [response("q1", status="pending"), ok], [verdict(ok)])
    assert (r.n_asked, r.n_answered) == (1, 1)


def test_headline_quality_counts_vendor_errors_as_zero() -> None:
    a, b = response("q1"), response("q2")
    r = result(
        [prompt("q1"), prompt("q2"), prompt("q3")],
        [a, b, response("q3", status="vendor_error")],
        [verdict(a, coverage=8.0), verdict(b, coverage=6.0)],
    )
    assert r.quality is not None and r.quality.mean == pytest.approx(0.4667, abs=1e-4)
    assert r.quality_scored is not None and r.quality_scored.mean == pytest.approx(0.7)
    assert (r.n_asked, r.n_answered, r.n_vendor_error) == (3, 2, 1)


def test_our_errors_are_left_out_and_dropped() -> None:
    r = result(
        [prompt("q1"), prompt("q2")], [response("q1", status="our_error"), response("q2", status="our_error")], []
    )
    assert r.dropped and r.n_our_error == 2 and r.n_asked == 0
    assert (r.quality, r.quality_scored, r.coverage, r.success_rate, r.latency, r.cost_per_query_usd) == (
        None,
        None,
        None,
        None,
        None,
        None,
    )


def test_unscored_answers_dont_count_as_failures() -> None:
    a, b = response("q1"), response("q2")
    r = result([prompt("q1"), prompt("q2")], [a, b], [verdict(a, coverage=8.0)])
    assert r.n_unscored == 1 and r.n_answered == 2
    assert r.quality is not None and r.quality.mean == pytest.approx(0.8)


def test_success_rate_uses_wilson() -> None:
    ids = [f"q{i}" for i in range(10)]
    responses = [response(i) for i in ids[:9]] + [response(ids[9], status="vendor_error")]
    r = result([prompt(i) for i in ids], responses, [verdict(x) for x in responses[:9]])
    assert r.success_rate is not None
    assert (r.success_rate.mean, r.success_rate.low, r.success_rate.high) == (0.9, 0.5958, 0.9821)


def test_latency_is_the_vendor_step_only() -> None:
    cfg = "exa.search@high"
    a = response("q1", cfg, vendor_s=1.0, writer_s=5.0)
    b = response("q2", cfg, vendor_s=3.0, writer_s=5.0)
    finals = final_responses([a, b])
    r = vendor_config_result(
        [prompt("q1", "search"), prompt("q2", "search")],
        finals,
        verdicts=counted_verdicts([], finals, SCORER),
        vendor_config_hash=config_hash(cfg),
    )
    assert r.latency is not None and (r.latency.p50_s, r.latency.p95_s) == (2.0, 3.0)
    assert r.answer_writer_latency is not None and (r.answer_writer_latency.p50_s, r.answer_writer_latency.p95_s) == (
        5.0,
        5.0,
    )


def test_cost_source_mixed() -> None:
    a = response("q1", cost=0.01, cost_source="reported")
    b = response("q2", cost=0.03, cost_source="estimated")
    r = result([prompt("q1"), prompt("q2")], [a, b], [])
    assert r.cost_per_query_usd == pytest.approx(0.02) and r.cost_source == "mixed"


def test_only_test_split_is_reported() -> None:
    a, b = response("q1"), response("q2")
    r = result([prompt("q1", split="pick"), prompt("q2")], [a, b], [verdict(a, coverage=2.0), verdict(b, coverage=8.0)])
    assert r.n_asked == 1
    assert r.quality is not None and r.quality.mean == pytest.approx(0.8)


AGENT = agent_config()


def agent_result(prompts: list[Prompt], responses: list[Response], verdicts: list[Verdict]) -> AgentConfigResult:
    finals = final_responses(responses)
    return agent_config_result(
        prompts,
        finals,
        verdicts=counted_verdicts(verdicts, finals, SCORER),
        config=AGENT,
        config_hash=agent_config_hash(AGENT),
    )


def test_agent_costs_split_model_and_web_over_asked_questions_failed_ones_included() -> None:
    """A failed answer's steps still cost: the money was spent. Our own errors are left out: no one's to count."""
    a = agent_response("q1", AGENT, steps=[model_turn(0.01), web_call(cost=0.04), model_turn(0.03)])
    b = agent_response(
        "q2", AGENT, steps=[model_turn(0.02), web_call(cost=0.02), web_call(cost=0.06)], status="vendor_error"
    )
    ours = agent_response("q3", AGENT, steps=[model_turn(0.5)], status="our_error")
    r = agent_result([prompt("q1"), prompt("q2"), prompt("q3")], [a, b, ours], [])
    assert (r.n_asked, r.n_answered, r.n_vendor_error, r.n_our_error) == (2, 1, 1, 1)
    assert (r.model_cost_per_question_usd, r.web_cost_per_question_usd, r.cost_per_question_usd) == pytest.approx(
        (0.03, 0.06, 0.09)
    )
    assert (r.web_spend_of_budget, r.calls_per_question) == pytest.approx((0.06 / 0.36, 1.5))


def test_answers_that_reached_a_limit_are_counted_once_each_and_per_limit() -> None:
    config = AGENT.model_copy(update={"max_calls": 2, "max_turns": 3, "budget_usd": 1.0})
    under = agent_response("q1", AGENT, steps=[model_turn(0.5), web_call(cost=0.4)])
    calls = agent_response("q2", AGENT, steps=[model_turn(0.1), web_call(cost=0.5), web_call(cost=0.5)])
    turns = agent_response("q3", AGENT, steps=[model_turn(0.1)] * 3)
    r = agent_config_result(
        [prompt("q1"), prompt("q2"), prompt("q3")],
        final_responses([under, calls, turns]),
        verdicts={},
        config=config,
        config_hash=agent_config_hash(AGENT),
    )
    assert (r.n_stopped, r.stopped) == (2, {"budget": 1, "calls": 1, "turns": 1})


def test_agent_latency_is_per_answer() -> None:
    fast = agent_response("q1", AGENT, steps=[model_turn(latency_s=1.0), web_call(latency_s=2.0)])
    slow = agent_response("q2", AGENT, steps=[model_turn(latency_s=4.0), web_call(latency_s=5.0)])
    slowest = agent_response("q3", AGENT, steps=[model_turn(latency_s=20.0)])
    r = agent_result([prompt("q1"), prompt("q2"), prompt("q3")], [fast, slow, slowest], [])
    assert r.latency is not None and (r.latency.p50_s, r.latency.p95_s) == (9.0, 20.0)


def test_agent_net_latency_leaves_out_each_calls_wait_in_our_own_queue() -> None:
    queued = agent_response("q1", AGENT, steps=[model_turn(latency_s=1.0), web_call(latency_s=7.0, wait_s=5.0)])
    r = agent_result([prompt("q1")], [queued], [])
    assert r.latency is not None and r.latency.p50_s == 8.0
    assert r.latency_net is not None and r.latency_net.p50_s == 3.0


def test_agent_methods_and_routers_count_successful_calls() -> None:
    steps = [
        model_turn(),
        web_call("search", router="data-driven 0.1.3"),
        web_call("search", router="data-driven 0.1.3"),
        web_call("extract", router="data-driven 0.1.3"),
        web_call(None, router=None, served_by=None),
        web_call("extract", error="ExtractFailedError: 404"),
    ]
    r = agent_result([prompt("q1")], [agent_response("q1", AGENT, steps=steps)], [])
    assert r.methods == {"search": 0.5, "extract": 0.25, "unknown": 0.25}
    assert r.routers == {"data-driven 0.1.3": 3, "unknown": 1}
    assert r.failed_call_share == pytest.approx(0.2)


def test_agent_quality_counts_unanswered_as_zero() -> None:
    ok = agent_response("q1", AGENT)
    unscored = agent_response("q3", AGENT)
    responses = [ok, agent_response("q2", AGENT, status="vendor_error"), unscored]
    r = agent_result([prompt("q1"), prompt("q2"), prompt("q3")], responses, [verdict(ok, coverage=8.0)])
    assert r.quality is not None and r.quality.mean == pytest.approx(0.4)
    assert r.quality_scored is not None and r.quality_scored.mean == pytest.approx(0.8)
    assert r.n_unscored == 1


def test_agent_result_with_no_answer_or_no_priced_step_has_no_numbers() -> None:
    r = agent_result([prompt("q1")], [], [])
    assert (r.agent_config, r.n_asked, r.quality, r.quality_scored, r.latency) == (AGENT.name, 0, None, None, None)
    assert (r.cost_per_question_usd, r.web_cost_per_question_usd, r.model_cost_per_question_usd) == (None, None, None)
    assert (r.web_spend_of_budget, r.calls_per_question, r.failed_call_share, r.methods, r.routers) == (
        None,
        None,
        None,
        {},
        {},
    )
    unpriced = agent_result(
        [prompt("q1")], [agent_response("q1", AGENT, steps=[model_turn(None), web_call(cost=None)])], []
    )
    assert (unpriced.cost_per_question_usd, unpriced.web_spend_of_budget, unpriced.calls_per_question) == (
        None,
        None,
        1.0,
    )
