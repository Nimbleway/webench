"""One finished agent CLI run turned into the answer line the run folder stores."""

import math
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import T0, agent_config, agent_response
from tests.harness_fakes import codex_stream, init_event, json_lines, noisy_lines, process_result, result_event
from webench.agent.loop import Call, Turn
from webench.agent.wire import AnswerLine
from webench.harness.answer import FINAL_ERRORS, ProcessResult, answer_line
from webench.harness.calls import CallRecord
from webench.harness.events import parse_claude_code, parse_codex
from webench.harness.plan import redo
from webench.harness.settings import ModelPrices, load_harness_settings
from webench.hashing import agent_config_hash
from webench.validation.records import responses_of

ROOT = Path(__file__).resolve().parents[1]


def assistant(*content: Any) -> dict[str, Any]:
    return {"type": "assistant", "message": {"role": "assistant", "content": list(content)}}


def tool_use(use_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": use_id, "name": name, "input": arguments}


def tool_result(use_id: str, content: Any) -> dict[str, Any]:
    block = {"type": "tool_result", "tool_use_id": use_id, "content": content}
    return {"type": "user", "message": {"role": "user", "content": [block]}}


def codex_lines(answer: str, tokens_in: int, cached: int, tokens_out: int, *items: dict[str, Any]) -> tuple[str, ...]:
    return noisy_lines(
        {"type": "thread.started", "thread_id": "t-1"},
        {"type": "turn.started"},
        *({"type": "item.completed", "item": item} for item in items),
        {"type": "item.completed", "item": {"id": "m", "type": "agent_message", "text": answer}},
        {
            "type": "turn.completed",
            "usage": {"input_tokens": tokens_in, "cached_input_tokens": cached, "output_tokens": tokens_out},
        },
    )


def mcp_item(item_id: str, server: str, tool: str) -> dict[str, Any]:
    return {
        "id": item_id,
        "type": "mcp_tool_call",
        "server": server,
        "tool": tool,
        "arguments": {"query": "q"},
        "result": {"content": [{"type": "text", "text": "ok"}]},
        "error": None,
        "status": "completed",
    }


NIMBLE_RECORD = CallRecord(
    tool="nimble_search", args={"query": "capital of France"}, price_usd=0.004, how="list_price", seconds=1.5
)
NIMBLE_CALL = Call(
    request='{"tool": "nimble_search", "arguments": {"query": "capital of France"}}',
    latency_s=1.5,
    method="nimble_search",
    fee_usd=0.004,
    fee_source="estimated",
)


def test_answer_line_gives_a_claude_code_answer_with_its_reported_cost() -> None:
    stream = noisy_lines(init_event(), assistant({"type": "text", "text": "Searching."}), result_event())
    line = answer_line(
        "p-17",
        "claude-code",
        "nimble",
        process_result(stream, seconds=12.5),
        [],
        ModelPrices(price_in_per_m=3.0, price_out_per_m=15.0, budget_usd=1.0, cached_input_share=0.1),
    )
    assert line.prompt_id == "p-17"
    assert line.ok is True
    assert line.text == "Paris is the capital of France [1]."
    assert line.error is None
    assert line.attempts == 1
    assert line.turns == [
        Turn(latency_s=12.5, tokens_in=5420, tokens_out=900, cost_usd=0.1234, cost_source="reported", turns=4)
    ]
    assert line.calls == []
    assert line.latency_s == 12.5
    assert line.latency_net_s == 12.5

    other = noisy_lines(
        init_event(),
        result_event(
            result="Berlin.",
            total_cost_usd=0.5,
            usage={"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 7},
        ),
    )
    other_line = answer_line("p-3", "claude-code", "nimble", process_result(other, seconds=40.25), [], None)
    assert other_line.prompt_id == "p-3"
    assert other_line.ok is True
    assert other_line.text == "Berlin."
    assert other_line.turns == [
        Turn(latency_s=40.25, tokens_in=100, tokens_out=7, cost_usd=0.5, cost_source="reported", turns=4)
    ]
    assert other_line.latency_s == 40.25
    assert other_line.latency_net_s == 40.25


def test_answer_line_prices_codex_tokens_or_leaves_a_login_cost_unknown() -> None:
    stream = codex_lines("Paris.", 2000, 1500, 300)
    priced = answer_line(
        "p-1",
        "codex",
        "webrouter",
        process_result(stream, seconds=9.0),
        [],
        ModelPrices(price_in_per_m=2.0, price_out_per_m=10.0, budget_usd=1.0, cached_input_share=0.1),
    )
    assert priced.ok is True
    assert priced.text == "Paris."
    assert len(priced.turns) == 1
    assert priced.turns[0].latency_s == 9.0
    assert priced.turns[0].tokens_in == 2000
    assert priced.turns[0].tokens_out == 300
    assert priced.turns[0].cost_usd == pytest.approx(0.0043)

    login = answer_line("p-1", "codex", "webrouter", process_result(stream, seconds=9.0), [], None)
    assert login.ok is True
    assert len(login.turns) == 1
    assert login.turns[0].tokens_in == 2000
    assert login.turns[0].tokens_out == 300
    assert login.turns[0].cost_usd is None

    other = codex_lines("Rome.", 10000, 4000, 1000)
    other_line = answer_line(
        "p-2",
        "codex",
        "webrouter",
        process_result(other, seconds=3.0),
        [],
        ModelPrices(price_in_per_m=1.25, price_out_per_m=10.0, budget_usd=1.0, cached_input_share=0.1),
    )
    assert other_line.text == "Rome."
    assert other_line.turns[0].tokens_in == 10000
    assert other_line.turns[0].tokens_out == 1000
    assert other_line.turns[0].cost_usd == pytest.approx(0.018)


def test_answer_line_turns_proxy_records_into_web_calls() -> None:
    records = [
        CallRecord(
            tool="web_run",
            args={"task": "who won", "depth": 2},
            price_usd=0.012,
            how="cost_usd",
            provider="exa",
            method="search",
            mode="fast",
            attempts=[{"provider": "parallel"}, {"provider": "exa"}],
            seconds=3.25,
            result_chars=800,
            markup_chars=40,
        ),
        NIMBLE_RECORD.model_copy(update={"provider": "nimble"}),
        CallRecord(
            tool="nimble_extract",
            args={"url": "https://a.example"},
            refused=True,
            would_cost_usd=0.5,
            how="list_price",
            seconds=0.01,
        ),
        CallRecord(tool="nimble_agents_delete", args={}, error="not offered: nimble_agents_delete", seconds=0.0),
        CallRecord(
            tool="nimble_search", args={"query": "x"}, price_usd=0.0, how="list_price", is_error=True, seconds=2.0
        ),
        CallRecord(tool="web_run", args={"task": "y"}, error="upstream raised: boom", is_error=True, seconds=4.0),
    ]
    stream = noisy_lines(init_event(), result_event())
    line = answer_line("p-9", "claude-code", "nimble", process_result(stream), records, None)
    assert line.ok is True
    assert line.calls == [
        Call(
            request='{"tool": "web_run", "arguments": {"task": "who won", "depth": 2}}',
            latency_s=3.25,
            method="search",
            served_by="exa",
            fee_usd=0.012,
            fee_source="reported",
            effort="fast",
            tries=2,
            result_chars=800,
            markup_chars=40,
        ),
        Call(
            request='{"tool": "nimble_search", "arguments": {"query": "capital of France"}}',
            latency_s=1.5,
            method="nimble_search",
            served_by="nimble",
            fee_usd=0.004,
            fee_source="estimated",
        ),
        Call(
            request='{"tool": "nimble_extract", "arguments": {"url": "https://a.example"}}',
            latency_s=0.01,
            method="nimble_extract",
            fee_usd=0.0,
            fee_source="estimated",
            error="refused: over the web budget",
        ),
        Call(
            request='{"tool": "nimble_agents_delete", "arguments": {}}',
            latency_s=0.0,
            method="nimble_agents_delete",
            fee_usd=0.0,
            fee_source="estimated",
            error="not offered: nimble_agents_delete",
        ),
        Call(
            request='{"tool": "nimble_search", "arguments": {"query": "x"}}',
            latency_s=2.0,
            method="nimble_search",
            fee_usd=0.0,
            fee_source="estimated",
            error="tool error",
        ),
        Call(
            request='{"tool": "web_run", "arguments": {"task": "y"}}',
            latency_s=4.0,
            method="web_run",
            fee_usd=0.0,
            fee_source="estimated",
            error="upstream raised: boom",
        ),
    ]


def test_answer_line_fails_a_run_stopped_at_its_time_limit() -> None:
    stream = noisy_lines(
        init_event(),
        assistant(tool_use("u1", "mcp__nimble__nimble_search", {"query": "q"})),
        tool_result("u1", "results"),
        result_event(),
    )
    line = answer_line(
        "p-4", "claude-code", "nimble", process_result(stream, seconds=120.0, timed_out=True), [NIMBLE_RECORD], None
    )
    assert line.ok is False
    assert line.error is not None
    assert line.error.startswith("timeout")
    assert "120" in line.error
    assert line.turns == [
        Turn(latency_s=120.0, tokens_in=5420, tokens_out=900, cost_usd=0.1234, cost_source="reported", turns=4)
    ]
    assert line.calls == [NIMBLE_CALL]
    assert line.latency_s == 120.0

    other = answer_line(
        "p-5",
        "codex",
        "webrouter",
        process_result(codex_lines("Done.", 50, 0, 5), seconds=37.0, timed_out=True),
        [],
        None,
    )
    assert other.ok is False
    assert other.error is not None
    assert other.error.startswith("timeout")
    assert "37" in other.error


def test_a_run_stopped_at_its_time_limit_that_also_broke_isolation_is_recorded_as_an_isolation_break() -> None:
    stream = noisy_lines(
        init_event(), assistant(tool_use("u1", "WebSearch", {"query": "q"})), tool_result("u1", "results")
    )
    line = answer_line(
        "p-4", "claude-code", "nimble", process_result(stream, seconds=120.0, timed_out=True), [NIMBLE_RECORD], None
    )
    assert line.ok is False
    assert line.error is not None
    assert line.error.startswith("isolation: ")
    assert "used the CLI's own WebSearch" in line.error
    assert "stopped at its time limit after 120 seconds" in line.error


@pytest.mark.parametrize("exit_code", [1, -9])
def test_a_codex_run_that_exited_non_zero_after_its_answer_is_a_retryable_failure(exit_code: int) -> None:
    line = answer_line(
        "p-9", "codex", "webrouter", process_result(codex_stream("Lima."), exit_code=exit_code), [], None
    )
    assert line.ok is False
    assert line.text == ""
    assert line.error is not None
    assert str(exit_code) in line.error
    assert "exit" in line.error
    assert not line.error.startswith(FINAL_ERRORS)


def test_a_codex_run_cut_off_after_an_interim_message_is_not_stored_as_its_answer() -> None:
    interim = json_lines(
        {"type": "turn.started"},
        {"type": "item.completed", "item": {"id": "m", "type": "agent_message", "text": "Let me check."}},
    )
    line = answer_line("p-9", "codex", "webrouter", process_result(interim), [], None)
    assert line.ok is False
    assert line.text == ""
    assert line.error == "no turn completed"


def test_answer_line_fails_a_run_that_reached_past_its_server() -> None:
    assert FINAL_ERRORS == ("timeout", "isolation")

    claude = noisy_lines(
        init_event(tools=["mcp__nimble__nimble_search", "WebSearch"]),
        assistant(tool_use("u1", "WebSearch", {"query": "q"})),
        tool_result("u1", "results"),
        result_event(subtype="error_max_turns", is_error=True, result=""),
    )
    line = answer_line("p-6", "claude-code", "nimble", process_result(claude), [NIMBLE_RECORD], None)
    assert line.ok is False
    assert line.error is not None
    assert line.error.startswith("isolation")
    for described in ("used the CLI's own WebSearch", "called WebSearch on no MCP server", "was offered WebSearch"):
        assert described in line.error
    assert line.turns == [
        Turn(latency_s=12.5, tokens_in=5420, tokens_out=900, cost_usd=0.1234, cost_source="reported", turns=4)
    ]
    assert line.calls == [NIMBLE_CALL]

    codex = codex_lines("Paris.", 100, 0, 10, mcp_item("c1", "webrouter", "web_run"), mcp_item("c2", "exa", "search"))
    codex_line = answer_line("p-7", "codex", "webrouter", process_result(codex), [], None)
    assert codex_line.ok is False
    assert codex_line.error is not None
    assert codex_line.error.startswith("isolation")
    assert "called search on exa" in codex_line.error
    assert "web_run" not in codex_line.error

    clean = answer_line(
        "p-8",
        "codex",
        "webrouter",
        process_result(codex_lines("Paris.", 100, 0, 10, mcp_item("c1", "webrouter", "web_run"))),
        [],
        None,
    )
    assert clean.ok is True
    assert clean.error is None


def test_answer_line_fails_a_cli_error_or_empty_answer() -> None:
    errored = noisy_lines(init_event(), result_event(subtype="error_max_turns", is_error=True, result="partial"))
    line = answer_line("p-10", "claude-code", "nimble", process_result(errored), [NIMBLE_RECORD], None)
    assert line.ok is False
    assert line.error == "error_max_turns"
    assert line.turns == [
        Turn(latency_s=12.5, tokens_in=5420, tokens_out=900, cost_usd=0.1234, cost_source="reported", turns=4)
    ]
    assert line.calls == [NIMBLE_CALL]

    failed = noisy_lines(
        {"type": "thread.started", "thread_id": "t-1"},
        {"type": "turn.failed", "error": {"message": "stream disconnected before completion"}},
    )
    codex_line = answer_line("p-11", "codex", "webrouter", process_result(failed), [], None)
    assert codex_line.ok is False
    assert codex_line.error == "stream disconnected before completion"

    blank = noisy_lines(init_event(), result_event(result="  \n\t "))
    blank_line = answer_line("p-12", "claude-code", "nimble", process_result(blank), [], None)
    assert blank_line.ok is False
    assert blank_line.error == "the answer is empty"
    assert blank_line.turns == [
        Turn(latency_s=12.5, tokens_in=5420, tokens_out=900, cost_usd=0.1234, cost_source="reported", turns=4)
    ]

    empty_codex = answer_line("p-13", "codex", "webrouter", process_result(codex_lines("", 10, 0, 1)), [], None)
    assert empty_codex.ok is False
    assert empty_codex.error == "the answer is empty"


PROCESS = ProcessResult(lines=(), timed_out=False, exit_code=0, seconds=3.0)


def job_calls(settled_usd: float) -> list[CallRecord]:
    """A research job priced at $0.10 when it started, then its status call charged ``settled_usd``."""
    start = CallRecord(tool="web_run", args={"query": "q"}, price_usd=0.10, method="research", handle="r1")
    status = CallRecord(
        tool="research_status",
        args={"handle": "r1"},
        price_usd=settled_usd,
        how="job cost_usd less its start price",
        handle="r1",
    )
    return [start, status]


def test_a_job_settled_below_its_start_estimate_stores_no_negative_fee() -> None:
    line = answer_line("q1", "claude-code", "webrouter", PROCESS, job_calls(-0.04), None)
    fees = [call.fee_usd for call in line.calls]
    assert all(fee is not None and fee >= 0 for fee in fees), fees
    assert math.isclose(sum(fee or 0.0 for fee in fees), 0.06)
    start, status = fees
    assert start is not None and math.isclose(start, 0.06)
    assert status == 0.0

    config = agent_config()
    responses_of(line, config, agent_config_hash(config), started_at=T0, redact=lambda text: text)


def test_a_job_settled_above_its_start_estimate_keeps_both_fees() -> None:
    line = answer_line("q1", "claude-code", "webrouter", PROCESS, job_calls(0.03), None)
    assert [call.fee_usd for call in line.calls] == [0.10, 0.03]


PRICES = ModelPrices(price_in_per_m=2.0, price_out_per_m=10.0, budget_usd=1.0, cached_input_share=0.1)


def test_a_run_that_reported_no_usage_has_unknown_model_cost() -> None:
    killed_codex = json_lines(
        {"type": "thread.started", "thread_id": "t-1"},
        {"type": "turn.started"},
        {"type": "item.completed", "item": {"id": "m", "type": "agent_message", "text": "Still looking"}},
    )
    process = ProcessResult(lines=killed_codex, timed_out=True, exit_code=None, seconds=120.0)
    codex_line = answer_line("q1", "codex", "webrouter", process, [], PRICES)
    assert codex_line.ok is False
    assert codex_line.turns[0].cost_usd is None

    killed_claude = json_lines(
        {
            "type": "system",
            "subtype": "init",
            "tools": ["mcp__nimble__nimble_search"],
            "mcp_servers": [{"name": "nimble", "status": "connected"}],
            "claude_code_version": "2.1.341",
        },
        {
            "type": "assistant",
            "message": {"id": "msg_1", "role": "assistant", "content": [{"type": "text", "text": "Let me search."}]},
        },
    )
    process = ProcessResult(lines=killed_claude, timed_out=True, exit_code=None, seconds=120.0)
    claude_line = answer_line("q1", "claude-code", "nimble", process, [], PRICES)
    assert claude_line.ok is False
    assert claude_line.turns[0].cost_usd is None

    answered = ProcessResult(lines=codex_stream("Lima."), timed_out=False, exit_code=0, seconds=7.5)
    priced = answer_line("q1", "codex", "webrouter", answered, [], PRICES)
    assert priced.turns[0].cost_usd == pytest.approx(0.0003)


def test_codex_recovers_from_transient_errors_but_not_from_a_final_failure() -> None:
    message = {"type": "item.completed", "item": {"id": "m", "type": "agent_message", "text": "Lima is the capital."}}
    usage = {"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 0, "output_tokens": 10}}
    recovered = json_lines(
        {"type": "thread.started", "thread_id": "t-1"},
        {"type": "turn.started"},
        {"type": "error", "message": "Reconnecting... 1/5"},
        {"type": "error", "message": "Reconnecting... 2/5"},
        message,
        usage,
    )
    run = parse_codex(recovered)
    assert run.error is None
    assert run.answer == "Lima is the capital."
    line = answer_line(
        "q1",
        "codex",
        "webrouter",
        process_result(recovered, seconds=30.0),
        [],
        ModelPrices(price_in_per_m=2.0, price_out_per_m=10.0, budget_usd=1.0, cached_input_share=0.1),
    )
    assert line.ok is True
    assert line.error is None
    assert line.text == "Lima is the capital."

    failed_after = json_lines(
        {"type": "error", "message": "Reconnecting... 1/5"},
        message,
        usage,
        {"type": "turn.failed", "error": {"message": "stream disconnected before completion"}},
    )
    assert parse_codex(failed_after).error == "stream disconnected before completion"

    gave_up = json_lines(message, usage, {"type": "turn.started"}, {"type": "error", "message": "Reconnecting... 5/5"})
    assert parse_codex(gave_up).error == "Reconnecting... 5/5"


def test_a_failed_mcp_server_is_a_retryable_server_failure_not_an_isolation_break() -> None:
    stream = json_lines(
        {
            "type": "system",
            "subtype": "init",
            "tools": [],
            "mcp_servers": [{"name": "nimble", "status": "failed"}],
            "claude_code_version": "2.1.341",
        },
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": "I could not search the web.",
            "total_cost_usd": 0.01,
            "usage": {"input_tokens": 50, "output_tokens": 10},
        },
    )
    assert parse_claude_code(stream).failed_servers == ["nimble"]
    mixed = json_lines(
        {
            "type": "system",
            "subtype": "init",
            "tools": ["mcp__nimble__nimble_search"],
            "mcp_servers": [{"name": "nimble", "status": "connected"}, {"name": "extra", "status": "pending"}],
        }
    )
    assert parse_claude_code(mixed).failed_servers == ["extra"]

    line = answer_line("q1", "claude-code", "nimble", process_result(stream, seconds=30.0), [], None)
    assert line.ok is False
    assert line.error is not None
    assert line.error.startswith("server failed:")
    assert "nimble" in line.error
    assert not line.error.startswith("isolation")

    config = agent_config()
    response = agent_response("q1", config, status="vendor_error").model_copy(update={"error": line.error})
    assert redo(response, retry_failed=True) is True


def stored_turn_source(line: AnswerLine) -> str | None:
    config = agent_config()
    (response,) = responses_of(line, config, agent_config_hash(config), started_at=T0, redact=lambda text: text)
    (turn,) = [step for step in response.steps if step.kind == "model_turn"]
    return turn.cost_source


def test_a_model_cost_the_cli_reported_is_stored_as_reported_and_one_priced_from_tokens_as_estimated() -> None:
    claude = process_result(noisy_lines(init_event(), result_event()))
    codex = process_result(codex_lines("Paris.", 2000, 1500, 300))

    reported = answer_line("q1", "claude-code", "nimble", claude, [], PRICES)
    estimated = answer_line("q1", "codex", "webrouter", codex, [], PRICES)
    unknown = answer_line("q1", "codex", "webrouter", codex, [], None)

    assert [line.turns[0].cost_source for line in (reported, estimated, unknown)] == ["reported", "estimated", None]
    assert [stored_turn_source(line) for line in (reported, estimated, unknown)] == ["reported", "estimated", None]


def test_cached_input_tokens_are_priced_at_the_models_cached_input_share() -> None:
    codex = process_result(codex_lines("Paris.", 2000, 1500, 300))
    half = PRICES.model_copy(update={"cached_input_share": 0.5})

    line = answer_line("q1", "codex", "webrouter", codex, [], half)

    assert line.turns[0].cost_usd == pytest.approx((500 * 2.0 + 1500 * 2.0 * 0.5 + 300 * 10.0) / 1e6)


def test_every_priced_model_bills_cached_input_at_a_tenth_of_its_input_price() -> None:
    models = load_harness_settings(ROOT / "harness_configs.toml").models

    assert models
    assert {name: prices.cached_input_share for name, prices in models.items()} == dict.fromkeys(models, 0.1)


def test_a_call_starts_when_the_proxy_sent_it_counted_from_the_start_of_the_run() -> None:
    process = process_result(()).model_copy(update={"began": 100.0})
    records = [NIMBLE_RECORD.model_copy(update={"started": started}) for started in (103.5, None)]
    line = answer_line("q1", "claude-code", "nimble", process, records, None)
    assert [call.start_s for call in line.calls] == [3.5, None]
    assert answer_line("q1", "claude-code", "nimble", process_result(()), records, None).calls[0].start_s is None


@pytest.mark.parametrize(
    ("mode", "attempts", "effort"),
    [
        (None, [{"id": "search:jina"}, {"id": "search:exa:fast"}], "fast"),
        (None, [{"id": "search:exa:fast"}, {"id": "search:jina"}], None),
        ("deep", [{"id": "search:exa:fast"}], "deep"),
        (None, None, None),
    ],
)
def test_a_call_with_no_mode_takes_the_answering_attempts(
    mode: str | None, attempts: list[dict[str, str]] | None, effort: str | None
) -> None:
    record = CallRecord(tool="web_run", args={}, price_usd=0.01, method="search", mode=mode, attempts=attempts)
    stream = noisy_lines(init_event(), result_event())
    line = answer_line("p-9", "claude-code", "webrouter", process_result(stream), [record], None)
    assert [made.effort for made in line.calls] == [effort]
