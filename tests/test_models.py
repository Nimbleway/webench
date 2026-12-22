"""The record schemas."""

import pytest
from pydantic import ValidationError

from tests.fixtures import T0, agent_config, response
from webench.models import AgentConfig, Prompt, Response, Step


def test_prompt_reads_the_data_files_columns_and_keeps_extra_fields() -> None:
    p = Prompt.model_validate({"id": "q1", "tool": "search", "query": "who?", "split": "pick", "lever": "x"})
    assert (p.vertical, p.text, p.split) == ("search", "who?", "pick")
    assert p.model_extra == {"lever": "x"}


def test_records_are_frozen() -> None:
    r = response("q1")
    with pytest.raises(ValidationError):
        r.status = "vendor_error"  # type: ignore[misc]


def test_an_unknown_schema_version_is_rejected() -> None:
    data = response("q1").model_dump()
    data["schema_version"] = 2
    with pytest.raises(ValidationError):
        Response.model_validate(data)


def test_ok_needs_text_and_failures_need_an_error() -> None:
    base = {"response_id": "r", "prompt_id": "q", "vendor_config": "c", "vendor_config_hash": "h", "started_at": T0}
    with pytest.raises(ValidationError, match="non-blank text"):
        Response(**base, status="ok", attempts=1, text="  ")
    with pytest.raises(ValidationError, match="non-blank text"):
        Response(**base, status="vendor_error", attempts=1, text="x", error="e")
    with pytest.raises(ValidationError, match="needs its error"):
        Response(**base, status="our_error", attempts=1)
    assert Response(**base, status="pending", attempts=1).text is None


def test_steps_reject_negative_latency_and_cost() -> None:
    with pytest.raises(ValidationError):
        Step(kind="vendor", latency_s=-1)
    with pytest.raises(ValidationError):
        Step(kind="vendor", latency_s=1, cost_usd=-0.01)


def test_unknown_fields_are_rejected_on_our_records() -> None:
    with pytest.raises(ValidationError):
        Step(kind="vendor", latency_s=1, surprise=True)  # type: ignore[call-arg]


def test_legacy_answer_writer_error_kind_reads_as_failed_step() -> None:
    """Records written before ``failed_step`` marked an answer-writer failure as ``answer_writer.<kind>``."""
    legacy = response("q1", status="our_error").model_dump() | {"error_kind": "answer_writer.auth"}
    read = Response.model_validate(legacy)
    assert (read.failed_step, read.error_kind) == ("answer_writer", "auth")


WEB_CALL_FIELDS = {
    "request": "the price of a PS5",
    "method": "search",
    "served_by": "search:parallel",
    "router": "data-driven 0.2.0",
    "reason": "data-driven 0.2.0: search ranked first",
    "error": "ExtractFailedError: 404",
}


def test_web_call_step_keeps_its_fields() -> None:
    step = Step(kind="web_call", latency_s=1.4, cost_usd=0.005, cost_source="reported", **WEB_CALL_FIELDS)
    assert step.model_dump(include=set(WEB_CALL_FIELDS)) == WEB_CALL_FIELDS


@pytest.mark.parametrize("kind", ["vendor", "answer_writer", "model_turn"])
@pytest.mark.parametrize("field", sorted(WEB_CALL_FIELDS))
def test_web_call_fields_are_refused_on_other_steps(kind: str, field: str) -> None:
    with pytest.raises(ValidationError, match="only a web_call step"):
        Step.model_validate({"kind": kind, "latency_s": 1.0, field: WEB_CALL_FIELDS[field]})


def test_steps_without_the_new_fields_still_load() -> None:
    """A web call WebRouter gave no decision for, and a step written before agent runs existed."""
    assert Step(kind="web_call", latency_s=0.2).method is None
    stored = {"kind": "vendor", "latency_s": 1.0, "cost_usd": 0.01, "cost_source": "reported", "request_id": None}
    assert Step.model_validate({**stored, "model": None, "prompt_sha256": None, "tokens_in": None}).kind == "vendor"


def test_agent_config_is_frozen_and_strict() -> None:
    config = agent_config()
    assert (config.name, config.max_calls, config.max_turns) == ("claude-sonnet-5-5@base", 10, 14)
    with pytest.raises(ValidationError):
        config.model = "gpt-6.1-sol"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        AgentConfig.model_validate({**config.model_dump(), "temperature": 0})
    with pytest.raises(ValidationError):
        AgentConfig.model_validate({**config.model_dump(), "side": "other"})
    with pytest.raises(ValidationError):
        AgentConfig.model_validate({**config.model_dump(), "budget_usd": 0})
