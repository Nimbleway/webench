"""Prompt caching: where ``converse`` marks a request, what each client sends for the marks, and the cache tokens each
client meters."""

from __future__ import annotations

from typing import Any

import litellm
import pytest

from fakes import (
    BedrockClientError,
    FakeLiteLLM,
    FakeRuntime,
    fake_bedrock,
    model_response,
    refusing,
    text_reply,
)
from web_evals.clients.models import calls as model_calls
from web_evals.clients.models.base import ProviderCallError
from web_evals.clients.models.bedrock_client import BedrockClient, fold_converse_stream
from web_evals.clients.models.catalog import reads_cache_marks
from web_evals.clients.models.litellm_client import LiteLLMClient, to_chat_request, to_converse_response
from web_evals.clients.models.shapes import CACHE_POINT, with_cache_points, without_cache_points
from web_evals.clients.models.usage import llm_usage_meter
from web_evals.clients.models.valar_client import to_messages_request
from web_evals.errors import ModelCallError

pytestmark = pytest.mark.usefixtures("no_backoff")

CLAUDE = "global.anthropic.claude-sonnet-4-6"
EPHEMERAL = {"type": "ephemeral"}
TOOLS = [{"toolSpec": {"name": "search", "description": "Search.", "inputSchema": {"json": {"type": "object"}}}}]
HISTORY = [
    {"role": "user", "content": [{"text": "check it"}]},
    {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "search", "input": {"q": "x"}}}]},
    {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "content": [{"text": "found"}]}}]},
]


def _marked(*, system: bool = True) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"modelId": CLAUDE, "messages": HISTORY, "inferenceConfig": {"maxTokens": 100}}
    kwargs["toolConfig"] = {"tools": TOOLS}
    if system:
        kwargs["system"] = [{"text": "rules"}]
    return with_cache_points(kwargs)


# --- the rule ---------------------------------------------------------------------------------------------------


def test_a_tool_loop_turn_is_marked_after_the_system_prompt_and_the_latest_message() -> None:
    client = fake_bedrock([text_reply("done")])
    messages = [dict(m) for m in HISTORY]
    model_calls.converse(messages, client=client, model_id=CLAUDE, system="rules", tools=TOOLS)
    sent = client.runtime.calls[0]
    assert sent["system"] == [{"text": "rules"}, CACHE_POINT]
    assert sent["toolConfig"] == {"tools": TOOLS}
    assert [m["content"][-1] == CACHE_POINT for m in sent["messages"]] == [False, False, True]
    assert messages == HISTORY  # the caller's history is not changed


def test_without_a_system_prompt_the_tools_are_marked() -> None:
    assert _marked(system=False)["toolConfig"]["tools"] == [*TOOLS, CACHE_POINT]


def test_a_one_off_call_is_not_marked() -> None:
    """A dimension or a stage is sent once: a mark would only pay for a cache write nothing reads."""
    client = fake_bedrock([text_reply("{}")])
    model_calls.converse([{"role": "user", "content": [{"text": "grade"}]}], client=client, model_id=CLAUDE)
    assert "cachePoint" not in str(client.runtime.calls[0])


def test_every_turn_sends_the_same_settings_so_the_prefix_stays_cached() -> None:
    client = fake_bedrock([text_reply("a"), text_reply("b")])
    for messages in (HISTORY[:1], HISTORY):
        model_calls.converse(messages, client=client, model_id=CLAUDE, system="rules", tools=TOOLS, temperature=None)
    first, second = client.runtime.calls
    assert first["inferenceConfig"] == second["inferenceConfig"]
    assert "temperature" not in first["inferenceConfig"]
    assert (first["system"], first["toolConfig"]) == (second["system"], second["toolConfig"])


def test_unmarking_leaves_the_plain_request() -> None:
    plain = without_cache_points(_marked())
    assert "cachePoint" not in str(plain)
    assert plain["messages"] == HISTORY
    assert plain["toolConfig"] == {"tools": TOOLS}


def test_a_host_that_refuses_the_marks_gets_the_call_again_without_them() -> None:
    # As GLM on Bedrock: no cache point after a tool result, and its error says so.
    client = refusing("cachePoint", "Cache point cannot be inserted after the preceding content block for this model.")
    for _ in range(2):
        model_calls.converse(HISTORY, client=client, model_id=CLAUDE, system="rules", tools=TOOLS, retries=1)
    # Refused once, sent again unmarked; that model's later calls on this client go unmarked from the start.
    assert ["cachePoint" in str(request) for _, request in client.calls] == [True, False, False]
    assert client.refused_cache_points == {CLAUDE}


def test_a_refusal_for_anything_else_is_not_sent_again() -> None:
    client = refusing("cachePoint", "Input is too long for requested model.")
    with pytest.raises(ModelCallError) as err:
        model_calls.converse(HISTORY, client=client, model_id=CLAUDE, system="rules", tools=TOOLS)
    assert err.value.error_type == "provider_rejected"
    assert len(client.calls) == 1


# --- Bedrock ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "marked"),
    [
        (CLAUDE, True),
        ("us.anthropic.claude-haiku-4-5-20251001-v1:0", True),
        ("meta.llama3-8b-instruct-v1:0", False),  # no prompt caching on Bedrock
        ("some.unlisted-model-v1:0", False),  # unknown: never risk a refused call
    ],
)
def test_bedrock_passes_the_marks_only_to_a_model_that_caches(model: str, marked: bool) -> None:
    client = fake_bedrock([text_reply("ok")])
    model_calls.converse(HISTORY, client=client, model_id=f"bedrock:{model}", system="rules", tools=TOOLS)
    assert ("cachePoint" in str(client.runtime.calls[0])) is marked


def test_bedrock_meters_its_cache_tokens() -> None:
    usage = {"inputTokens": 6, "outputTokens": 16, "cacheReadInputTokens": 11002, "cacheWriteInputTokens": 69}
    events = [{"messageStop": {"stopReason": "end_turn"}}, {"metadata": {"usage": usage}}]
    with llm_usage_meter() as meter:
        model_calls.record_usage(CLAUDE, fold_converse_stream(events).usage)
    assert (meter.records()[0].cache_read_tokens, meter.records()[0].cache_write_tokens) == (11002, 69)


def test_a_bedrock_refusal_is_classified_as_this_requests() -> None:
    with pytest.raises(ProviderCallError) as err:
        BedrockClient(FakeRuntime([BedrockClientError("ValidationException")])).converse(_marked())
    assert err.value.error_type == "provider_rejected"


# --- Valar ------------------------------------------------------------------------------------------------------


def test_valar_puts_cache_control_on_the_block_before_each_mark() -> None:
    body = to_messages_request(**_marked())
    assert body["system"] == [{"type": "text", "text": "rules", "cache_control": EPHEMERAL}]
    assert "cache_control" not in str(body["tools"])
    *earlier, latest = body["messages"]
    assert latest["content"][-1]["type"] == "tool_result"
    assert latest["content"][-1]["cache_control"] == EPHEMERAL
    assert "cache_control" not in str(earlier)


def test_valar_marks_the_last_tool_without_a_system_prompt() -> None:
    body = to_messages_request(**_marked(system=False))
    assert body["tools"][-1]["cache_control"] == EPHEMERAL


def test_an_unmarked_valar_request_is_unchanged() -> None:
    body = to_messages_request(**without_cache_points(_marked()))
    assert body["system"] == "rules"
    assert "cache_control" not in str(body)


# --- LiteLLM ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "marked"),
    [
        ("anthropic/claude-sonnet-4-5", True),
        (f"bedrock/{CLAUDE}", True),
        ("openrouter/anthropic/claude-sonnet-4.5", True),
        ("gpt-4.1", False),  # OpenAI caches a repeated prefix on its own
        ("gemini/gemini-2.5-flash", False),  # Gemini's context caching is a separate, billed resource
        ("openrouter/some-org/unlisted-model", False),
    ],
)
def test_litellm_marks_only_where_the_provider_reads_them(model: str, marked: bool) -> None:
    assert reads_cache_marks(model) is marked


def test_litellm_puts_cache_control_on_the_system_message_and_the_last_chat_message() -> None:
    body = to_chat_request(**{**_marked(), "modelId": f"bedrock/{CLAUDE}"})
    system, *rest = body["messages"]
    assert system == {"role": "system", "content": [{"type": "text", "text": "rules", "cache_control": EPHEMERAL}]}
    assert rest[-1]["role"] == "tool"
    assert rest[-1]["content"] == [{"type": "text", "text": "found", "cache_control": EPHEMERAL}]
    assert "cache_control" not in str(rest[:-1])
    assert "cache_control" not in str(body["tools"])
    assert "cache_control" in str(to_chat_request(**{**_marked(system=False), "modelId": "x"})["tools"][-1])


def test_litellm_sends_no_marks_to_a_model_that_does_not_read_them(fake_litellm: FakeLiteLLM) -> None:
    fake_litellm.reply = lambda body: model_response("ok")
    for model in ("litellm:gpt-4.1", f"litellm:bedrock/{CLAUDE}"):
        model_calls.converse(HISTORY, client=LiteLLMClient(), model_id=model, system="rules", tools=TOOLS)
    assert ["cache_control" in str(body) for body in fake_litellm.bodies] == [False, True]


def test_litellm_meters_cache_tokens_apart_from_the_uncached_input() -> None:
    """LiteLLM's prompt_tokens counts cached tokens too; the usage every client reports keeps them apart."""
    response = litellm.ModelResponse(
        choices=[{"finish_reason": "stop", "message": {"content": "ok"}}],
        usage=litellm.Usage(
            prompt_tokens=11077,
            completion_tokens=16,
            total_tokens=11093,
            prompt_tokens_details={"cached_tokens": 11002},
            cache_creation_input_tokens=69,
        ),
    )
    usage = to_converse_response(response).usage
    assert (usage.input_tokens, usage.cache_read_tokens, usage.cache_write_tokens) == (6, 11002, 69)
