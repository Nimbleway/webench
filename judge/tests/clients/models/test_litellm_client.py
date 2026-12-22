import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

from fakes import FakeLiteLLM, model_response
from web_evals.clients.models import catalog, litellm_client
from web_evals.clients.models.calls import converse
from web_evals.clients.models.litellm_client import (
    LiteLLMClient,
    LiteLLMError,
    _classify,
    to_chat_request,
    to_converse_response,
)
from web_evals.clients.models.payloads import ChatChoice, ChatMessage, ChatReply
from web_evals.clients.models.usage import llm_usage_meter
from web_evals.errors import ModelCallError

MODEL_NAME = "openrouter/z-ai/glm-5"
MODEL = f"litellm:{MODEL_NAME}"


def _request(max_tokens: int, **extra: Any) -> dict[str, Any]:
    return {
        "modelId": MODEL,
        "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        "inferenceConfig": {"maxTokens": max_tokens, "temperature": 0},
        **extra,
    }


def test_the_limit_falls_back_to_max_tokens_when_the_list_has_no_output_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    catalog.output_limit.cache_clear()
    monkeypatch.setattr(catalog.import_litellm(), "get_model_info", lambda model: {"max_tokens": 4_096})
    assert catalog.output_limit("some/model") == 4_096
    catalog.output_limit.cache_clear()


def test_scoring_temperature_and_reasoning_settings_pass_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEB_EVALS_REASONING_EFFORT", "high")
    monkeypatch.setenv("WEB_EVALS_MAX_THINKING_TOKENS", "4000")
    body = to_chat_request(**_request(1024, modelId=MODEL_NAME), thinking=litellm_client._thinking_settings())
    assert body["model"] == MODEL_NAME
    assert body["temperature"] == 0
    assert body["reasoning_effort"] == "high"
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 4000}


def test_a_tool_loop_turns_into_chat_messages() -> None:
    messages = [
        {"role": "user", "content": [{"text": "check it"}]},
        {
            "role": "assistant",
            "content": [
                {"reasoningContent": {"reasoningText": {"text": "hmm", "signature": "sig"}}},
                {"text": "searching"},
                {"toolUse": {"toolUseId": "t1", "name": "search", "input": {"query": "q"}}},
            ],
        },
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "content": [{"text": "rows"}]}}]},
    ]
    spec = {"name": "search", "description": "d", "inputSchema": {"json": {"type": "object"}}}
    tools = {"tools": [{"toolSpec": spec}]}
    body = to_chat_request(
        modelId=MODEL_NAME,
        messages=messages,
        inferenceConfig={"maxTokens": 8000},
        system=[{"text": "be strict"}],
        toolConfig=tools,
    )
    assert body["messages"] == [
        {"role": "system", "content": "be strict"},
        {"role": "user", "content": "check it"},
        {
            "role": "assistant",
            "content": "searching",
            "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "search", "arguments": '{"query": "q"}'}}
            ],
            "thinking_blocks": [{"type": "thinking", "thinking": "hmm", "signature": "sig"}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "rows"},
    ]
    assert "temperature" not in body
    assert body["tools"] == [
        {"type": "function", "function": {"name": "search", "description": "d", "parameters": {"type": "object"}}}
    ]


def test_a_tool_call_reply_turns_into_converse() -> None:
    response = litellm.ModelResponse(
        choices=[
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "search", "arguments": '{"query": "q"}'}}
                    ],
                },
            }
        ],
        usage={"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
    )
    converse = to_converse_response(response)
    assert converse.stop_reason == "tool_use"
    assert converse.message.content == [{"toolUse": {"toolUseId": "c1", "name": "search", "input": {"query": "q"}}}]
    assert converse.usage.input_tokens == 10
    assert converse.usage.output_tokens == 3


def test_a_tool_call_cut_off_at_the_cap_keeps_its_input_undecoded() -> None:
    call = {"id": "c1", "type": "function", "function": {"name": "search", "arguments": '{"query": "ha'}}
    response = litellm.ModelResponse(
        choices=[{"finish_reason": "length", "message": {"role": "assistant", "content": None, "tool_calls": [call]}}],
        usage={"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
    )
    converse = to_converse_response(response)
    assert converse.stop_reason == "max_tokens"
    assert converse.message.content == [{"toolUse": {"toolUseId": "c1", "name": "search", "input": '{"query": "ha'}}]


def test_a_streamed_reply_is_folded_into_one_response() -> None:
    # With usage in the stream, as `include_usage` asks a host for: without it LiteLLM counts tokens itself, with a
    # tokenizer it may download.
    reply = litellm.ModelResponse(
        choices=[{"finish_reason": "stop", "message": {"role": "assistant", "content": '{"score": 7, "text": "ok"}'}}],
        usage={"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
    )
    response = LiteLLMClient(mock_response=reply, api_key="k").converse(_request(1024))
    assert response.message.content == [{"text": '{"score": 7, "text": "ok"}'}]
    assert response.stop_reason == "end_turn"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (10, 6)


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (litellm.RateLimitError("busy", llm_provider="openai", model="x"), "provider_transient"),
        (litellm.Timeout("slow", llm_provider="openai", model="x"), "provider_transient"),
        (litellm.APIConnectionError("down", llm_provider="openai", model="x"), "provider_transient"),
        (litellm.AuthenticationError("no", llm_provider="openai", model="x"), "provider_fatal"),
        (litellm.NotFoundError("no", llm_provider="openai", model="x"), "provider_fatal"),
        (litellm.ContextWindowExceededError("too long", llm_provider="openai", model="x"), "provider_rejected"),
        (litellm.BadRequestError("invalid", llm_provider="openai", model="x"), "provider_rejected"),
    ],
)
def test_errors_are_classified_for_the_shared_retries(error: Exception, kind: str) -> None:
    with pytest.raises(LiteLLMError) as raised:
        LiteLLMClient(mock_response=error, api_key="k").converse(_request(1024))
    assert raised.value.error_type == kind


@pytest.mark.usefixtures("no_backoff")
def test_shared_retries_stop_at_a_fatal_error_and_retry_a_transient_one(fake_litellm: FakeLiteLLM) -> None:
    messages = [{"role": "user", "content": [{"text": "hi"}]}]
    fake_litellm.reply = lambda body: litellm.AuthenticationError("no", llm_provider="openai", model="x")
    with pytest.raises(ModelCallError, match="fatal"):
        converse(messages, client=LiteLLMClient(), model_id=MODEL)
    assert len(fake_litellm.bodies) == 1

    fake_litellm.bodies.clear()
    fake_litellm.reply = lambda body: litellm.RateLimitError("busy", llm_provider="openai", model="x")
    with pytest.raises(ModelCallError, match="after 5 attempts"):
        converse(messages, client=LiteLLMClient(), model_id=MODEL)
    assert len(fake_litellm.bodies) == 5


def test_a_judge_host_and_key_reach_every_call_unless_passed(
    fake_litellm: FakeLiteLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JUDGE_API_BASE", "https://llm.example/v1")
    monkeypatch.setenv("JUDGE_API_KEY", "host-key")
    LiteLLMClient().converse(_request(1024))
    LiteLLMClient(api_base="https://other.example").converse(_request(1024))
    host, passed = fake_litellm.bodies
    assert (host["api_base"], host["api_key"]) == ("https://llm.example/v1", "host-key")
    assert (passed["api_base"], passed["api_key"]) == ("https://other.example", "host-key")


def _run_in(tmp_path: Any, code: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LITELLM_", "WEB_EVALS_DOTENV"))}
    run = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True)
    return run.stdout.strip() if run.returncode == 0 else pytest.fail(run.stderr)


def test_importing_web_evals_does_not_import_litellm(tmp_path: Any) -> None:
    out = _run_in(tmp_path, "import sys, web_evals, web_evals.cli; print('litellm' in sys.modules)")
    assert out == "False"


def test_pricing_and_calls_import_litellm_only_through_the_guard(tmp_path: Any) -> None:
    # One interpreter for both (importing LiteLLM takes seconds): both reach it through catalog.import_litellm().
    (tmp_path / ".env").write_text("WEB_EVALS_DOTENV_PROBE=loaded\n", encoding="utf-8")
    code = (
        "import os\n"
        "from web_evals.harness.costs import Prices\n"
        "from web_evals.clients.models.litellm_client import LiteLLMClient\n"
        "Prices().model('litellm:gpt-4o')\n"
        "print(os.environ.get('WEB_EVALS_DOTENV_PROBE'), os.environ.get('LITELLM_LOCAL_MODEL_COST_MAP'))\n"
        "LiteLLMClient(mock_response='ok', api_key='k').converse({'modelId': 'litellm:gpt-4o', "
        "'messages': [{'role': 'user', 'content': [{'text': 'hi'}]}], 'inferenceConfig': {'maxTokens': 5}})\n"
        "print(os.environ.get('WEB_EVALS_DOTENV_PROBE'), os.environ['LITELLM_LOCAL_MODEL_COST_MAP'])"
    )
    assert _run_in(tmp_path, code).splitlines() == ["None True", "None True"]


def test_an_error_without_a_status_is_retried() -> None:
    assert _classify(ConnectionResetError("connection reset by peer")) == "provider_transient"


def test_a_model_that_refuses_a_setting_fails_clearly_and_nothing_is_dropped() -> None:
    # gpt-5 allows only temperature 1; scoring asks for 0. web-evals never drops it to make the model fit.
    with pytest.raises(LiteLLMError, match="never drops a setting") as raised:
        LiteLLMClient(mock_response="ok", api_key="k").converse(_request(1024, modelId="litellm:gpt-5"))
    assert raised.value.error_type == "provider_fatal"


def test_thinking_is_the_providers_default_unless_set(monkeypatch: pytest.MonkeyPatch) -> None:
    body = to_chat_request(**_request(1024, modelId=MODEL_NAME))
    assert "reasoning_effort" not in body and "thinking" not in body
    assert litellm_client._thinking_settings() == {}
    monkeypatch.setenv("WEB_EVALS_REASONING_EFFORT", "medium")
    assert litellm_client._thinking_settings() == {"reasoning_effort": "medium"}


def test_a_missing_key_is_fatal_not_retried() -> None:
    class Missing(Exception):
        status_code = 500

    assert _classify(Missing("OpenAIException - Missing credentials. Please pass an `api_key`")) == "provider_fatal"


@pytest.mark.parametrize("model", ["bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0", "ollama/llama3"])
def test_providers_with_their_own_credentials_need_no_key(model: str) -> None:
    assert litellm_client._missing_keys(f"litellm:{model}") == []


def test_a_key_based_provider_still_reports_its_missing_key() -> None:
    assert litellm_client._missing_keys("litellm:gpt-4.1") == ["OPENAI_API_KEY"]


def test_an_openrouter_model_can_be_pinned_to_its_upstream_providers(
    monkeypatch: pytest.MonkeyPatch, fake_litellm: FakeLiteLLM
) -> None:
    request = {"messages": [{"role": "user", "content": [{"text": "hi"}]}], "inferenceConfig": {"maxTokens": 10}}
    assert LiteLLMClient().call_settings.routing == {}
    monkeypatch.setenv("WEB_EVALS_OPENROUTER_PROVIDERS", "deepinfra, together")
    pinned = {"order": ["deepinfra", "together"], "allow_fallbacks": False, "require_parameters": True}
    client = LiteLLMClient()
    for model in ("litellm:openrouter/z-ai/glm-5", "litellm:gpt-4.1"):
        client.converse({"modelId": model, **request})
    assert [body.get("extra_body") for body in fake_litellm.bodies] == [{"provider": pinned}, None]
    assert client.call_settings.routing == pinned


def test_a_client_reads_its_settings_once_so_its_calls_send_what_results_record(
    monkeypatch: pytest.MonkeyPatch, fake_litellm: FakeLiteLLM
) -> None:
    monkeypatch.setenv("WEB_EVALS_REASONING_EFFORT", "high")
    client = LiteLLMClient()
    monkeypatch.setenv("WEB_EVALS_REASONING_EFFORT", "low")
    client.converse(_request(1024))
    assert fake_litellm.bodies[0]["reasoning_effort"] == client.call_settings.thinking["reasoning_effort"] == "high"


def test_the_served_model_names_its_provider_and_fingerprint() -> None:
    choice = ChatChoice(message=ChatMessage(content="ok"))
    response = ChatReply(choices=[choice], model="z-ai/glm-5", provider="DeepInfra", system_fingerprint="fp_1")
    assert litellm_client._served_model(response) == "z-ai/glm-5 via DeepInfra (fp_1)"
    assert litellm_client._served_model(ChatReply(choices=[choice])) is None


def test_cache_writes_reported_only_among_the_prompt_details_are_counted() -> None:
    response = litellm.ModelResponse(
        choices=[{"finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
        usage={
            "prompt_tokens": 100,
            "completion_tokens": 3,
            "total_tokens": 103,
            "prompt_tokens_details": {"cached_tokens": 10, "cache_creation_tokens": 40},
        },
    )
    usage = to_converse_response(response).usage
    assert usage.input_tokens == 50  # the 10 read and 40 written are counted on their own


@pytest.mark.usefixtures("no_backoff")
def test_a_bug_of_ours_is_raised_as_it_is_never_retried(
    fake_litellm: FakeLiteLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(chunks: list[Any], messages: Any = None) -> Any:
        raise KeyError("a bug in the stream fold")

    monkeypatch.setattr(catalog.import_litellm(), "stream_chunk_builder", broken)
    with pytest.raises(KeyError, match="stream fold"):
        converse([{"role": "user", "content": [{"text": "hi"}]}], client=LiteLLMClient(), model_id=MODEL)
    assert len(fake_litellm.bodies) == 1


def test_tool_call_arguments_that_are_not_json_are_a_transient_error() -> None:
    reply = litellm.ModelResponse(
        choices=[
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "search", "arguments": '{"query": "a'}}
                    ],
                },
            }
        ],
    )
    with pytest.raises(LiteLLMError, match="aren't JSON") as raised:
        LiteLLMClient(mock_response=reply, api_key="k").converse(_request(1024))
    assert raised.value.error_type == "provider_transient"


def _misnamed_tool_call(usage: Any = None) -> SimpleNamespace:
    call = SimpleNamespace(id="c1", function=SimpleNamespace(name=["the model words"], arguments="{}"))
    message = SimpleNamespace(content="the model words", tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")], usage=usage)


def test_a_reply_out_of_shape_is_a_transient_error_that_names_no_reply_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(LiteLLMClient, "_complete", lambda self, body: _misnamed_tool_call())
    with pytest.raises(LiteLLMError, match="out of shape") as raised:
        LiteLLMClient(api_key="k").converse(_request(1024))
    assert raised.value.error_type == "provider_transient"
    assert "model words" not in str(raised.value)
    assert raised.value.usage is None


@pytest.mark.usefixtures("no_backoff")
def test_the_tokens_of_a_reply_out_of_shape_are_metered_before_it_is_asked_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    billed = SimpleNamespace(prompt_tokens=40, completion_tokens=7)
    replies = iter([_misnamed_tool_call(billed), model_response(output_tokens=3)])
    monkeypatch.setattr(LiteLLMClient, "_complete", lambda self, body: next(replies))
    with llm_usage_meter() as meter:
        converse([{"role": "user", "content": [{"text": "hi"}]}], client=LiteLLMClient(api_key="k"), model_id=MODEL)
    [row] = meter.records()
    assert (row.calls, row.input_tokens, row.output_tokens) == (2, 41, 10)


def test_a_response_whose_extra_headers_are_none_still_names_its_model() -> None:
    choice = SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")
    response = SimpleNamespace(choices=[choice], model="m", provider=None, _hidden_params={"additional_headers": None})
    assert litellm_client._served_model(ChatReply.model_validate(response, from_attributes=True)) == "m"


@pytest.mark.usefixtures("no_backoff")
def test_a_refused_reply_schema_is_not_sent_again_on_a_retry(fake_litellm: FakeLiteLLM) -> None:
    replies = iter(
        [
            litellm.BadRequestError("response_format json_schema is not supported", llm_provider="openai", model="x"),
            litellm.RateLimitError("busy", llm_provider="openai", model="x"),
        ]
    )
    fake_litellm.reply = lambda body: next(replies, None) or model_response()
    client = LiteLLMClient()
    client.takes_reply_schema = lambda model_id: True  # type: ignore[method-assign]
    converse(
        [{"role": "user", "content": [{"text": "hi"}]}],
        client=client,
        model_id=MODEL,
        output_schema=("grade", {"type": "object"}),
    )
    assert ["response_format" in body for body in fake_litellm.bodies] == [True, False, False]
