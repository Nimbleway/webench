"""Bedrock replies are streamed (``ConverseStream``) and folded into the response ``Converse`` returns."""

from __future__ import annotations

from typing import Any

import pytest

from fakes import BedrockClientError, FakeRuntime, converse_events, fake_bedrock, text_reply, tool_reply
from web_evals.clients.models import bedrock_client, refs
from web_evals.clients.models.base import CHUNK_TIMEOUT_S, CallSettings
from web_evals.clients.models.bedrock_client import (
    BedrockClient,
    BedrockError,
    _bedrock_error_type,
    fold_converse_stream,
)
from web_evals.clients.models.calls import converse_text
from web_evals.clients.models.payloads import ConverseReply
from web_evals.clients.models.usage import llm_usage_meter


def test_a_stream_folds_into_its_converse_response() -> None:
    reasoning = {"reasoningContent": {"reasoningText": {"text": "think"}}}
    reply = {
        "output": {"message": {"role": "assistant", "content": [reasoning, {"text": "hello"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 3, "outputTokens": 4},
    }
    assert fold_converse_stream(converse_events(reply)) == ConverseReply.model_validate(reply)


def test_a_tool_call_streamed_in_pieces_is_one_decoded_input() -> None:
    reply = {**tool_reply("web_search", {"query": "a b", "max_results": 3}), "stopReason": "tool_use"}
    assert fold_converse_stream(converse_events(reply)) == ConverseReply.model_validate(reply)


def test_the_reasoning_signature_is_kept() -> None:
    events = [
        {"contentBlockDelta": {"delta": {"reasoningContent": {"text": "t"}}, "contentBlockIndex": 0}},
        {"contentBlockDelta": {"delta": {"reasoningContent": {"signature": "sig"}}, "contentBlockIndex": 0}},
        {"messageStop": {"stopReason": "end_turn"}},
    ]
    [block] = fold_converse_stream(events).message.content
    assert block == {"reasoningContent": {"reasoningText": {"text": "t", "signature": "sig"}}}


def test_a_tool_input_cut_off_at_max_tokens_is_not_decoded() -> None:
    events = [
        {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "t", "name": "n"}}, "contentBlockIndex": 0}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"query": "ha'}}, "contentBlockIndex": 0}},
        {"messageStop": {"stopReason": "max_tokens"}},
    ]
    resp = fold_converse_stream(events)
    assert resp.stop_reason == "max_tokens"
    assert resp.message.content[0]["toolUse"]["input"] == '{"query": "ha'


def test_a_stream_that_ends_before_message_stop_is_retried() -> None:
    events = list(converse_events(text_reply("hello")))
    cut = [e for e in events if "messageStop" not in e and "metadata" not in e]

    with pytest.raises(BedrockError) as raised:
        BedrockClient(FakeRuntime(events=lambda request: iter(cut))).converse(
            {"modelId": "m", "messages": [], "inferenceConfig": {"maxTokens": 5}}
        )
    assert raised.value.error_type == "provider_transient"


@pytest.mark.parametrize(
    ("code", "error_type"),
    [
        ("ThrottlingException", "provider_transient"),
        ("ValidationException", "provider_rejected"),
        ("AccessDeniedException", "provider_fatal"),
        # An error event inside the stream names its member, lowerCamel.
        ("throttlingException", "provider_transient"),
        ("modelStreamErrorException", "provider_transient"),
        ("internalServerException", "provider_transient"),
        ("serviceUnavailableException", "provider_transient"),
        ("validationException", "provider_rejected"),
    ],
)
def test_an_error_event_mid_stream_is_classified_like_a_call_error(code: str, error_type: str) -> None:
    def events(request: dict[str, Any]) -> Any:
        yield {"contentBlockDelta": {"delta": {"text": "par"}, "contentBlockIndex": 0}}
        raise BedrockClientError(code)

    with pytest.raises(BedrockError) as raised:
        BedrockClient(FakeRuntime(events=events)).converse(
            {"modelId": "m", "messages": [], "inferenceConfig": {"maxTokens": 5}}
        )
    assert raised.value.error_type == error_type


def test_bedrock_waits_like_litellm_between_chunks_and_leaves_retries_to_converse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boto3 = pytest.importorskip("boto3")
    seen: dict[str, Any] = {}
    monkeypatch.setattr(bedrock_client, "_setup_problem", lambda: None)
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setattr(boto3, "client", lambda name, **kwargs: seen.update(kwargs) or object())
    refs.client_for_model("bedrock:m", call_settings=CallSettings())
    config = seen["config"]
    assert config.read_timeout == CHUNK_TIMEOUT_S
    assert config.retries == {"total_max_attempts": 1}


def test_bedrock_records_the_endpoint_it_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("boto3")
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    bedrock_client._endpoint.cache_clear()
    assert BedrockClient.read_call_settings() == CallSettings(
        hosts={"bedrock": "https://bedrock-runtime.eu-west-1.amazonaws.com"}
    )


def test_boto3_gets_the_bare_id_and_usage_keeps_the_bedrock_prefix() -> None:
    client = fake_bedrock([text_reply("ok")])
    with llm_usage_meter() as meter:
        converse_text("hi", client=client, model_id="bedrock:anthropic.test-model")
    assert client.runtime.calls[0]["modelId"] == "anthropic.test-model"
    assert [r.model for r in meter.records()] == ["bedrock:anthropic.test-model"]


def test_botocores_own_request_check_is_a_rejected_request() -> None:
    class ParamValidationError(Exception):  # botocore.exceptions.ParamValidationError, matched by name
        pass

    assert _bedrock_error_type(ParamValidationError("bad param")) == "provider_rejected"


def test_a_tool_input_delta_for_a_block_that_never_started_is_a_transient_error() -> None:
    events = [{"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}, "contentBlockIndex": 0}}]
    with pytest.raises(BedrockError) as raised:
        BedrockClient(FakeRuntime(events=lambda request: iter(events))).converse(
            {"modelId": "m", "messages": [], "inferenceConfig": {"maxTokens": 5}}
        )
    assert raised.value.error_type == "provider_transient"


def test_a_bug_of_ours_is_raised_as_it_is_not_as_a_bedrock_error() -> None:
    class Bug(Exception):
        pass

    with pytest.raises(Bug):
        BedrockClient(FakeRuntime([Bug("ours")])).converse(
            {"modelId": "m", "messages": [], "inferenceConfig": {"maxTokens": 5}}
        )
