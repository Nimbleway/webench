from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from web_evals.clients.models.payloads import (
    ChatReply,
    ConverseReply,
    ConverseUsage,
    MessagesOtherBlock,
    MessagesReply,
    MessagesText,
    MessagesUsage,
)


def test_counts_a_host_leaves_out_or_sends_as_null_are_zero() -> None:
    usage = ConverseUsage.model_validate({"inputTokens": 7, "outputTokens": None, "totalTokens": 7})
    assert usage == ConverseUsage(input_tokens=7, output_tokens=0, cache_read_tokens=0, cache_write_tokens=0)


def test_a_messages_reply_without_a_stop_reason_ended_its_turn() -> None:
    assert MessagesReply.model_validate({"stop_reason": None}).stop_reason == "end_turn"


def test_a_block_web_evals_does_not_read_is_kept_apart_from_text() -> None:
    reply = MessagesReply.model_validate(
        {"content": [{"type": "redacted_thinking", "data": "x"}, {"type": "text", "text": None}]}
    )
    assert reply.content == [MessagesOtherBlock(type="redacted_thinking"), MessagesText(type="text", text="")]


def test_a_converse_reply_reads_its_text_without_its_tool_calls() -> None:
    tool = {"toolUseId": "t1", "name": "web_search", "input": {"query": "q"}}
    reply = ConverseReply.model_validate(
        {"output": {"message": {"role": "assistant", "content": [{"text": "a"}, {"toolUse": tool}, {"text": "b"}]}}}
    )
    assert (reply.text, reply.stop_reason) == ("ab", "end_turn")


def test_a_chat_reply_is_read_from_a_responses_attributes() -> None:
    call = SimpleNamespace(id="c1", function=SimpleNamespace(name="web_search", arguments="{}"))
    choice = SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[call]), finish_reason="tool_calls")
    reply = ChatReply.model_validate(
        SimpleNamespace(choices=[choice], model="m", _hidden_params={"additional_headers": {}}), from_attributes=True
    )
    assert reply.choices[0].message.tool_calls is not None
    assert (reply.choices[0].message.tool_calls[0].function.name, reply.model) == ("web_search", "m")


def test_what_only_names_the_host_never_refuses_a_reply() -> None:
    choice = SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")
    reply = ChatReply.model_validate(
        SimpleNamespace(choices=[choice], model="m", provider={"name": "p"}, _hidden_params=None), from_attributes=True
    )
    assert (reply.model, reply.provider, reply.hidden_params) == ("m", "{'name': 'p'}", {})


def test_a_null_usage_or_a_block_without_a_type_never_refuses_a_reply() -> None:
    reply = MessagesReply.model_validate({"content": [{"text": "x"}], "usage": None})
    assert (reply.content, reply.usage) == ([MessagesOtherBlock()], MessagesUsage())


def test_a_chat_reply_without_a_choice_is_out_of_shape() -> None:
    with pytest.raises(ValidationError):
        ChatReply.model_validate(SimpleNamespace(choices=[]), from_attributes=True)


def test_a_tool_call_without_a_name_is_out_of_shape() -> None:
    call = SimpleNamespace(id="c1", function=SimpleNamespace(name=None, arguments="{}"))
    choice = SimpleNamespace(message=SimpleNamespace(tool_calls=[call]), finish_reason="tool_calls")
    with pytest.raises(ValidationError):
        ChatReply.model_validate(SimpleNamespace(choices=[choice]), from_attributes=True)
