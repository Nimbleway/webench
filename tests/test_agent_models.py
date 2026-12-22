"""The two model clients behind the agent loop, against fake SDK clients."""

from types import SimpleNamespace
from typing import Any

import pytest

from webench.agent import models, prompt
from webench.agent.loop import ToolResult
from webench.agent.models import BedrockSession, ClaudeSession, Clients, GptSession, new_session


class FakeCreate:
    """An SDK's ``create``: replies in order and keeps the keyword arguments of each call."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, **kwargs: Any) -> Any:
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])} if "messages" in kwargs else kwargs)
        return self.replies[len(self.calls) - 1]


def claude_reply(*blocks: Any, stop: str = "end_turn", tokens: tuple[int, int] = (800, 60)) -> Any:
    usage = SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1])
    return SimpleNamespace(content=list(blocks), stop_reason=stop, usage=usage)


def text_block(text: str) -> Any:
    return SimpleNamespace(type="text", text=text)


def tool_use(block_id: str, request: Any) -> Any:
    return SimpleNamespace(type="tool_use", id=block_id, input=request)


def claude(create: FakeCreate) -> ClaudeSession:
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    return ClaudeSession(client, "claude-sonnet-5-5", "Question:\nWho?")


async def test_claudes_first_turn_sends_the_prompt_and_the_tool() -> None:
    create = FakeCreate(claude_reply(text_block("Paris"), text_block(".")))
    reply = await claude(create).turn(None)
    (sent,) = create.calls
    assert (sent["model"], sent["max_tokens"]) == ("claude-sonnet-5-5", 16000)
    assert sent["messages"] == [{"role": "user", "content": "Question:\nWho?"}]
    assert sent["tools"] == [
        {"name": "web", "description": prompt.TOOL_DESCRIPTION, "input_schema": prompt.TOOL_SCHEMA}
    ]
    assert (reply.text, list(reply.requests)) == ("Paris.", [])
    assert (reply.tokens_in, reply.tokens_out) == (800, 60)


async def test_claudes_tool_use_becomes_requests_and_their_results_go_back() -> None:
    first = claude_reply(
        text_block("Looking."), tool_use("t1", {"request": "a"}), tool_use("t2", {"request": "b"}), stop="tool_use"
    )
    create = FakeCreate(first, claude_reply(text_block("Done.")))
    session = claude(create)
    reply = await session.turn(None)
    assert [(r.id, r.request) for r in reply.requests] == [("t1", "a"), ("t2", "b")]
    await session.turn([ToolResult("t1", "result a"), ToolResult("t2", "result b")])
    assert create.calls[1]["messages"] == [
        {"role": "user", "content": "Question:\nWho?"},
        {"role": "assistant", "content": first.content},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "result a"},
                {"type": "tool_result", "tool_use_id": "t2", "content": "result b"},
            ],
        },
    ]


@pytest.mark.parametrize("request_input", [None, {}, {"other": 1}])
async def test_claudes_tool_use_with_no_request_asks_for_nothing(request_input: Any) -> None:
    create = FakeCreate(claude_reply(tool_use("t1", request_input), stop="tool_use"))
    reply = await claude(create).turn(None)
    assert [r.request for r in reply.requests] == [""]


async def test_claude_is_done_unless_it_stopped_to_use_the_tool() -> None:
    """A turn cut off at its token limit may hold a tool-use block: it is not acted on."""
    create = FakeCreate(claude_reply(text_block("so far"), tool_use("t1", {"request": "a"}), stop="max_tokens"))
    reply = await claude(create).turn(None)
    assert (reply.text, list(reply.requests)) == ("so far", [])


def gpt_reply(
    response_id: str, *calls: Any, text: str = "", status: str = "completed", tokens: tuple[int, int] = (900, 70)
) -> Any:
    return SimpleNamespace(
        id=response_id,
        output=[SimpleNamespace(type="reasoning"), *calls],
        output_text=text,
        status=status,
        incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]),
    )


def function_call(call_id: str, arguments: str) -> Any:
    return SimpleNamespace(type="function_call", call_id=call_id, arguments=arguments)


def gpt(create: FakeCreate) -> GptSession:
    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    return GptSession(client, "gpt-6.1-sol", "Question:\nWho?")


async def test_gpts_first_turn_sends_the_prompt_the_tool_and_its_settings() -> None:
    create = FakeCreate(gpt_reply("resp-1", text="Paris."))
    reply = await gpt(create).turn(None)
    assert create.calls == [
        {
            "model": "gpt-6.1-sol",
            "tools": [
                {
                    "type": "function",
                    "name": "web",
                    "description": prompt.TOOL_DESCRIPTION,
                    "parameters": prompt.TOOL_SCHEMA,
                }
            ],
            "reasoning": {"effort": "low"},
            "max_output_tokens": 12000,
            "input": "Question:\nWho?",
        }
    ]
    assert (reply.text, list(reply.requests)) == ("Paris.", [])
    assert (reply.tokens_in, reply.tokens_out) == (900, 70)


async def test_gpts_next_turn_is_chained_to_the_one_before() -> None:
    first = gpt_reply("resp-1", function_call("c1", '{"request": "a"}'), function_call("c2", '{"request": "b"}'))
    create = FakeCreate(first, gpt_reply("resp-2", text="Done."))
    session = gpt(create)
    reply = await session.turn(None)
    assert [(r.id, r.request) for r in reply.requests] == [("c1", "a"), ("c2", "b")]
    await session.turn([ToolResult("c1", "result a"), ToolResult("c2", "result b")])
    second = create.calls[1]
    assert second["previous_response_id"] == "resp-1"
    assert second["input"] == [
        {"type": "function_call_output", "call_id": "c1", "output": "result a"},
        {"type": "function_call_output", "call_id": "c2", "output": "result b"},
    ]


async def test_gpts_arguments_that_are_not_json_are_the_request() -> None:
    create = FakeCreate(gpt_reply("resp-1", function_call("c1", "the price of a PS5"), function_call("c2", "{}")))
    reply = await gpt(create).turn(None)
    assert [r.request for r in reply.requests] == ["the price of a PS5", ""]


def test_each_model_gets_its_vendors_session_on_a_client_made_when_first_needed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[str] = []

    def open_client(vendor: str) -> Any:
        opened.append(vendor)
        return SimpleNamespace()

    monkeypatch.setattr(models, "open_client", open_client)
    clients = Clients()
    assert isinstance(new_session(clients, "gpt-6.1-sol", "webrouter", "q"), GptSession)
    assert isinstance(new_session(clients, "o3", "native", "q"), GptSession)
    assert opened == ["openai"]  # no Claude model asked yet: no Anthropic client, so no key needed for one
    assert isinstance(new_session(clients, "claude-sonnet-5-5", "alone", "q"), ClaudeSession)
    assert isinstance(new_session(clients, "nova-pro", "alone", "q"), BedrockSession)
    assert opened == ["openai", "anthropic", "bedrock"]
