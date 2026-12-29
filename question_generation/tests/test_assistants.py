"""The assistants' own searches: what is sent, what counts as finished, and what is billed."""

import asyncio
from types import SimpleNamespace as Reply
from typing import Any

import anthropic
import httpx
import pytest

from question_generation import assistants
from question_generation.llm import Spend


class FakeClient:
    """Both vendors' clients in one: hands out the replies in order and keeps what was sent."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.sent: list[dict[str, Any]] = []
        self.messages = self.responses = self

    async def create(self, **sent: Any) -> Any:
        self.sent.append(sent)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def claude(stop: str, text: str = "", searches: int = 0, written: int | None = None, read: int | None = None) -> Reply:
    usage = Reply(
        input_tokens=1_000_000,
        output_tokens=0,
        cache_creation_input_tokens=written,
        cache_read_input_tokens=read,
        server_tool_use=Reply(web_search_requests=searches),
    )
    return Reply(stop_reason=stop, content=[Reply(type="text", text=text)], usage=usage)


def gpt(status: str, actions: list[str]) -> Reply:
    output = [Reply(type="web_search_call", action=Reply(type=a)) for a in actions] + [Reply(type="message")]
    return Reply(
        status=status, output=output, output_text="found", usage=Reply(input_tokens=1_000_000, output_tokens=0)
    )


def ask(client: FakeClient, family: str, model: str, spend: Spend) -> assistants.Answer:
    both = assistants.Assistants(spend, client, client)  # type: ignore[arg-type]
    return asyncio.run(both.answer(family, model, "How heavy is it?"))


def test_a_paused_search_is_finished_and_every_call_is_counted() -> None:
    spend, client = Spend(), FakeClient(claude("pause_turn", searches=3), claude("end_turn", "4 kg", searches=1))
    assert ask(client, "anthropic", "claude-sonnet-5-5", spend) == assistants.Answer("4 kg", 4)
    assert [m["role"] for m in client.sent[1]["messages"]] == ["user", "assistant"]
    assert spend.total() == pytest.approx(2 * 2.00 + 4 * 0.01)


@pytest.mark.parametrize("replies", [[claude("max_tokens", "half")], [claude("pause_turn")] * assistants.PAUSE_TURNS])
def test_an_unfinished_answer_is_no_answer_but_is_billed(replies: list[Reply]) -> None:
    spend = Spend()
    with pytest.raises(assistants.UnfinishedAnswer):
        ask(FakeClient(*replies), "anthropic", "claude-sonnet-5-5", spend)
    assert spend.total() == pytest.approx(2.00 * len(replies))


def test_what_claude_cached_is_billed_too() -> None:
    spend = Spend()
    ask(FakeClient(claude("end_turn", written=400_000, read=1_000_000)), "anthropic", "claude-sonnet-5-5", spend)
    assert spend.total() == pytest.approx(2.00 * (1 + 1.25 * 0.4 + 0.1))


def test_gpt_is_billed_for_searches_not_for_opened_pages() -> None:
    spend = Spend()
    answer = ask(FakeClient(gpt("completed", ["search", "open_page", "search"])), "openai", "gpt-6.1-sol", spend)
    assert answer == assistants.Answer("found", 2)
    assert spend.total() == pytest.approx(2.00 + 2 * 0.01)
    with pytest.raises(assistants.UnfinishedAnswer):
        ask(FakeClient(gpt("incomplete", [])), "openai", "gpt-6.1-sol", spend)


def test_an_api_error_is_asked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(assistants, "BACKOFF_S", 0)
    request: Any = httpx.Request("POST", "https://example.com")
    down = anthropic.APIConnectionError(request=request)
    client = FakeClient(down, claude("end_turn", "4 kg"))
    assert ask(client, "anthropic", "claude-sonnet-5-5", Spend()).text == "4 kg"
    assert len(client.sent) == 2
