"""How ``calls.converse`` sizes a request, reads a cut-off reply and asks it again with more room: one rule for every
client (Bedrock, LiteLLM, Valar), each test run on each client."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import pytest

from fakes import (
    V1,
    FakeHTTP,
    FakeLiteLLM,
    FakeResponse,
    FakeRuntime,
    judge_call,
    model_response,
    text_reply,
    valar_reply,
)
from web_evals import JudgeError
from web_evals.clients.models import catalog
from web_evals.clients.models.base import ModelClient
from web_evals.clients.models.bedrock_client import BedrockClient
from web_evals.clients.models.calls import (
    ESCALATED_HEADROOM_TOKENS,
    PROBE_HEADROOM_TOKENS,
    REASONING_HEADROOM_TOKENS,
    converse,
    cut_off,
)
from web_evals.clients.models.litellm_client import LiteLLMClient
from web_evals.clients.models.payloads import ConverseReply
from web_evals.clients.models.usage import llm_usage_meter
from web_evals.clients.models.valar_client import ValarClient
from web_evals.errors import ModelCallError
from web_evals.scoring import scorer

pytestmark = pytest.mark.usefixtures("no_backoff")

FIRST = 1024 + REASONING_HEADROOM_TOKENS  # a cap of 1,024 as first sent: 17,024
ESCALATED = 1024 + ESCALATED_HEADROOM_TOKENS  # and asked again: 49,024


class Reply(NamedTuple):
    """What the host answers: its text, whether it says the reply was cut off, and the tokens it wrote."""

    text: str = '{"score": 7, "text": "ok"}'
    cut: bool = False
    output: int = 30


def cut(room: int) -> Reply:
    """A reply cut off at ``room``, all of it written: a complete first draft, then a second it cut off (a parser
    must never take the draft for the reply)."""
    return Reply('{"score": 2, "text": "first draft"}\nOn reflection: {"score": 9, "te', cut=True, output=room)


@dataclass
class Host:
    """A client over a faked host: ``script`` answers each request by the ``max_tokens`` it was sent; ``sent`` holds
    them in order."""

    name: str
    client: ModelClient
    model: str
    script: Callable[[int], Reply] = lambda room: Reply()
    sent: list[int] = field(default_factory=list)

    def answer(self, room: int) -> Reply:
        self.sent.append(room)
        return self.script(room)

    def call(self, max_tokens: int = 1024, *, retries: int = 1) -> dict[str, Any]:
        """One ``converse`` of a one-line prompt."""
        messages = [{"role": "user", "content": [{"text": "hi"}]}]
        return converse(messages, client=self.client, model_id=self.model, max_tokens=max_tokens, retries=retries)


def _bedrock(host: Host) -> tuple[ModelClient, str]:
    def reply(request: dict[str, Any]) -> dict[str, Any]:
        r = host.answer(request["inferenceConfig"]["maxTokens"])
        usage = {"inputTokens": 10, "outputTokens": r.output}
        return text_reply(r.text, stop="max_tokens" if r.cut else "end_turn", usage=usage)

    return BedrockClient(FakeRuntime(reply=reply)), "bedrock:anthropic.test-model"


def _litellm(host: Host, fake: FakeLiteLLM) -> tuple[ModelClient, str]:
    def reply(body: dict[str, Any]) -> Any:
        r = host.answer(body["max_tokens"])
        return model_response(r.text, finish="length" if r.cut else "stop", output_tokens=r.output)

    fake.reply = reply
    return LiteLLMClient(), "litellm:openrouter/z-ai/glm-5"


def _valar(host: Host, http: FakeHTTP) -> tuple[ModelClient, str]:
    def reply(url: str, body: dict[str, Any]) -> FakeResponse:
        r = host.answer(body["max_tokens"])
        return valar_reply(
            {"type": "text", "text": r.text},
            stop_reason="max_tokens" if r.cut else "end_turn",
            usage={"input_tokens": 10, "output_tokens": r.output},
        )

    http.reply = reply
    return ValarClient(api_key="test-key", base_url="https://valar.test"), "valar:zai-org/GLM-5.2"


def _host(name: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Host:
    # No output limit unless a test sets one (Valar's client never asks for one).
    monkeypatch.setattr(catalog, "output_limit", lambda model: None)
    host = Host(name, client=None, model="")  # type: ignore[arg-type]
    if name == "bedrock":
        host.client, host.model = _bedrock(host)
    elif name == "litellm":
        host.client, host.model = _litellm(host, request.getfixturevalue("fake_litellm"))
    else:
        host.client, host.model = _valar(host, request.getfixturevalue("http"))
    return host


@pytest.fixture(params=["bedrock", "litellm", "valar"])
def host(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Host:
    """Each client in turn."""
    return _host(request.param, request, monkeypatch)


@pytest.fixture(params=["bedrock", "litellm"])
def limited_host(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Host:
    """Each client that caps a request at its model's output limit (from LiteLLM's model list)."""
    return _host(request.param, request, monkeypatch)


# --------------------------------------------------------------------------- sizing


@pytest.mark.parametrize(
    ("cap", "sent"),
    [
        (1024, 1024 + REASONING_HEADROOM_TOKENS),  # the version's cap plus room to think
        (8000, 8000 + REASONING_HEADROOM_TOKENS),  # the verifier's
        (5, 5 + PROBE_HEADROOM_TOKENS),  # a probe stays small
    ],
)
def test_a_request_is_the_versions_cap_plus_reasoning_headroom(cap: int, sent: int, host: Host) -> None:
    host.call(cap)
    assert host.sent == [sent]


def test_a_probe_reply_is_used_even_cut_off(host: Host) -> None:
    host.script = cut
    host.call(5)
    assert host.sent == [5 + PROBE_HEADROOM_TOKENS]


# --------------------------------------------------------------------------- cut-off and escalation


@pytest.mark.parametrize(
    ("stop", "output", "is_cut"),
    [("max_tokens", 10, True), ("end_turn", 100, True), ("end_turn", 99, False)],
)
def test_a_cut_off_is_the_hosts_stop_reason_or_output_that_filled_the_cap(stop: str, output: int, is_cut: bool) -> None:
    resp = {**text_reply("x"), "stopReason": stop, "usage": {"inputTokens": 1, "outputTokens": output}}
    assert cut_off(ConverseReply.model_validate(resp), 100) is is_cut


def test_a_cut_off_reply_is_asked_again_with_more_room(host: Host) -> None:
    host.script = lambda room: cut(room) if room == FIRST else Reply()
    assert host.call().stop_reason == "end_turn"
    assert host.sent == [FIRST, ESCALATED]


def test_output_that_filled_the_cap_is_a_cut_off_even_if_the_host_says_it_stopped(host: Host) -> None:
    host.script = lambda room: Reply('{"sc', output=room)
    with pytest.raises(ModelCallError, match="max_tokens"):
        host.call()
    assert host.sent == [FIRST, ESCALATED]


def test_a_reply_under_the_cap_is_used(host: Host) -> None:
    host.script = lambda room: Reply(output=500)
    assert host.call().stop_reason == "end_turn"
    assert host.sent == [FIRST]


def test_a_reply_still_cut_off_with_more_room_is_retried_like_a_blip(host: Host) -> None:
    host.script = cut
    with pytest.raises(ModelCallError) as raised:
        host.call(retries=3)
    assert (raised.value.error_type, raised.value.attempts) == ("provider_transient", 3)
    assert host.sent == [FIRST, ESCALATED] * 3


def test_a_reply_still_cut_off_with_more_room_is_never_a_score(host: Host) -> None:
    host.script = cut
    judge = judge_call(host.client, host.model)
    with pytest.raises(JudgeError):
        scorer.grade_prompt("prompt", judge=judge, texts=V1.scoring)
    assert host.sent[:2] == [FIRST, ESCALATED]


def test_a_cut_off_replys_tokens_are_metered(host: Host) -> None:
    host.script = lambda room: cut(room) if room == FIRST else Reply(output=30)
    with llm_usage_meter() as meter:
        host.call()
    [record] = meter.records()
    assert (record.calls, record.output_tokens) == (2, FIRST + 30)


# --------------------------------------------------------------------------- the model's output limit


@pytest.mark.parametrize(
    ("limit", "cap", "sent"),
    [
        # No limit known (a model LiteLLM's list doesn't have): the full request, then the escalated one.
        (None, 8000, [8000 + REASONING_HEADROOM_TOKENS, 8000 + ESCALATED_HEADROOM_TOKENS]),
        # The first request already above the limit (Claude 3.7 Sonnet, 8,192): sent at the limit, never resent.
        (8_192, 8000, [8_192]),
        (16_384, 1024, [16_384]),
        # Sent exactly at the limit: a cut-off there is not sent again.
        (FIRST, 1024, [FIRST]),
        # Only the escalated request above it (Claude Opus 4.1, 32,000): asked once more at the limit, never resent.
        (32_000, 8000, [8000 + REASONING_HEADROOM_TOKENS, 32_000]),
        (32_768, 1024, [FIRST, 32_768]),
    ],
)
def test_a_request_is_capped_at_the_models_limit_and_a_cut_off_there_fails_only_that_answer_once(
    limit: int | None, cap: int, sent: list[int], limited_host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(catalog, "output_limit", lambda model: limit)
    limited_host.script = cut
    with pytest.raises(ModelCallError) as raised:
        limited_host.call(cap, retries=5)
    assert raised.value.error_type == "provider_transient"  # this answer's error: a long answer must not stop the run
    if limit is not None:
        assert limited_host.sent == sent  # the identical request is never resent
    else:
        assert limited_host.sent[:2] == sent


@pytest.mark.parametrize("escalated", [False, True])
def test_max_tokens_never_exceeds_what_litellms_list_says_the_model_may_write(
    escalated: bool, fake_litellm: FakeLiteLLM
) -> None:
    """gpt-4o-mini refuses any max_tokens over 16,384, so the verifier's 24,000 would fail every call. Read from
    LiteLLM's own list."""

    def sent(model: str, cap: int, *, cut: bool = False) -> list[int]:
        fake_litellm.bodies.clear()
        finish = "length" if cut else "stop"
        fake_litellm.reply = lambda body: model_response('{"sc', finish=finish, output_tokens=1)
        with contextlib.suppress(ModelCallError):
            converse([{"role": "user", "content": [{"text": "hi"}]}], client=LiteLLMClient(), model_id=model,
                     max_tokens=cap, retries=1)  # fmt: skip
        return fake_litellm.max_tokens

    assert sent("litellm:openai/gpt-4o-mini", 8000, cut=escalated) == [16_384]
    assert sent("litellm:openai/gpt-4o-mini", 5) == [5 + PROBE_HEADROOM_TOKENS]  # under the limit: unchanged
    unlisted = "litellm:openrouter/some-org/unlisted-model"
    assert catalog.output_limit("openrouter/some-org/unlisted-model") is None
    expected = [24_000, 8000 + ESCALATED_HEADROOM_TOKENS] if escalated else [24_000]
    assert sent(unlisted, 8000, cut=escalated) == expected


# --------------------------------------------------------------------------- thinking budget


def _thinking_sent(host: Host, request: pytest.FixtureRequest) -> tuple[Any, dict[str, Any]]:
    """The thinking the last request carried in its host's form, and that request."""
    if host.name == "bedrock":
        sent = host.client.runtime.calls[-1]  # type: ignore[attr-defined]
        return (sent.get("additionalModelRequestFields") or {}).get("thinking"), sent
    if host.name == "litellm":
        body = request.getfixturevalue("fake_litellm").bodies[-1]
        return body.get("thinking"), body
    body = request.getfixturevalue("http").posts[-1]["json"]
    return body.get("thinking"), body


@pytest.mark.parametrize(
    ("budget", "thinking"),
    [(4096, {"type": "enabled", "budget_tokens": 4096}), (0, {"type": "disabled"})],
)
def test_a_thinking_budget_is_sent_in_each_hosts_form(
    budget: int,
    thinking: dict[str, Any],
    host: Host,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(catalog, "takes_thinking_budget", lambda model: True)
    messages = [{"role": "user", "content": [{"text": "hi"}]}]
    converse(messages, client=host.client, model_id=host.model, max_tokens=1024, thinking_budget=budget)
    assert _thinking_sent(host, request)[0] == thinking
    assert host.sent == [FIRST]  # the budget fits in the usual headroom


def test_the_headroom_is_never_less_than_the_thinking_budget(host: Host, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(catalog, "takes_thinking_budget", lambda model: True)
    budget = REASONING_HEADROOM_TOKENS + 4000
    messages = [{"role": "user", "content": [{"text": "hi"}]}]
    converse(messages, client=host.client, model_id=host.model, max_tokens=1024, thinking_budget=budget)
    assert host.sent == [1024 + budget]


def test_no_thinking_budget_sends_none(host: Host, request: pytest.FixtureRequest) -> None:
    host.call()
    assert _thinking_sent(host, request)[0] is None


@pytest.mark.parametrize("name", ["bedrock", "litellm"])
def test_a_model_that_takes_no_thinking_budget_is_sent_none(
    name: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _host(name, request, monkeypatch)
    monkeypatch.setattr(catalog, "takes_thinking_budget", lambda model: False)
    messages = [{"role": "user", "content": [{"text": "hi"}]}]
    converse(messages, client=host.client, model_id=host.model, max_tokens=1024, thinking_budget=4096)
    assert _thinking_sent(host, request)[0] is None


def test_the_versions_budget_replaces_the_environments_thinking_settings(
    fake_litellm: FakeLiteLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WEB_EVALS_REASONING_EFFORT", "high")
    monkeypatch.setenv("WEB_EVALS_MAX_THINKING_TOKENS", "30000")
    monkeypatch.setattr(catalog, "takes_thinking_budget", lambda model: model == "gemini/thinker-x")
    client = LiteLLMClient()
    messages = [{"role": "user", "content": [{"text": "hi"}]}]
    converse(messages, client=client, model_id="litellm:gemini/thinker-x", max_tokens=1024, thinking_budget=2048)
    budgeted = fake_litellm.bodies[-1]
    assert budgeted["thinking"] == {"type": "enabled", "budget_tokens": 2048} and "reasoning_effort" not in budgeted
    converse(messages, client=client, model_id="litellm:gpt-4.1", max_tokens=1024, thinking_budget=2048)
    unbudgeted = fake_litellm.bodies[-1]  # a model the budget isn't sent to keeps the environment's settings
    assert unbudgeted["thinking"] == {"type": "enabled", "budget_tokens": 30000}
    assert unbudgeted["reasoning_effort"] == "high"


@pytest.mark.parametrize(
    ("model", "takes"),
    [
        ("anthropic/claude-sonnet-4-5", True),
        ("bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0", True),
        ("bedrock/us.deepseek.r1-v1:0", False),  # reasons, but takes no budget
        ("gpt-5", False),  # takes an effort, not a budget
        ("gpt-4.1", False),
        ("not-a-listed-model", False),
    ],
)
def test_the_model_list_says_which_models_take_a_thinking_budget(model: str, takes: bool) -> None:
    assert catalog.takes_thinking_budget(model) is takes
