"""Which thinking setting each model family is sent (``ModelClient.thinking_control``), and the request each client
builds for it: adaptive thinking at an effort and no temperature for Claude 4.6 and newer, a token budget for GLM on
Valar and older Claude (no temperature once a Claude thinks), and nothing new for any other model."""

from __future__ import annotations

import json
from typing import Any

import pytest

from fakes import FakeHTTP, FakeLiteLLM, FakeRuntime, text_reply, valar_reply
from web_evals.clients.models import catalog
from web_evals.clients.models.bedrock_client import BedrockClient
from web_evals.clients.models.calls import converse
from web_evals.clients.models.litellm_client import LiteLLMClient
from web_evals.clients.models.refs import client_class
from web_evals.clients.models.valar_client import ValarClient
from web_evals.errors import ModelCallError

pytestmark = pytest.mark.usefixtures("no_backoff")

MESSAGES = [{"role": "user", "content": [{"text": "hi"}]}]
BUDGET, EFFORT = 2048, "high"
ADAPTIVE = {"thinking": {"type": "adaptive"}, "output_config": {"effort": EFFORT}}
BUDGETED = {"thinking": {"type": "enabled", "budget_tokens": BUDGET}}


@pytest.mark.parametrize(
    ("model", "control"),
    [
        # Claude 4.6 and newer, Fable and Mythos, and a Claude id of a newer generation think by effort.
        ("bedrock:us.anthropic.claude-opus-4-7", "effort"),
        ("bedrock:global.anthropic.claude-opus-5-5", "effort"),
        ("bedrock:us.anthropic.claude-sonnet-4-6", "effort"),
        ("bedrock:us.anthropic.claude-haiku-5-5", "effort"),
        ("litellm:anthropic/claude-opus-4-7", "effort"),
        ("litellm:anthropic/claude-opus-4-8", "effort"),
        ("litellm:anthropic/claude-sonnet-5-5", "effort"),
        ("litellm:bedrock/us.anthropic.claude-opus-4-7", "effort"),
        ("litellm:openrouter/anthropic/claude-opus-4.7", "effort"),
        ("litellm:anthropic/claude-fable-5", "effort"),
        ("bedrock:us.anthropic.claude-mythos-5-1", "effort"),
        ("litellm:anthropic/claude-opus-9", "effort"),
        # Claude 3.7 to 4.5 think on a budget, in either name order.
        ("bedrock:anthropic.claude-sonnet-4-5-20250929-v1:0", "budget"),
        ("bedrock:us.anthropic.claude-haiku-4-5-20251001-v1:0", "budget"),
        ("bedrock:us.anthropic.claude-3-7-sonnet-20250219-v1:0", "budget"),
        ("litellm:anthropic/claude-sonnet-4-20250514", "budget"),
        ("litellm:claude-opus-4-1-20250805", "budget"),
        ("litellm:bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0", "budget"),
        # An older Claude doesn't think.
        ("litellm:anthropic/claude-3-5-haiku-20241022", None),
        # Valar's models take a budget; any other model as LiteLLM's list says.
        ("valar:zai-org/GLM-5.3", "budget"),
        ("litellm:gemini/gemini-2.5-pro", "budget"),
        ("litellm:gpt-4.1", None),
        ("litellm:openrouter/z-ai/glm-5", None),
        ("bedrock:us.deepseek.r1-v1:0", None),
    ],
)
def test_each_model_family_takes_one_thinking_setting(model: str, control: str | None) -> None:
    assert client_class(model).thinking_control(model) == control


@pytest.mark.parametrize(
    ("model", "generation"),
    [
        ("us.anthropic.claude-opus-4-7", (4, 7)),
        ("anthropic.claude-sonnet-4-5-20250929-v1:0", (4, 5)),
        ("claude-3-7-sonnet-20250219", (3, 7)),
        ("anthropic/claude-sonnet-4-20250514", (4, 0)),  # a date is not a minor version
        ("openrouter/anthropic/claude-opus-4.7", (4, 7)),
        ("bedrock/us.anthropic.claude-opus-5-5", (5, 5)),
        ("gpt-4.1", None),
    ],
)
def test_a_claude_generation_is_read_from_its_id(model: str, generation: tuple[int, int] | None) -> None:
    assert catalog.claude_generation(model) == generation


# --------------------------------------------------------------------------- the request each client sends


def _bedrock(model: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The thinking fields and inference config of one Bedrock call to ``model``."""
    runtime = FakeRuntime(reply=lambda request: text_reply("ok"))
    converse(
        MESSAGES,
        client=BedrockClient(runtime),
        model_id=f"bedrock:{model}",
        temperature=0.0,
        thinking_budget=BUDGET,
        effort=EFFORT,
    )
    sent = runtime.calls[-1]
    return sent.get("additionalModelRequestFields") or {}, sent["inferenceConfig"]


def _litellm(fake: FakeLiteLLM, model: str, budget: int = BUDGET) -> dict[str, Any]:
    """The ``litellm.completion`` arguments of one call to ``model``."""
    converse(
        MESSAGES, client=LiteLLMClient(), model_id=f"litellm:{model}", temperature=0.0, thinking_budget=budget,
        effort=EFFORT,
    )  # fmt: skip
    return fake.bodies[-1]


@pytest.mark.parametrize(
    "model",
    [
        "us.anthropic.claude-sonnet-4-6",
        "us.anthropic.claude-opus-4-7",
        "global.anthropic.claude-opus-5-5",
    ],
)
def test_bedrock_sends_an_effort_model_adaptive_thinking_and_no_temperature(model: str) -> None:
    fields, inference = _bedrock(model)
    assert fields == ADAPTIVE
    assert "temperature" not in inference


def test_bedrock_sends_an_older_claude_its_budget_and_no_temperature() -> None:
    fields, inference = _bedrock("anthropic.claude-sonnet-4-5-20250929-v1:0")
    assert fields == BUDGETED
    assert "temperature" not in inference  # Anthropic allows only the default once a Claude thinks


def test_an_older_claude_without_thinking_keeps_its_temperature() -> None:
    runtime = FakeRuntime(reply=lambda request: text_reply("ok"))
    model = "bedrock:anthropic.claude-sonnet-4-5-20250929-v1:0"
    converse(MESSAGES, client=BedrockClient(runtime), model_id=model, temperature=0.0, thinking_budget=0, effort="low")
    assert runtime.calls[-1]["additionalModelRequestFields"] == {"thinking": {"type": "disabled"}}
    assert runtime.calls[-1]["inferenceConfig"]["temperature"] == 0.0


def test_an_effort_model_never_gets_a_temperature_even_without_an_effort() -> None:
    runtime = FakeRuntime(reply=lambda request: text_reply("ok"))
    converse(MESSAGES, client=BedrockClient(runtime), model_id="bedrock:us.anthropic.claude-opus-4-7", temperature=0)
    assert "additionalModelRequestFields" not in runtime.calls[-1]  # the provider's default thinking
    assert "temperature" not in runtime.calls[-1]["inferenceConfig"]


@pytest.mark.parametrize(
    "model",
    [
        "anthropic/claude-sonnet-4-6",
        "anthropic/claude-opus-4-7",
        "anthropic/claude-opus-5-5",
        "bedrock/us.anthropic.claude-opus-4-7",
    ],
)
def test_litellm_sends_an_effort_model_adaptive_thinking_and_no_temperature(
    model: str, fake_litellm: FakeLiteLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WEB_EVALS_REASONING_EFFORT", "low")  # the version's effort replaces the environment's
    body = _litellm(fake_litellm, model)
    assert body["thinking"] == ADAPTIVE["thinking"] and body["output_config"] == ADAPTIVE["output_config"]
    assert "temperature" not in body and "reasoning_effort" not in body


def test_litellm_sends_an_older_claude_its_budget_and_no_temperature(fake_litellm: FakeLiteLLM) -> None:
    body = _litellm(fake_litellm, "anthropic/claude-sonnet-4-5-20250929")
    assert body["thinking"] == BUDGETED["thinking"]
    assert "temperature" not in body and "output_config" not in body


def test_litellm_sends_any_other_model_what_it_did(fake_litellm: FakeLiteLLM) -> None:
    unbudgeted = _litellm(fake_litellm, "gpt-4.1")
    assert unbudgeted["temperature"] == 0.0
    assert "thinking" not in unbudgeted and "output_config" not in unbudgeted
    budgeted = _litellm(fake_litellm, "gemini/gemini-2.5-pro")  # a budget model that isn't Claude keeps its temperature
    assert budgeted["thinking"] == BUDGETED["thinking"] and budgeted["temperature"] == 0.0


def test_valar_sends_glm_its_budget_and_its_temperature(http: FakeHTTP) -> None:
    http.reply = lambda url, body: valar_reply({"type": "text", "text": "ok"})
    client = ValarClient(api_key="test-key", base_url="https://valar.test")
    converse(MESSAGES, client=client, model_id="valar:zai-org/GLM-5.3", temperature=0.0, thinking_budget=BUDGET,
             effort=EFFORT)  # fmt: skip
    body = http.posts[-1]["json"]
    assert body["thinking"] == BUDGETED["thinking"]
    assert body["temperature"] == 0.0
    assert "output_config" not in body


# --------------------------------------------------------------------------- what LiteLLM itself puts on the wire


class _Sent(Exception):
    """Raised by ``_Capture`` instead of sending."""


def _capture() -> tuple[Any, list[tuple[str, dict[str, Any]]]]:
    """A LiteLLM HTTP client that records each request's URL and JSON body instead of sending it."""
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    sent: list[tuple[str, dict[str, Any]]] = []

    class Capture(HTTPHandler):  # type: ignore[misc]
        def post(self, url: str, data: Any = None, json: Any = None, **kwargs: Any) -> Any:  # noqa: A002
            sent.append((url, _decoded(data) if data is not None else json))
            raise _Sent

    return Capture(), sent


def _decoded(data: str | bytes) -> dict[str, Any]:
    decoded: dict[str, Any] = json.loads(data)
    return decoded


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        # Anthropic's Messages API: thinking and output_config at the top of the body.
        ("anthropic/claude-opus-4-7", lambda body: body),
        # Bedrock Converse: in additionalModelRequestFields, as the Bedrock client sends them.
        ("bedrock/us.anthropic.claude-opus-4-7", lambda body: body["additionalModelRequestFields"]),
    ],
)
def test_litellm_puts_adaptive_thinking_and_the_effort_on_the_wire(
    model: str, fields: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    aws = {"AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test", "AWS_REGION": "us-east-1"}
    for name, value in aws.items():
        monkeypatch.setenv(name, value)
    http_client, sent = _capture()
    client = LiteLLMClient(client=http_client, api_key="test-key")
    with pytest.raises(ModelCallError):
        converse(MESSAGES, client=client, model_id=f"litellm:{model}", temperature=0.0, thinking_budget=BUDGET,
                 effort=EFFORT, retries=1)  # fmt: skip
    _, body = sent[-1]
    on_wire = fields(body)
    assert on_wire["thinking"] == {"type": "adaptive"}
    assert on_wire["output_config"] == {"effort": EFFORT}
    assert "budget_tokens" not in json.dumps(body)
    assert "temperature" not in json.dumps(body)
