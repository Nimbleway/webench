"""The agent's arms: the model alone, the model with its own built-in web search, and the model with WebRouter.

The request each arm sends is pinned by golden payloads (``tests/data/agent/arm_payloads.json``): the keyword
arguments of every SDK call one question made through the scripts the published model-lift chart was run with, with
the prompt replaced by ``{prompt}``. A Claude native answer there takes two calls: its search turn paused once.
"""

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.agent_fakes import LIMITS, FakeClock, FakeRouter
from webench.agent import arms, prompt
from webench.agent.loop import ToolResult, TurnFailed, answer, attempt
from webench.agent.models import (
    PAUSE_TURNS,
    BedrockSession,
    MissingKey,
    MissingPackage,
    UnfinishedTurn,
    new_session,
    open_client,
)
from webench.agent.web import WebTool

PAYLOADS = json.loads((Path(__file__).parent / "data" / "agent" / "arm_payloads.json").read_text())
PROMPT = "Who won?\n\n(Asked as of 2026-01-02.)"
# Where a request differs on purpose from the published runs': they asked these Bedrock models for 16,000 output
# tokens, over the 8K each one's Bedrock model card gives as its most. The goldens stay as the runs sent them.
OVER_THE_DOCUMENTED_CAP = {"gemma-3-27b.alone": 8_000, "minimax-m2.5.alone": 8_000, "qwen3-235b.alone": 8_000}
ASSISTANT = "<assistant content>"
NS = SimpleNamespace


class Recorder:
    """An SDK method: replies in order and keeps a copy of the keyword arguments of each call."""

    def __init__(self, api: str, replies: list[Any], calls: list[dict[str, Any]]) -> None:
        self.api, self.replies, self.calls = api, replies, calls

    async def __call__(self, **kwargs: Any) -> Any:
        return self._record(kwargs)

    def sync(self, **kwargs: Any) -> Any:
        return self._record(kwargs)

    def _record(self, kwargs: dict[str, Any]) -> Any:
        self.calls.append({"api": self.api, "kwargs": _plain(kwargs)})
        return self.replies.pop(0)


def _plain(value: Any) -> Any:
    """The arguments as JSON: an SDK reply's content block (a namespace here) as the goldens write it."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, SimpleNamespace):
        return ASSISTANT
    if isinstance(value, str):
        return value.replace(PROMPT, "{prompt}")
    return value


def claude_reply(stop: str, searches: int = 0, tokens: tuple[int, int] = (100, 10)) -> Any:
    usage = NS(input_tokens=tokens[0], output_tokens=tokens[1], server_tool_use=NS(web_search_requests=searches))
    return NS(content=[NS(type="text", text="ans")], stop_reason=stop, usage=usage)


def gpt_reply(*kinds: str, tokens: tuple[int, int] = (1, 1)) -> Any:
    """A Responses reply of these output items. ``web_search_call:open_page`` is a web search call whose action is
    opening a page; a bare ``web_search_call`` has no action, as older replies had."""
    output = [
        NS(type=kind.split(":")[0], action=NS(type=kind.split(":")[1])) if ":" in kind else NS(type=kind)
        for kind in kinds
    ]
    return NS(id="r1", output_text="ans", output=output, usage=NS(input_tokens=tokens[0], output_tokens=tokens[1]))


def bedrock_reply(*blocks: dict[str, Any], stop: str = "end_turn") -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": list(blocks) or [{"text": "ans"}]}},
        "stopReason": stop,
        "usage": {"inputTokens": 5, "outputTokens": 1},
    }


def clients(calls: list[dict[str, Any]], *, native: bool) -> dict[str, Any]:
    claude = [claude_reply("pause_turn", 2), claude_reply("end_turn", 1)] if native else [claude_reply("end_turn")]
    gpt = [gpt_reply("web_search_call", "message") if native else gpt_reply("message")]
    return {
        "anthropic": NS(messages=NS(create=Recorder("anthropic.messages.create", claude, calls))),
        "openai": NS(responses=NS(create=Recorder("openai.responses.create", gpt, calls))),
        "bedrock": NS(converse=Recorder("bedrock.converse", [bedrock_reply()], calls).sync),
    }


@pytest.mark.parametrize("key", sorted(PAYLOADS))
async def test_each_arm_sends_the_request_the_published_runs_sent(key: str) -> None:
    model, arm = key.rsplit(".", 1)
    calls: list[dict[str, Any]] = []
    session = new_session(clients(calls, native=arm == "native"), model, arm, PROMPT)
    reply = await session.turn(None)
    published = json.loads(json.dumps(PAYLOADS[key]["calls"]))
    if key in OVER_THE_DOCUMENTED_CAP:
        assert published[0]["kwargs"]["inferenceConfig"] == {"maxTokens": 16_000}
        published[0]["kwargs"]["inferenceConfig"] = {"maxTokens": OVER_THE_DOCUMENTED_CAP[key]}
    assert calls == published
    assert list(reply.requests) == []


@pytest.mark.parametrize(
    ("model", "most"),
    [
        ("gemma-3-27b", 8_000),
        ("minimax-m2.5", 8_000),
        ("qwen3-235b", 8_000),
        ("nova-pro", 10_000),
        ("gpt-oss-120b", 16_000),
        ("mistral-large-3", 16_000),
        ("grok-4.7", 16_000),
        ("kimi-k3.1", 16_000),
    ],
)
async def test_a_bedrock_model_is_never_asked_for_more_output_than_its_model_card_allows(model: str, most: int) -> None:
    calls: list[dict[str, Any]] = []
    await new_session(clients(calls, native=False), model, "alone", PROMPT).turn(None)
    assert calls[0]["kwargs"]["inferenceConfig"] == {"maxTokens": most}


class NoClients(dict[str, Any]):
    """Clients that must not be asked for: opening one is where a job starts to cost."""

    def __missing__(self, vendor: str) -> Any:
        raise AssertionError(f"the {vendor} client was opened")


@pytest.mark.parametrize("model", ["gemma-3-27b", "minimax-m2.5", "mistral-large-3", "gpt-oss-120b"])
def test_webrouter_on_a_bedrock_model_with_no_tool_calling_is_refused_naming_both(model: str) -> None:
    with pytest.raises(arms.NoToolCalling, match=rf"{model}.*webrouter"):
        arms.check_arm(model, "webrouter")
    with pytest.raises(arms.NoToolCalling):
        new_session(NoClients(), model, "webrouter", PROMPT)
    assert arms.check_arm(model, "alone") == "alone"


@pytest.mark.parametrize("model", ["nova-pro", "grok-4.7", "kimi-k3.1", "qwen3-235b"])
def test_a_bedrock_model_with_tool_calling_answers_on_the_webrouter_arm(model: str) -> None:
    assert arms.check_arm(model, "webrouter") == "webrouter"
    assert isinstance(new_session(clients([], native=False), model, "webrouter", PROMPT), BedrockSession)


def test_every_bedrock_model_says_whether_it_can_call_a_tool() -> None:
    assert set(arms.BEDROCK_MODELS) >= arms.BEDROCK_TOOL_CALLING


async def test_alone_sends_no_tool_and_the_loop_ends_after_one_turn() -> None:
    calls: list[dict[str, Any]] = []
    session = new_session(clients(calls, native=False), "claude-sonnet-5-5", "alone", PROMPT)
    router = FakeRouter()
    made = await attempt(session, WebTool(router, max_calls=10, clock=FakeClock()), LIMITS)
    assert "tools" not in calls[0]["kwargs"]
    assert (made.text, len(made.turns), made.calls, router.asked) == ("ans", 1, [], [])


async def test_a_paused_claude_search_turn_is_one_turn_with_every_call_counted() -> None:
    calls: list[dict[str, Any]] = []
    session = new_session(clients(calls, native=True), "claude-sonnet-5-5", "native", PROMPT)
    reply = await session.turn(None)
    assert (reply.tokens_in, reply.tokens_out, reply.searches) == (200, 20, 3)
    assert len(calls) == 2


async def test_gpt_counts_each_web_search_call_of_a_native_answer() -> None:
    calls: list[dict[str, Any]] = []
    session = new_session(clients(calls, native=True), "gpt-6.1-sol", "native", PROMPT)
    assert (await session.turn(None)).searches == 1


async def test_gpt_counts_the_searches_it_is_billed_for_not_the_pages_it_opened() -> None:
    reply = gpt_reply(
        "web_search_call:search",
        "web_search_call:open_page",
        "web_search_call:find_in_page",
        "web_search_call:search",
        "web_search_call",
        "message",
    )
    client = NS(responses=NS(create=Recorder("openai.responses.create", [reply], [])))
    session = new_session({"openai": client}, "gpt-6.1-sol", "native", PROMPT)
    assert (await session.turn(None)).searches == 3


def paused_client(replies: list[Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    return {"anthropic": NS(messages=NS(create=Recorder("anthropic.messages.create", replies, calls)))}, calls


async def test_a_claude_turn_still_paused_after_its_last_call_is_no_answer_and_its_spend_is_kept() -> None:
    made_clients, calls = paused_client([claude_reply("pause_turn", 1) for _ in range(PAUSE_TURNS)])
    session = new_session(made_clients, "claude-sonnet-5-5", "native", PROMPT)
    with pytest.raises(TurnFailed) as failed:
        await session.turn(None)
    assert isinstance(failed.value.error, UnfinishedTurn) and "claude-sonnet-5-5" in str(failed.value.error)
    spent = (failed.value.tokens_in, failed.value.tokens_out, failed.value.searches)
    assert spent == (100 * PAUSE_TURNS, 10 * PAUSE_TURNS, PAUSE_TURNS)
    assert len(calls) == PAUSE_TURNS


async def test_an_unfinished_claude_answer_is_not_ok_and_is_not_asked_again() -> None:
    opened: list[int] = []

    def session() -> Any:
        opened.append(1)
        made_clients, _ = paused_client([claude_reply("pause_turn", 1) for _ in range(PAUSE_TURNS)])
        return new_session(made_clients, "claude-sonnet-5-5", "native", PROMPT)

    limits = dataclasses.replace(LIMITS, search_fee_usd=0.01)
    made = await answer(session, WebTool(FakeRouter(), max_calls=10, clock=FakeClock()), limits, sleep=None)
    assert (made.ok, made.text, len(opened)) == (False, "", 1)
    assert made.error is not None and made.error.startswith("UnfinishedTurn: ")
    (turn,) = made.turns
    assert (turn.tokens_in, turn.tokens_out, turn.searches) == (100 * PAUSE_TURNS, 10 * PAUSE_TURNS, PAUSE_TURNS)
    assert turn.cost_usd == pytest.approx(PAUSE_TURNS * ((100 * 2.0 + 10 * 10.0) / 1e6 + 0.01))


async def test_a_claude_turn_that_fails_after_a_pause_keeps_what_the_paused_calls_cost() -> None:
    made_clients, _ = paused_client([claude_reply("pause_turn", 2)])  # the resend finds no reply left: it raises
    session = new_session(made_clients, "claude-sonnet-5-5", "native", PROMPT)
    limits = dataclasses.replace(LIMITS, search_fee_usd=0.01)
    made = await attempt(session, WebTool(FakeRouter(), max_calls=10, clock=FakeClock()), limits)
    assert made.text == "" and made.error is not None and made.error.startswith("IndexError: ")
    (turn,) = made.turns
    assert (turn.tokens_in, turn.tokens_out, turn.searches) == (100, 10, 2)
    assert turn.cost_usd == pytest.approx((100 * 2.0 + 10 * 10.0) / 1e6 + 2 * 0.01)


async def test_a_claude_turn_that_fails_on_its_first_call_spent_nothing() -> None:
    made_clients, _ = paused_client([])
    session = new_session(made_clients, "claude-sonnet-5-5", "native", PROMPT)
    made = await attempt(session, WebTool(FakeRouter(), max_calls=10, clock=FakeClock()), LIMITS)
    assert made.error is not None and made.error.startswith("IndexError: ")
    assert [(turn.tokens_in, turn.tokens_out, turn.cost_usd) for turn in made.turns] == [(0, 0, 0.0)]


async def test_a_native_answer_costs_its_tokens_and_the_vendors_fee_per_search() -> None:
    calls: list[dict[str, Any]] = []
    session = new_session(clients(calls, native=True), "claude-sonnet-5-5", "native", PROMPT)
    limits = dataclasses.replace(LIMITS, search_fee_usd=0.01)
    made = await attempt(session, WebTool(FakeRouter(), max_calls=10, clock=FakeClock()), limits)
    (turn,) = made.turns
    assert turn.searches == 3
    assert turn.cost_usd == pytest.approx((200 * 2.0 + 20 * 10.0) / 1e6 + 3 * 0.01)


def test_the_native_fee_is_the_vendors_published_one() -> None:
    assert arms.search_fee_usd("claude-sonnet-5-5", "native") == 0.01
    assert arms.search_fee_usd("gpt-6.1-sol", "native") == 0.01
    assert arms.search_fee_usd("claude-sonnet-5-5", "alone") == 0.0
    assert arms.search_fee_usd("claude-sonnet-5-5", "webrouter") == 0.0


@pytest.mark.parametrize(
    ("model", "vendor"),
    [("claude-sonnet-5-5", "anthropic"), ("gpt-6.1-sol", "openai"), ("o3", "openai"), ("nova-pro", "bedrock")],
)
def test_whose_api_serves_a_model(model: str, vendor: str) -> None:
    assert arms.model_vendor(model) == vendor


def test_an_unknown_arm_names_the_arm_and_the_model() -> None:
    with pytest.raises(arms.UnknownArm, match=r"'search'.*gpt-6\.1-sol.*alone, native, webrouter"):
        arms.check_arm("gpt-6.1-sol", "search")


@pytest.mark.parametrize("model", ["gpt-6.1-terra", "gpt-6.2-sol", "gpt-5.6-luna"])
def test_other_gpt_models_from_the_published_runs_can_use_native_search(model: str) -> None:
    assert arms.check_arm(model, "native") == "native"


@pytest.mark.parametrize(
    "model", ["nova-pro", "grok-4.7", "deepseek-chat", "gpt-oss-120b", "ft:o4-mini-2025-04-16:org:task:id"]
)
def test_native_on_a_model_with_no_built_in_search_is_refused_naming_both(model: str) -> None:
    with pytest.raises(arms.NoNativeSearch, match=rf"{model}.*native"):
        arms.check_arm(model, "native")
    with pytest.raises(arms.NoNativeSearch):
        new_session(NoClients(), model, "native", PROMPT)


@pytest.mark.parametrize("arm", arms.ARMS)
def test_each_arm_has_its_own_prompt_and_prompt_hash(arm: arms.Arm) -> None:
    assert "{q}" in prompt.arm_prompt(arm)
    assert len({prompt.prompt_sha256(each) for each in arms.ARMS}) == len(arms.ARMS)


def test_the_webrouter_arms_prompt_and_hash_are_unchanged() -> None:
    assert prompt.arm_prompt("webrouter") == prompt.AGENT_PROMPT
    assert prompt.prompt_sha256("webrouter") == prompt.prompt_sha256() == prompt.PROMPT_SHA256


def test_the_alone_and_native_prompts_are_the_published_runs() -> None:
    assert prompt.arm_prompt("alone").startswith("Answer the question as well as you can from what you know.")
    assert prompt.arm_prompt("native").startswith("Answer the question. Use your web search tool")
    assert prompt.prompt_sha256("alone") == prompt.ALONE_PROMPT_SHA256
    assert prompt.prompt_sha256("native") == prompt.NATIVE_PROMPT_SHA256


async def test_a_bedrock_model_calls_the_web_tool_through_converse_tool_use() -> None:
    calls: list[dict[str, Any]] = []
    first = bedrock_reply(
        {"text": "Looking."}, {"toolUse": {"toolUseId": "t1", "input": {"request": "a"}}}, stop="tool_use"
    )
    client = NS(converse=Recorder("bedrock.converse", [first, bedrock_reply({"text": " Done. "})], calls).sync)
    session = BedrockSession(client, "nova-pro", PROMPT, arm="webrouter")
    reply = await session.turn(None)
    assert [(request.id, request.request) for request in reply.requests] == [("t1", "a")]
    assert calls[0]["kwargs"]["toolConfig"] == {
        "tools": [
            {
                "toolSpec": {
                    "name": prompt.TOOL_NAME,
                    "description": prompt.TOOL_DESCRIPTION,
                    "inputSchema": {"json": prompt.TOOL_SCHEMA},
                }
            }
        ]
    }
    done = await session.turn([ToolResult("t1", "result a")])
    assert done.text == "Done." and list(done.requests) == []
    assert calls[1]["kwargs"]["messages"][1:] == [
        {"role": "assistant", "content": first["output"]["message"]["content"]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "content": [{"text": "result a"}]}}]},
    ]


class FakeModules:
    """``importlib.import_module`` over fake SDK modules; keeps what each client was made with."""

    def __init__(self, credentials: object | None = "creds", missing: tuple[str, ...] = ()) -> None:
        self.made: list[tuple[str, dict[str, Any]]] = []
        self.credentials = credentials
        self.missing = missing

    def __call__(self, name: str) -> Any:
        def maker(label: str) -> Any:
            def make(*args: Any, **kwargs: Any) -> str:
                self.made.append((label, kwargs))
                return label

            return make

        modules = {
            "anthropic": NS(AsyncAnthropic=maker("anthropic")),
            "openai": NS(AsyncOpenAI=maker("openai")),
            "boto3": NS(Session=lambda: NS(get_credentials=lambda: self.credentials), client=maker("bedrock")),
            "botocore.config": NS(Config=lambda **kwargs: ("config", kwargs)),
        }
        if name in self.missing:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return modules[name]


@pytest.mark.parametrize(("vendor", "key"), [("anthropic", "ANTHROPIC_API_KEY"), ("openai", "OPENAI_API_KEY")])
def test_a_missing_key_fails_naming_it(vendor: str, key: str) -> None:
    with pytest.raises(MissingKey, match=key):
        open_client(vendor, env={}, import_module=FakeModules())
    assert open_client(vendor, env={key: "x" * 20}, import_module=FakeModules()) == vendor


def test_bedrock_uses_the_standard_aws_credentials_and_fails_naming_them_when_there_are_none() -> None:
    with pytest.raises(MissingKey, match="AWS credentials"):
        open_client("bedrock", env={}, import_module=FakeModules(credentials=None))
    modules = FakeModules()
    assert open_client("bedrock", env={}, import_module=modules) == "bedrock"
    ((label, made),) = modules.made
    assert (label, made["region_name"]) == ("bedrock", arms.BEDROCK_REGION)
    assert open_client("bedrock", env={"AWS_REGION": "eu-west-1"}, import_module=modules) == "bedrock"
    assert modules.made[-1][1]["region_name"] == "eu-west-1"


def test_bedrock_with_no_boto3_installed_fails_naming_the_package_to_add() -> None:
    with pytest.raises(MissingPackage, match=r"boto3.*requirements"):
        open_client("bedrock", env={}, import_module=FakeModules(missing=("boto3",)))


@pytest.mark.parametrize("reported", [0, 4])
async def test_gpt_uses_reported_billable_requests_even_when_the_search_actions_differ(reported: int) -> None:
    reply = gpt_reply("web_search_call:search", "message")
    reply.tool_usage = NS(web_search=NS(num_requests=reported))
    client = NS(responses=NS(create=Recorder("openai.responses.create", [reply], [])))
    session = new_session({"openai": client}, "gpt-6.1-sol", "native", PROMPT)
    assert (await session.turn(None)).searches == reported


@pytest.mark.parametrize("arm", ["alone", "webrouter"])
def test_unknown_provider_is_refused_before_opening_a_client(arm: arms.Arm) -> None:
    with pytest.raises(ValueError, match=rf"deepseek-chat.*{arm}"):
        new_session(NoClients(), "deepseek-chat", arm, PROMPT)


@pytest.mark.parametrize(("arm", "tool"), [("alone", None), ("native", "web_search"), ("webrouter", "function")])
async def test_astra_sends_the_tool_for_its_arm(arm: str, tool: str | None) -> None:
    calls: list[dict[str, Any]] = []
    await new_session(clients(calls, native=arm == "native"), "gpt-6.3-astra", arm, PROMPT).turn(None)
    (call,) = calls
    assert call["api"] == "openai.responses.create" and call["kwargs"]["model"] == "gpt-6.3-astra"
    if tool is None:
        assert "tools" not in call["kwargs"]
    else:
        assert [t["type"] for t in call["kwargs"]["tools"]] == [tool]


@pytest.mark.parametrize("arm", ["alone", "webrouter"])
@pytest.mark.parametrize(
    ("model", "low_effort"),
    [
        ("gpt-4.1", False),
        ("gpt-4o-mini", False),
        ("gpt-5.5-2026-04-23", True),
        ("gpt-5.6", True),
        ("gpt-5.6-sol", True),
        ("ft:gpt-4.1-2025-04-14:org:task:id", False),
        ("ft:o4-mini-2025-04-16:org:task:id", True),
    ],
)
async def test_openai_request_uses_the_model_id_and_its_supported_parameters(
    model: str, arm: str, low_effort: bool
) -> None:
    calls: list[dict[str, Any]] = []
    await new_session(clients(calls, native=False), model, arm, PROMPT).turn(None)
    (call,) = calls
    kwargs = call["kwargs"]
    assert call["api"] == "openai.responses.create" and kwargs["model"] == model
    if low_effort:
        assert kwargs["reasoning"] == {"effort": "low"}
    else:
        assert "reasoning" not in kwargs
    if arm == "alone":
        assert "tools" not in kwargs
    else:
        assert [tool["type"] for tool in kwargs["tools"]] == ["function"]
