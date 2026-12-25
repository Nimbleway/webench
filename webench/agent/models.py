"""The models behind the agent loop, each as a ``ModelSession``: Anthropic's Messages API, OpenAI's Responses API, and
Amazon Bedrock's Converse API, on each arm (``arms.py``).

The settings are those of the runs this reproduces and are part of the loop's version (``prompt.LOOP_VERSION``);
``tests/data/agent/arm_payloads.json`` pins the requests of the ``alone`` and ``native`` arms. The vendors end a
conversation differently, and each rule is kept as it was:

- Claude is done unless it stopped to use the tool. A turn that paused (``pause_turn``: a long built-in search) is
  sent again to let it finish, up to ``PAUSE_TURNS`` calls in all, as one turn.
- GPT is done when a turn holds no function call.
- A Bedrock model is done unless it stopped to use the tool.

Three things differ on purpose from the runs this reproduces, which ``AGENTS.md`` lists with the reasons: a Claude
turn still paused after its last resend is a failed turn, not an answer; GPT's built-in searches are counted by the
action that is billed; and a Bedrock model is asked for no more output than its model card allows.

The SDK clients are passed in and read by attribute, so this file imports no SDK at module level.
"""

import asyncio
import importlib
import json
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from webench.agent.arms import BEDROCK_MODELS, BEDROCK_REGION, Arm, check_arm, model_vendor, openai_base_model
from webench.agent.loop import ModelReply, ModelSession, ToolRequest, ToolResult, TurnFailed
from webench.agent.prompt import TOOL_ARGUMENT
from webench.agent.served import DIRECT, Served

CLAUDE_MAX_TOKENS = 16_000
CLAUDE_ALONE_MAX_TOKENS = 4_000  # alone, except the models in CLAUDE_ALONE_LONG, which get CLAUDE_MAX_TOKENS
CLAUDE_ALONE_LONG = ("opus", "haiku")
PAUSE_TURNS = 5
GPT_MAX_OUTPUT_TOKENS = 12_000
# Low effort is part of the published reasoning-model requests. Other Responses models use the provider default.
GPT_LOW_EFFORT_MODELS = frozenset(
    {
        "o1",
        "o3",
        "o3-mini",
        "o4-mini",
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-nano",
        "gpt-5.1",
        "gpt-5.1-mini",
        "gpt-5.1-codex",
        "gpt-5.2",
        "gpt-5.4",
        "gpt-5.4-mini",
        "gpt-5.4-nano",
        "gpt-5.5",
        "gpt-5.6",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-6-sol",
        "gpt-6-astra",
        "gpt-6-luna",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6.3-astra",
    }
)
BEDROCK_MAX_TOKENS = 16_000
# Under BEDROCK_MAX_TOKENS where the model's Bedrock model card gives a smaller "Max output tokens" (read
# 2026-12-10): Nova Pro 10K, and 8K for Gemma 3 27B, MiniMax M2.5 and Qwen3 235B. The published runs asked those
# three for 16,000. gpt-oss-120b's is 16K and Mistral Large 3's 32K; Grok 4.7's and Kimi K3.1's cards give none below.
BEDROCK_MAX_TOKENS_BY_MODEL = {"nova-pro": 10_000, "gemma-3-27b": 8_000, "minimax-m2.5": 8_000, "qwen3-235b": 8_000}
BEDROCK_READ_TIMEOUT_S = 600
BEDROCK_RETRIES = {"max_attempts": 6, "mode": "adaptive"}
GPT_NATIVE_TOOLS = [{"type": "web_search"}]
GPT_SEARCH_CALL = "web_search_call"
GPT_BILLED_ACTIONS = (None, "search")  # of a web search call: a search is billed; open_page and find_in_page aren't
BOTO3_MISSING = (
    "boto3 isn't installed in this worker's environment, and Bedrock models are called with it: add a pinned boto3 "
    "to requirements in the agent settings file"
)
KEY_NAMES = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


class MissingKey(RuntimeError):
    """A model's vendor has no credentials in the environment. The message names what to set."""


class MissingPackage(RuntimeError):
    """A model's vendor SDK isn't installed in the worker's environment. The message names the package to add."""


class UnfinishedTurn(RuntimeError):
    """A Claude turn still paused (``pause_turn``) after its last resend: whatever text it holds is no answer."""


def claude_native_tools(model: str) -> list[dict[str, Any]]:
    """Claude's built-in web search and web fetch. Haiku takes the basic variants."""
    basic = "haiku" in model
    return [
        {"type": "web_search_20250305" if basic else "web_search_20260209", "name": "web_search", "max_uses": 15},
        {"type": "web_fetch_20250910" if basic else "web_fetch_20260209", "name": "web_fetch", "max_uses": 10},
    ]


def claude_tools(served: Served) -> list[dict[str, Any]]:
    return [{"name": tool.name, "description": tool.description, "input_schema": tool.schema} for tool in served.tools]


def gpt_tools(served: Served) -> list[dict[str, Any]]:
    """A server's tools are sent as not strict: strict, which OpenAI assumes, would make every argument required."""
    strict = {} if served == DIRECT else {"strict": False}
    return [
        {"type": "function", "name": tool.name, "description": tool.description, "parameters": tool.schema, **strict}
        for tool in served.tools
    ]


def bedrock_tools(served: Served) -> dict[str, Any]:
    specs = [
        {"name": tool.name, "description": tool.description, "inputSchema": {"json": tool.schema}}
        for tool in served.tools
    ]
    return {"tools": [{"toolSpec": spec} for spec in specs]}


def claude_settings(model: str, arm: Arm, served: Served = DIRECT) -> tuple[list[dict[str, Any]], int]:
    """Claude's tools and ``max_tokens`` on ``arm``."""
    if arm == "webrouter":
        return claude_tools(served), CLAUDE_MAX_TOKENS
    if arm == "native":
        return claude_native_tools(model), CLAUDE_MAX_TOKENS
    long = any(name in model for name in CLAUDE_ALONE_LONG)
    return [], CLAUDE_MAX_TOKENS if long else CLAUDE_ALONE_MAX_TOKENS


def _tools(tools: Sequence[Any]) -> dict[str, Any]:
    """The ``tools`` argument, left out when there are none (the alone arm sends no tool at all)."""
    return {"tools": list(tools)} if tools else {}


class ClaudeSession:
    """A conversation over ``client.messages.create``: the whole message list is sent each turn."""

    def __init__(
        self, client: Any, model: str, prompt: str, *, arm: Arm = "webrouter", served: Served = DIRECT
    ) -> None:
        self.client = client
        self.model = model
        self.tools, self.max_tokens = claude_settings(model, arm, served)
        self.told = {"system": served.instructions} if served.instructions else {}
        self.messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]

    async def turn(self, results: Sequence[ToolResult] | None) -> ModelReply:
        if results is not None:
            content = [{"type": "tool_result", "tool_use_id": result.id, "content": result.text} for result in results]
            self.messages.append({"role": "user", "content": content})
        tokens_in = tokens_out = searches = 0
        sent = self.messages
        for _ in range(PAUSE_TURNS):
            try:
                reply = await self.client.messages.create(
                    model=self.model, max_tokens=self.max_tokens, messages=sent, **self.told, **_tools(self.tools)
                )
            except Exception as error:
                if tokens_in or tokens_out or searches:  # the paused calls before this one were billed
                    raise TurnFailed(error, tokens_in, tokens_out, searches) from error
                raise
            tokens_in += reply.usage.input_tokens
            tokens_out += reply.usage.output_tokens
            server = getattr(reply.usage, "server_tool_use", None)
            searches += getattr(server, "web_search_requests", 0) or 0
            if reply.stop_reason != "pause_turn":
                break
            sent = [*sent, {"role": "assistant", "content": reply.content}]
        else:  # every call paused: the text so far is a search half done, which must not pass as the answer
            unfinished = UnfinishedTurn(
                f"{self.model} was still searching (pause_turn) after {PAUSE_TURNS} calls of one turn"
            )
            raise TurnFailed(unfinished, tokens_in, tokens_out, searches)
        text = "".join(block.text for block in reply.content if getattr(block, "type", "") == "text")
        uses = [block for block in reply.content if getattr(block, "type", "") == "tool_use"]
        requests = [
            _tool_request(block.id, getattr(block, "name", ""), block.input or {})
            for block in (uses if reply.stop_reason == "tool_use" else [])
        ]
        if requests:
            self.messages.append({"role": "assistant", "content": reply.content})
        return ModelReply(text, requests, tokens_in, tokens_out, searches)


class GptSession:
    """A conversation over ``client.responses.create``: each turn sends only the tool results, chained to the turn
    before by its response id."""

    def __init__(
        self, client: Any, model: str, prompt: str, *, arm: Arm = "webrouter", served: Served = DIRECT
    ) -> None:
        self.client = client
        self.model = model
        self.prompt = prompt
        tools: dict[Arm, list[dict[str, Any]]] = {
            "webrouter": gpt_tools(served),
            "native": GPT_NATIVE_TOOLS,
            "alone": [],
        }
        self.tools = tools[arm]
        # sent every turn: a response chained to the one before doesn't carry its instructions over
        self.told = {"instructions": served.instructions} if served.instructions else {}
        base = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", openai_base_model(model))
        self.low_effort = base in GPT_LOW_EFFORT_MODELS
        self.previous_id: str | None = None

    async def turn(self, results: Sequence[ToolResult] | None) -> ModelReply:
        if results is None:
            sent: dict[str, Any] = {"input": self.prompt}
        else:
            outputs = [{"type": "function_call_output", "call_id": r.id, "output": r.text} for r in results]
            sent = {"previous_response_id": self.previous_id, "input": outputs}
        reply = await self.client.responses.create(
            model=self.model,
            max_output_tokens=GPT_MAX_OUTPUT_TOKENS,
            **({"reasoning": {"effort": "low"}} if self.low_effort else {}),
            **self.told,
            **_tools(self.tools),
            **sent,
        )
        self.previous_id = reply.id
        calls = [item for item in reply.output if getattr(item, "type", "") == "function_call"]
        searches = _billable_searches(reply)
        requests = [_gpt_request(call) for call in calls]
        return ModelReply(reply.output_text, requests, reply.usage.input_tokens, reply.usage.output_tokens, searches)


class BedrockSession:
    """A conversation over Bedrock's ``converse`` (a blocking call, run in a thread): the whole message list is sent
    each turn. On the webrouter arm the web tool goes in ``toolConfig`` (``arms.check_arm`` lets only the models
    that can call a tool this way onto that arm); Bedrock models have no built-in search."""

    def __init__(
        self, client: Any, model: str, prompt: str, *, arm: Arm = "webrouter", served: Served = DIRECT
    ) -> None:
        self.client = client
        self.model = model
        self.tool_config = bedrock_tools(served) if arm == "webrouter" else None
        self.told: dict[str, Any] = {"system": [{"text": served.instructions}]} if served.instructions else {}
        self.messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": prompt}]}]

    async def turn(self, results: Sequence[ToolResult] | None) -> ModelReply:
        if results is not None:
            content = [{"toolResult": {"toolUseId": r.id, "content": [{"text": r.text}]}} for r in results]
            self.messages.append({"role": "user", "content": content})
        extra: dict[str, Any] = {"toolConfig": self.tool_config} if self.tool_config else {}
        reply = await asyncio.to_thread(
            self.client.converse,
            modelId=BEDROCK_MODELS[self.model],
            messages=list(self.messages),
            inferenceConfig={"maxTokens": BEDROCK_MAX_TOKENS_BY_MODEL.get(self.model, BEDROCK_MAX_TOKENS)},
            **self.told,
            **extra,
        )
        blocks = reply["output"]["message"]["content"]
        text = "".join(block.get("text", "") for block in blocks).strip()
        uses = (
            [block["toolUse"] for block in blocks if "toolUse" in block]
            if reply.get("stopReason") == "tool_use"
            else []
        )
        requests = [_tool_request(use["toolUseId"], use.get("name", ""), use.get("input") or {}) for use in uses]
        if requests:
            self.messages.append({"role": "assistant", "content": blocks})
        usage = reply["usage"]
        return ModelReply(text, requests, usage["inputTokens"], usage["outputTokens"])


def _billable_searches(reply: Any) -> int:
    """Use the provider's billable count, including zero. Older replies only expose output actions."""
    usage = getattr(reply, "tool_usage", None)
    search = usage.get("web_search") if isinstance(usage, Mapping) else getattr(usage, "web_search", None)
    count = search.get("num_requests") if isinstance(search, Mapping) else getattr(search, "num_requests", None)
    if type(count) is int and count >= 0:
        return count
    return sum(_billed_search(item) for item in reply.output)


def _billed_search(item: Any) -> bool:
    """Whether a Responses output item is a built-in web search OpenAI bills: a ``web_search_call`` whose action is
    a search. Opening a page and finding text in one are the same item type and aren't billed. A call that names no
    action counts, so a reply shaped as before actions existed is never under-counted."""
    if getattr(item, "type", "") != GPT_SEARCH_CALL:
        return False
    action = getattr(item, "action", None)
    kind = action.get("type") if isinstance(action, dict) else getattr(action, "type", None)
    return kind in GPT_BILLED_ACTIONS


def _tool_request(call_id: str, tool: str, arguments: Mapping[str, Any]) -> ToolRequest:
    return ToolRequest(call_id, str(arguments.get(TOOL_ARGUMENT, "")), tool, arguments)


def _gpt_request(call: Any) -> ToolRequest:
    """A function call's request; its raw arguments as the request when they aren't a JSON object."""
    tool = getattr(call, "name", "")
    try:
        parsed = json.loads(call.arguments)
    except json.JSONDecodeError:
        parsed = None
    return (
        _tool_request(call.call_id, tool, parsed)
        if isinstance(parsed, dict)
        else ToolRequest(call.call_id, call.arguments, tool)
    )


def new_session(clients: Mapping[str, Any], model: str, arm: str, prompt: str, served: Served = DIRECT) -> ModelSession:
    """Start a conversation on the model's arm, with ``served``'s tools on the webrouter one. Reject unsupported
    providers and arms before opening a client."""
    checked = check_arm(model, arm)
    vendor = model_vendor(model)
    if vendor == "anthropic":
        return ClaudeSession(clients[vendor], model, prompt, arm=checked, served=served)
    if vendor == "bedrock":
        return BedrockSession(clients[vendor], model, prompt, arm=checked, served=served)
    assert vendor == "openai"  # check_arm has resolved a supported provider
    return GptSession(clients[vendor], model, prompt, arm=checked, served=served)


def missing_model_keys(models: Iterable[str], env: Mapping[str, str]) -> tuple[str, ...]:
    """The key names these models' vendors need that aren't set in ``env``. Bedrock's aren't checked here: its
    credentials come from AWS's own chain, which the worker's client reads."""
    needed = {KEY_NAMES[vendor] for model in models if (vendor := model_vendor(model)) in KEY_NAMES}
    return tuple(sorted(name for name in needed if not env.get(name, "").strip()))


def open_client(
    vendor: str, *, env: Mapping[str, str] = os.environ, import_module: Callable[[str], Any] = importlib.import_module
) -> Any:
    """The vendor's SDK client, with its credentials from the environment. MissingKey names what to set when there
    are none; MissingPackage names boto3 when a Bedrock model is asked for in an environment without it (it is no
    package of webench's own: the agent settings file's requirements install it). The SDKs are imported here only."""
    if vendor == "bedrock":
        try:
            boto3 = import_module("boto3")
        except ModuleNotFoundError as error:
            if error.name != "boto3":
                raise
            raise MissingPackage(BOTO3_MISSING) from error
        if boto3.Session().get_credentials() is None:
            raise MissingKey(
                "Bedrock models need AWS credentials from the standard chain (AWS_ACCESS_KEY_ID and "
                "AWS_SECRET_ACCESS_KEY, AWS_PROFILE, or a role); none were found"
            )
        config = import_module("botocore.config").Config(read_timeout=BEDROCK_READ_TIMEOUT_S, retries=BEDROCK_RETRIES)
        region = env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION") or BEDROCK_REGION
        return boto3.client("bedrock-runtime", region_name=region, config=config)
    key = KEY_NAMES[vendor]
    if not env.get(key):
        raise MissingKey(f"{key} is not set: {vendor} models need it")
    if vendor == "anthropic":
        return import_module("anthropic").AsyncAnthropic()
    return import_module("openai").AsyncOpenAI()


class Clients(dict[str, Any]):
    """The SDK clients by vendor, each made the first time a model of that vendor is asked: a run with no Claude
    model needs no Anthropic key."""

    def __missing__(self, vendor: str) -> Any:
        self[vendor] = open_client(vendor)
        return self[vendor]
