"""Bedrock Converse shapes: the requests ``calls.converse`` builds, which the non-Bedrock clients translate
(``valar_client``, ``litellm_client``), and the pieces every client builds its ``ConverseReply`` from (``payloads``)."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from web_evals.clients.models.payloads import ConverseMessage, ConverseOutput, ConverseReply, ConverseUsage

# A Converse prompt-cache checkpoint: the request up to here is cached (``calls.converse`` places them).
CACHE_POINT: dict[str, Any] = {"cachePoint": {"type": "default"}}
# What a cache point becomes on an Anthropic-style host (Valar's Messages endpoint, LiteLLM's ``cache_control``).
EPHEMERAL: dict[str, str] = {"type": "ephemeral"}


def output_config(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    """A Converse ``outputConfig`` asking for a reply that is JSON of ``schema``. Bedrock takes it as it is; Valar
    and LiteLLM send it in their own form."""
    return {
        "textFormat": {"type": "json_schema", "structure": {"jsonSchema": {"schema": json.dumps(schema), "name": name}}}
    }


def thinking_fields(budget: int) -> dict[str, Any]:
    """A Converse ``additionalModelRequestFields`` capping the model's thinking at ``budget`` tokens (0: none), in
    Anthropic's form, which Bedrock passes to a Claude model as it is; Valar and LiteLLM send it as their
    ``thinking``."""
    return {"thinking": {"type": "disabled"} if budget <= 0 else {"type": "enabled", "budget_tokens": budget}}


def effort_fields(effort: str) -> dict[str, Any]:
    """A Converse ``additionalModelRequestFields`` asking for adaptive thinking at ``effort`` (``low`` to ``max``), in
    Anthropic's form for Claude 4.6 and newer, which Bedrock passes to the model as it is; Valar and LiteLLM send it as
    their ``thinking`` and ``output_config``."""
    return {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}


def thinking_budget_of(request: dict[str, Any]) -> int:
    """The thinking budget a Converse request asks for (``thinking_fields``): its ``budget_tokens``, 0 when it turns
    thinking off, asks for none or asks for an effort (``effort_fields``)."""
    thinking = (request.get("additionalModelRequestFields") or {}).get("thinking") or {}
    return int(thinking.get("budget_tokens") or 0)


def with_cache_points(kwargs: dict[str, Any]) -> dict[str, Any]:
    """``kwargs`` with prompt-cache points: after the system prompt (or the tools, without one; the host caches
    tools, then system, then messages) and after the latest message. The caller's messages are not changed."""
    marked = dict(kwargs)
    if "system" in kwargs:
        marked["system"] = [*kwargs["system"], CACHE_POINT]
    else:
        marked["toolConfig"] = {"tools": [*kwargs["toolConfig"]["tools"], CACHE_POINT]}
    *earlier, latest = kwargs["messages"]
    marked["messages"] = [*earlier, {**latest, "content": [*latest["content"], CACHE_POINT]}]
    return marked


def has_cache_point(blocks: list[dict[str, Any]]) -> bool:
    return any("cachePoint" in b for b in blocks)


def without_cache_points(request: dict[str, Any]) -> dict[str, Any]:
    """A Converse request (``converse`` kwargs) with its cache points taken out, for a host that can't take them."""
    out = {
        **request,
        "messages": [{**m, "content": [b for b in m["content"] if "cachePoint" not in b]} for m in request["messages"]],
    }
    if "system" in request:
        out["system"] = [s for s in request["system"] if "cachePoint" not in s]
    if "toolConfig" in request:
        out["toolConfig"] = {
            **request["toolConfig"],
            "tools": [t for t in request["toolConfig"]["tools"] if "toolSpec" in t],
        }
    return out


def json_schema_of(output_config: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """``(name, schema)`` of a Converse ``outputConfig`` that asks for JSON of a schema, else None."""
    spec = ((output_config.get("textFormat") or {}).get("structure") or {}).get("jsonSchema")
    return None if not spec else (str(spec.get("name") or "reply"), json.loads(spec["schema"]))


def system_text(system: list[dict[str, Any]]) -> str:
    """The text of a Converse ``system`` list, as one prompt."""
    return "\n\n".join(s["text"] for s in system if "text" in s)


def tool_result_texts(result: dict[str, Any]) -> list[str]:
    """Each content block of a Converse ``toolResult`` as text (a ``json`` block serialized)."""
    return [c["text"] if "text" in c else json.dumps(c.get("json")) for c in result.get("content") or []]


def tool_specs(tool_config: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """``(name, description, JSON schema)`` of each tool in a Converse ``toolConfig``."""
    return [
        (t["toolSpec"]["name"], t["toolSpec"].get("description", ""), t["toolSpec"]["inputSchema"]["json"])
        for t in tool_config["tools"]
        if "toolSpec" in t
    ]


def temperature_field(inference_config: dict[str, Any]) -> dict[str, Any]:
    """A request's temperature as a host's body field, if it sends one (``calls.converse`` leaves it out for a model
    that allows only its default)."""
    temperature = inference_config.get("temperature")
    return {} if temperature is None else {"temperature": temperature}


def host_tools(
    tool_config: dict[str, Any], shape: Callable[[str, str, dict[str, Any]], dict[str, Any]]
) -> list[dict[str, Any]]:
    """A request's tools in a host's ``shape`` (name, description, input schema), the last marked for prompt caching
    (``cache_control``) when the request marks them, as Anthropic-style hosts read it."""
    tools = [shape(name, description, schema) for name, description, schema in tool_specs(tool_config)]
    if tools and has_cache_point(tool_config["tools"]):
        tools[-1]["cache_control"] = EPHEMERAL
    return tools


def converse_response(
    content: list[dict[str, Any]], stop_reason: str, usage: ConverseUsage, served: str | None = None
) -> ConverseReply:
    """A Converse reply: the assistant's ``content`` blocks, its stop reason and usage, and what the host says served
    the call (``served``), when it says."""
    return ConverseReply(
        output=ConverseOutput(message=ConverseMessage(content=content)),
        stop_reason=stop_reason,
        usage=usage,
        served_model=served,
    )


def reasoning_block(text: str, signature: str | None) -> dict[str, Any]:
    """A Converse reasoning block; a block without a ``signature`` (None) has no signature key."""
    reasoning = {"text": text} if signature is None else {"text": text, "signature": signature}
    return {"reasoningContent": {"reasoningText": reasoning}}


def reasoning_of(block: dict[str, Any]) -> dict[str, Any] | None:
    """The ``reasoningText`` (``text``, ``signature``) of a Converse reasoning block (empty when it has none, such as
    redacted reasoning); None for any other block."""
    if "reasoningContent" not in block:
        return None
    reasoning: dict[str, Any] = block["reasoningContent"].get("reasoningText") or {}
    return reasoning


class StreamedBlocks:
    """A reply's content blocks as a stream sends them: each block opened at its index, then its text fields in
    pieces (deltas), joined once at the end. Shared by the clients that stream (Valar's Messages, Bedrock's
    ConverseStream), each opening blocks and naming fields in its host's form."""

    def __init__(self) -> None:
        self._blocks: dict[int, dict[str, Any]] = {}
        self._parts: defaultdict[int, defaultdict[str, list[str]]] = defaultdict(lambda: defaultdict(list))

    def open(self, index: int, block: dict[str, Any]) -> None:
        """Block ``index`` starts as ``block``; a block already open keeps what it has."""
        self._blocks.setdefault(index, block)

    def __contains__(self, index: object) -> bool:
        return index in self._blocks

    def add(self, index: int, field: str, piece: str) -> None:
        """A piece of block ``index``'s ``field``.

        Raises:
            KeyError: no block is open at ``index`` (a stream out of order).
        """
        if index not in self._blocks:
            raise KeyError(f"a delta for block {index}, which never started")
        self._parts[index][field].append(piece)

    def joined(self) -> list[tuple[dict[str, Any], dict[str, str]]]:
        """Each block in index order, with its fields' pieces joined (only the fields that had pieces)."""
        return [
            (self._blocks[i], {field: "".join(parts) for field, parts in self._parts.get(i, {}).items()})
            for i in sorted(self._blocks)
        ]


def tool_input(raw: str, cut_off: bool) -> Any:
    """A tool call's input from the JSON text the host streamed (empty: no arguments). A reply ``cut_off`` at
    max_tokens can end mid input, so it is kept undecoded: ``calls.converse`` asks again with more room, and a cut-off
    reply's tool calls are never run."""
    return raw if cut_off else json.loads(raw or "{}")
