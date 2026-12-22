"""Valar as a Bedrock Converse stand-in for the web-evals judge (``valar:<model>`` refs).

``ValarClient.converse`` takes and returns Bedrock Converse shapes, so every judge path that
calls ``converse`` (grading and the verifier's tool loop)
runs unchanged against Valar's Anthropic Messages endpoint. ``requests`` only, like
the evidence page readers, so it runs the same on any host.

API key resolution: the one passed in, else ``VALAR_API_KEY`` env.

Completion window (``X-Valar-Completion-Window``): ``WEB_EVALS_VALAR_WINDOW`` env, default
``standard`` (cheaper than ``asap``; up to a minute in Valar's queue). ``asap`` is
the realtime tier; ``flex`` is cheaper still.

Every call streams (``stream: true``). On ``asap`` Valar's timeout then applies per streamed
chunk; on every other window a request still has 5 minutes in all, and a long generation
(reasoning included, 15-22k output tokens) can run past it. Such a timeout
is marked ``timed_out`` so ``converse`` sends the retry on ``asap``
(``after_timeout``) rather than into the same limit. The streamed events are folded back
into the one Messages payload a synchronous call returns.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from typing import Any

import requests
from pydantic import ValidationError

from web_evals.clients.common import PerThreadSession, env_host, env_key, error_type_for_status, retry_after_s
from web_evals.clients.models.base import (
    CHUNK_TIMEOUT_S,
    CallSettings,
    ModelClient,
    ModelUnavailableError,
    ProviderCallError,
)
from web_evals.clients.models.payloads import (
    ConverseReply,
    ConverseUsage,
    MessagesBlock,
    MessagesReply,
    MessagesText,
    MessagesThinking,
    MessagesToolUse,
    shape_problems,
)
from web_evals.clients.models.shapes import (
    EPHEMERAL,
    StreamedBlocks,
    converse_response,
    has_cache_point,
    host_tools,
    json_schema_of,
    reasoning_block,
    reasoning_of,
    system_text,
    temperature_field,
    tool_input,
    tool_result_texts,
)
from web_evals.errors import ErrorType

_BASE_URL_ENV = "VALAR_BASE_URL"
_DEFAULT_BASE_URL = "https://api.valarhq.ai"
_WINDOW_ENV = "WEB_EVALS_VALAR_WINDOW"
_DEFAULT_WINDOW = "standard"
_FALLBACK_WINDOW = "asap"
_WINDOWS = ("asap", "priority", "standard", "flex")


class ValarError(ProviderCallError):
    """A failed Valar call; ``timed_out`` marks Valar's own timeout (HTTP 504 or a stream ``timeout_error``)."""


def _checked_window(window: str | None) -> str:
    if window not in _WINDOWS:
        raise ModelUnavailableError(f"{_WINDOW_ENV}={window!r} is not one of {_WINDOWS}")
    return window


_KEY_ENV = "VALAR_API_KEY"


def _resolve_api_key() -> str:
    key = env_key(_KEY_ENV)
    if not key:
        raise ModelUnavailableError(f"A valar: model needs {_KEY_ENV}")
    return key


def _to_messages_block(block: dict[str, Any]) -> dict[str, Any] | None:
    if "text" in block:
        return {"type": "text", "text": block["text"]}
    if "toolUse" in block:
        tu = block["toolUse"]
        return {"type": "tool_use", "id": tu["toolUseId"], "name": tu["name"], "input": tu["input"]}
    if "toolResult" in block:
        tr = block["toolResult"]
        content = [{"type": "text", "text": text} for text in tool_result_texts(tr)]
        return {
            "type": "tool_result",
            "tool_use_id": tr["toolUseId"],
            "content": content,
            "is_error": tr.get("status") == "error",
        }
    if (reasoning := reasoning_of(block)) is not None:
        return {"type": "thinking", "thinking": reasoning.get("text", ""), "signature": reasoning.get("signature", "")}
    return None


def _to_messages_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages content blocks for Converse ones; a cache point becomes ``cache_control`` on the block before it."""
    out: list[dict[str, Any]] = []
    for block in blocks:
        if "cachePoint" in block:
            if out:
                out[-1] = {**out[-1], "cache_control": EPHEMERAL}
        elif (converted := _to_messages_block(block)) is not None:
            out.append(converted)
    return out


def _to_converse_block(block: MessagesBlock) -> dict[str, Any] | None:
    if isinstance(block, MessagesText):
        return {"text": block.text}
    if isinstance(block, MessagesToolUse):
        return {"toolUse": {"toolUseId": block.id, "name": block.name, "input": block.input or {}}}
    if isinstance(block, MessagesThinking):
        # Kept so a tool loop sends the model its own reasoning back; ConverseReply.text leaves it out.
        return reasoning_block(block.thinking, block.signature)
    return None


def to_messages_request(
    *,
    modelId: str,
    messages: list[dict[str, Any]],
    inferenceConfig: dict[str, Any],
    system: list[dict[str, Any]] | None = None,
    toolConfig: dict[str, Any] | None = None,
    outputConfig: dict[str, Any] | None = None,
    additionalModelRequestFields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Anthropic Messages body for a Bedrock Converse request whose ``modelId`` is Valar's model name (no ``valar:``
    prefix); a reply schema goes as ``output_config.format``, the version's thinking as ``thinking`` (and an effort as
    ``output_config.effort``)."""
    body: dict[str, Any] = {
        "model": modelId,
        "max_tokens": int(inferenceConfig["maxTokens"]),
        "messages": [{"role": m["role"], "content": _to_messages_blocks(m["content"])} for m in messages],
    }
    body.update(temperature_field(inferenceConfig))
    if system:
        # A marked system prompt goes as blocks: only a block can carry cache_control.
        body["system"] = _to_messages_blocks(system) if has_cache_point(system) else system_text(system)
    if toolConfig:
        body["tools"] = host_tools(
            toolConfig, lambda name, description, schema: {"name": name, "description": description,
                                                            "input_schema": schema}
        )  # fmt: skip
    fields = additionalModelRequestFields or {}
    if thinking := fields.get("thinking"):
        body["thinking"] = thinking
    output = dict(fields.get("output_config") or {})
    if outputConfig and (spec := json_schema_of(outputConfig)):
        output["format"] = {"type": "json_schema", "schema": spec[1]}
    if output:
        body["output_config"] = output
    return body


def to_converse_response(reply: MessagesReply) -> ConverseReply:
    """Bedrock Converse reply for an Anthropic Messages reply."""
    usage = reply.usage
    return converse_response(
        [b for b in map(_to_converse_block, reply.content) if b is not None],
        reply.stop_reason,
        ConverseUsage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_input_tokens,
            cache_write_tokens=usage.cache_creation_input_tokens,
        ),
        served=reply.model,
    )


# A Messages stream's delta types: the block field each one adds to, and where the delta holds its piece.
_DELTAS = {
    "text_delta": ("text", "text"),
    "thinking_delta": ("thinking", "thinking"),
    "signature_delta": ("signature", "signature"),
    "input_json_delta": ("input", "partial_json"),
}


def collect_stream(lines: Iterable[str]) -> MessagesReply:
    """The Messages reply a synchronous call would return, from a stream's SSE ``data:`` lines.

    Text, thinking (and its signature) and tool-input JSON arrive as deltas per content block (``StreamedBlocks``);
    ``message_delta`` carries the stop reason and the final usage. A stream that reports an error, or ends before
    ``message_stop``, raises a transient ``ValarError``; one whose reply is out of shape raises pydantic's
    ``ValidationError`` (a ``ValueError``).
    """
    message: dict[str, Any] = {}
    blocks = StreamedBlocks()
    done = False
    for line in lines:
        if not line.startswith("data:"):
            continue
        event = json.loads(line[len("data:") :])
        kind = event.get("type")
        if kind == "message_start":
            message = dict(event.get("message") or {})
        elif kind == "content_block_start":
            blocks.open(event["index"], dict(event["content_block"]))
        elif kind == "content_block_delta" and (known := _DELTAS.get(event["delta"]["type"])):
            field, key = known
            blocks.add(event["index"], field, event["delta"][key])
        elif kind == "message_delta":
            message.update(event.get("delta") or {})
            message["usage"] = {**(message.get("usage") or {}), **(event.get("usage") or {})}
        elif kind == "message_stop":
            done = True
        elif kind == "error":
            raise _stream_error(event.get("error") or {})
    if not done:
        raise ValarError("Valar stream ended before message_stop", error_type=ErrorType.PROVIDER_TRANSIENT)
    cut_off = message.get("stop_reason") == "max_tokens"
    message["content"] = [_finished(block, fields, cut_off) for block, fields in blocks.joined()]
    return MessagesReply.model_validate(message)


def _stream_error(error: dict[str, Any]) -> ValarError:
    return ValarError(
        f"Valar stream error: {json.dumps(error)[:300]}",
        error_type=ErrorType.PROVIDER_TRANSIENT,
        timed_out=error.get("type") == "timeout_error",
    )


def _finished(block: dict[str, Any], fields: dict[str, str], cut_off: bool) -> dict[str, Any]:
    """A Messages block with its streamed fields: text added to what it started with, tool input decoded."""
    for field, text in fields.items():
        if field == "input":
            block["input"] = tool_input(text, cut_off)
        else:
            block[field] = block.get(field, "") + text
    return block


class ValarClient(ModelClient):
    """Bedrock-runtime look-alike: ``converse(**kwargs)`` over Valar ``POST /v1/messages``.

    One request per call; ``calls.converse`` owns retries and asking a cut-off reply again, and
    classifies a ``ValarError`` by its ``error_type``. Safe to share across threads: each thread posts on its
    own ``requests`` session (a session is never shared across threads).
    """

    provider = "valar"
    _session = PerThreadSession()

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        timeout_s: float = CHUNK_TIMEOUT_S,
        window: str | None = None,
        call_settings: CallSettings | None = None,
    ) -> None:
        """``base_url`` and ``window`` replace those of ``call_settings`` (the environment's by default).

        Raises:
            ModelUnavailableError: no key, or a window Valar doesn't have.
        """
        settings = call_settings or self.read_call_settings()
        if "valar" not in settings.hosts:  # given without a host (only a window, say): the configured one
            settings = settings.model_copy(update={"hosts": {**settings.hosts, **self.read_call_settings().hosts}})
        if base_url:
            settings = settings.model_copy(update={"hosts": {"valar": base_url.rstrip("/")}})
        if window:
            settings = settings.model_copy(update={"window": window})
        super().__init__(settings)
        self._key = api_key or _resolve_api_key()
        self._window = _checked_window(settings.window)
        self._base = settings.hosts["valar"]
        self._timeout = timeout_s

    @classmethod
    def create(
        cls, model_id: str, *, api_key: str | None = None, call_settings: CallSettings | None = None
    ) -> ValarClient:
        return cls(api_key, call_settings=call_settings)

    def usage_id(self, model_id: str, *, after_timeout: bool = False) -> str:
        """The model id for the default window, ``<id>@<window>`` otherwise: Valar prices each window differently."""
        window = self._window_for(after_timeout)
        return model_id if window == _DEFAULT_WINDOW else f"{model_id}@{window}"

    @classmethod
    def key_label(cls, model_id: str) -> str:
        return _KEY_ENV

    @classmethod
    def read_call_settings(cls) -> CallSettings:
        """The Valar host calls go to (``VALAR_BASE_URL``, else Valar's own) and the completion window, checked when a
        client is made."""
        return CallSettings(
            hosts={"valar": env_host(_BASE_URL_ENV, _DEFAULT_BASE_URL)},
            window=(os.environ.get(_WINDOW_ENV) or _DEFAULT_WINDOW).strip().lower(),
            fallback_window=_FALLBACK_WINDOW,
        )

    def converse(self, request: dict[str, Any], *, after_timeout: bool = False) -> ConverseReply:
        """Sent on the client's completion window; a retry after Valar's timeout on the fallback window."""
        body = to_messages_request(**{**request, "modelId": self.host_model(request["modelId"])})
        return to_converse_response(self._post(body, self._window_for(after_timeout)))

    def _window_for(self, after_timeout: bool) -> str:
        # Off asap a long reply can outrun Valar's 5-minute request limit, and the same request would time out
        # again: the remaining attempts go to asap (realtime).
        return _FALLBACK_WINDOW if after_timeout else self._window

    def _post(self, body: dict[str, Any], window: str) -> MessagesReply:
        try:
            # ``timeout`` bounds the wait between streamed chunks, not the whole generation.
            with self._session.post(
                f"{self._base}/v1/messages",
                json={**body, "stream": True},
                headers={"Authorization": f"Bearer {self._key}", "X-Valar-Completion-Window": window},
                timeout=self._timeout,
                stream=True,
            ) as resp:
                if resp.status_code != 200:
                    raise ValarError(
                        f"Valar HTTP {resp.status_code}: {resp.text[:300]}",
                        error_type=error_type_for_status(resp.status_code),
                        timed_out=resp.status_code == 504,
                        retry_after=retry_after_s(resp.headers),
                    )
                # Split bytes, then decode: decoded lines are split by str.splitlines, which also
                # breaks on U+2028 and similar characters inside the model's text and cuts the JSON.
                try:
                    return collect_stream(line.decode("utf-8") for line in resp.iter_lines())
                except ValidationError as e:  # a reply out of shape, named without its text
                    raise ValarError(
                        f"Valar reply out of shape: {shape_problems(e)}"[:300], error_type=ErrorType.PROVIDER_TRANSIENT
                    ) from e
                except (ValueError, KeyError, TypeError) as e:  # a line that isn't JSON, or not an event's shape
                    raise ValarError(
                        f"Valar stream unreadable: {type(e).__name__}: {e}"[:300],
                        error_type=ErrorType.PROVIDER_TRANSIENT,
                    ) from e
        except requests.RequestException as e:
            raise ValarError(f"Valar request failed: {e}", error_type=ErrorType.PROVIDER_TRANSIENT) from e
