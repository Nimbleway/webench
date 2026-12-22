"""Any LiteLLM model as a Bedrock Converse stand-in for the judge (``litellm:<model>`` refs).

Same contract as ``ValarClient``: ``converse(request)`` takes and returns Bedrock Converse shapes, one attempt per
call, and raises ``LiteLLMError`` with an ``error_type`` that ``calls.converse`` retries on. The call settings match
Valar's, so a model on another provider is asked the same way:

- ``max_tokens`` is the version's cap plus the same reasoning headroom (``calls``), never above the model's own output
  limit when LiteLLM knows it; a reply cut off at ``max_tokens`` is asked once more with more room before it fails;
- temperature as the version sets it (0 for scoring), except where ``calls.converse`` leaves it out for a thinking
  Claude (Anthropic allows only the default). Nothing else is dropped: a model that refuses a setting (the OpenAI
  reasoning models allow no temperature but 1) fails the run with a clear message, so every score was asked for the
  same way;
- streamed, with the same time allowed between chunks (``base.CHUNK_TIMEOUT_S``).

Thinking: the version's setting for the call, as the model takes it (``ModelClient.thinking_control``): Claude 4.6
and newer get adaptive thinking at the version's effort (``thinking={"type": "adaptive"}`` and
``output_config={"effort": ...}``, which LiteLLM sends to Anthropic and Bedrock as they are, and no temperature); older
Claude and any model LiteLLM sends a ``thinking`` budget to get the version's budget (``thinking``). Any other model
thinks by the provider's default, or by ``WEB_EVALS_REASONING_EFFORT`` (``low``/``medium``/``high``) and
``WEB_EVALS_MAX_THINKING_TOKENS`` when set, which results record (``settings.thinking``); a call the version's setting
is sent with sends neither.
Keys come from LiteLLM's own environment variables (``OPENROUTER_API_KEY``, ``OPENAI_API_KEY``, ...). Any other
OpenAI-compatible host is ``openai/<model>`` with ``JUDGE_API_BASE`` (its URL) and ``JUDGE_API_KEY``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from web_evals.clients.common import error_type_for_status, raised_by_host, retry_after_of
from web_evals.clients.models import catalog
from web_evals.clients.models.base import (
    CHUNK_TIMEOUT_S,
    CallSettings,
    ModelClient,
    ModelUnavailableError,
    ProviderCallError,
)
from web_evals.clients.models.payloads import (
    END_TURN,
    ChatPromptDetails,
    ChatReply,
    ChatUsage,
    ConverseReply,
    ConverseUsage,
    shape_problems,
)
from web_evals.clients.models.shapes import (
    EPHEMERAL,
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
from web_evals.errors import RESULT_ERROR_CHARS, ErrorType

_STOP_REASONS = {"length": "max_tokens", "tool_calls": "tool_use", "function_call": "tool_use"}


class LiteLLMError(ProviderCallError):
    """A failed LiteLLM call."""


# Providers whose credentials come from the environment's own config (AWS profiles or instance roles, Google ADC) or
# that need none (a local server): LiteLLM's env-var check would report keys they don't need.
_ENVIRONMENT_CREDENTIALS = frozenset(
    {"bedrock", "sagemaker", "sagemaker_chat", "vertex_ai", "ollama", "ollama_chat", "lm_studio", "hosted_vllm"}
)


def _missing_keys(model_id: str) -> list[str]:
    """The env vars LiteLLM needs for ``model_id`` and doesn't find: none when ``JUDGE_API_KEY`` is set or the
    provider takes its credentials from the environment's own config."""
    if os.environ.get("JUDGE_API_KEY"):
        return []
    litellm = catalog.import_litellm()
    model = LiteLLMClient.host_model(model_id)
    try:
        provider = litellm.get_llm_provider(model)[1]
    except Exception:  # noqa: BLE001 — a model LiteLLM can't place: its env check says what is missing
        provider = None
    if provider in _ENVIRONMENT_CREDENTIALS:
        return []
    found = litellm.validate_environment(model=model)
    return [str(k) for k in found.get("missing_keys") or []]


def _text(blocks: list[dict[str, Any]]) -> str:
    return "".join(b["text"] for b in blocks if "text" in b)


def _cache_marked(entry: dict[str, Any]) -> dict[str, Any]:
    """A chat message with LiteLLM's ``cache_control`` mark on its last content part."""
    content = entry["content"]
    parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
    return {**entry, "content": [*parts[:-1], {**parts[-1], "cache_control": EPHEMERAL}]}


def _to_chat_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for message in messages:
        blocks = message["content"]
        if message["role"] == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": _text(blocks) or None}
            calls = [
                {
                    "id": b["toolUse"]["toolUseId"],
                    "type": "function",
                    "function": {"name": b["toolUse"]["name"], "arguments": json.dumps(b["toolUse"]["input"])},
                }
                for b in blocks
                if "toolUse" in b
            ]
            if calls:
                entry["tool_calls"] = calls
            # Signed thinking goes back to the model that wrote it (Anthropic needs it in a tool loop).
            thinking = [
                {"type": "thinking", "thinking": r.get("text", ""), "signature": r["signature"]}
                for b in blocks
                if (r := reasoning_of(b) or {}).get("signature")
            ]
            if thinking:
                entry["thinking_blocks"] = thinking
            out.append(entry)
            continue
        for b in blocks:
            if "toolResult" in b:
                result = b["toolResult"]
                content = "".join(tool_result_texts(result))
                out.append({"role": "tool", "tool_call_id": result["toolUseId"], "content": content})
        text = _text(blocks)
        if text:
            out.append({"role": "user", "content": text})
        if has_cache_point(blocks):
            # One Converse user message can become several chat messages (tool results, then text): mark the last.
            out[-1] = _cache_marked(out[-1])
    return out


def _api_base() -> str | None:
    """The OpenAI-compatible host every LiteLLM call goes to (``JUDGE_API_BASE``), or None for the provider's own."""
    return os.environ.get("JUDGE_API_BASE") or None


_OPENROUTER_PROVIDERS_ENV = "WEB_EVALS_OPENROUTER_PROVIDERS"


def _openrouter_routing() -> dict[str, Any]:
    """The provider routing an ``openrouter/`` model is sent with: the upstream providers named in
    ``WEB_EVALS_OPENROUTER_PROVIDERS`` (comma-separated, in order), with no fallback to others and only to providers
    that take every parameter sent. Empty: OpenRouter picks the provider per call, so two calls of one run can be
    served by different hosts (and quantizations) of the same model."""
    order = [p.strip() for p in (os.environ.get(_OPENROUTER_PROVIDERS_ENV) or "").split(",") if p.strip()]
    return {"order": order, "allow_fallbacks": False, "require_parameters": True} if order else {}


def _served_model(reply: ChatReply) -> str | None:
    """What the host says served the call: its model name, the upstream provider (OpenRouter) and the backend
    fingerprint (OpenAI's ``system_fingerprint``), when it gives them."""
    if not reply.model:
        return None
    headers = reply.hidden_params.get("additional_headers") or {}
    provider = reply.provider or headers.get("llm_provider-x-openrouter-provider")
    fingerprint = reply.system_fingerprint
    return reply.model + (f" via {provider}" if provider else "") + (f" ({fingerprint})" if fingerprint else "")


def _thinking_settings() -> dict[str, str]:
    """The thinking settings a LiteLLM call sends: the environment's, or none (the provider's default)."""
    names = {"WEB_EVALS_REASONING_EFFORT": "reasoning_effort", "WEB_EVALS_MAX_THINKING_TOKENS": "max_thinking_tokens"}
    return {key: value for env, key in names.items() if (value := os.environ.get(env))}


def to_chat_request(
    *,
    modelId: str,
    messages: list[dict[str, Any]],
    inferenceConfig: dict[str, Any],
    system: list[dict[str, Any]] | None = None,
    toolConfig: dict[str, Any] | None = None,
    outputConfig: dict[str, Any] | None = None,
    additionalModelRequestFields: dict[str, Any] | None = None,
    thinking: Mapping[str, str] | None = None,
    routing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """``litellm.completion`` arguments for a Bedrock Converse request whose ``modelId`` is LiteLLM's model name (no
    ``litellm:`` prefix), sent with the client's ``thinking`` and OpenRouter ``routing`` settings. A reply schema goes
    as a strict ``response_format``; the request's thinking (``thinking``, and ``output_config`` for an effort) as
    LiteLLM's params of those names, in place of the client's ``thinking`` settings."""
    chat = _to_chat_messages(messages)
    if system:
        entry = {"role": "system", "content": system_text(system)}
        chat.insert(0, _cache_marked(entry) if has_cache_point(system) else entry)
    body: dict[str, Any] = {
        "model": modelId,
        "messages": chat,
        "max_tokens": int(inferenceConfig["maxTokens"]),
    }
    body.update(temperature_field(inferenceConfig))
    if toolConfig:
        body["tools"] = host_tools(
            toolConfig,
            lambda name, description, schema: {
                "type": "function",
                "function": {"name": name, "description": description, "parameters": schema},
            },
        )
    if outputConfig and (spec := json_schema_of(outputConfig)):
        name, schema = spec
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": name, "schema": schema, "strict": True},
        }
    if modelId.startswith("openrouter/") and routing:
        body["extra_body"] = {"provider": dict(routing)}
    fields = additionalModelRequestFields or {}
    if thinking_asked := fields.get("thinking"):
        body["thinking"] = thinking_asked
        if "output_config" in fields:
            body["output_config"] = fields["output_config"]
        return body
    thinking = thinking or {}
    if "reasoning_effort" in thinking:
        body["reasoning_effort"] = thinking["reasoning_effort"]
    if "max_thinking_tokens" in thinking:
        body["thinking"] = {"type": "enabled", "budget_tokens": int(thinking["max_thinking_tokens"])}
    return body


def to_converse_response(response: Any) -> ConverseReply:
    """Bedrock Converse reply for a LiteLLM ``ModelResponse``.

    Raises:
        pydantic.ValidationError: a response out of shape (no choice, a tool call without a name).
        json.JSONDecodeError: a tool call's arguments that aren't JSON.
    """
    reply = ChatReply.model_validate(response, from_attributes=True)
    choice = reply.choices[0]
    message = choice.message
    content: list[dict[str, Any]] = [
        reasoning_block(block.thinking, block.signature)
        for block in message.thinking_blocks or []
        if block.type == "thinking"
    ]
    if not content and message.reasoning_content:
        content.append(reasoning_block(message.reasoning_content, ""))
    if message.content:
        content.append({"text": message.content})
    for call in message.tool_calls or []:
        arguments = tool_input(call.function.arguments or "{}", choice.finish_reason == "length")
        content.append({"toolUse": {"toolUseId": call.id, "name": call.function.name, "input": arguments}})
    return converse_response(
        content,
        _STOP_REASONS.get(choice.finish_reason or "", END_TURN),
        _converse_usage(reply.usage or ChatUsage()),
        served=_served_model(reply),
    )


def _converse_usage(usage: ChatUsage) -> ConverseUsage:
    details = usage.prompt_tokens_details or ChatPromptDetails()
    # Some providers report cache writes only among the prompt details.
    cache_write = usage.cache_creation_input_tokens or details.cache_creation_tokens or details.cache_write_tokens
    # LiteLLM's prompt_tokens counts the cached tokens too; Converse's inputTokens (Valar's, Bedrock's) does not.
    return ConverseUsage(
        input_tokens=max(usage.prompt_tokens - details.cached_tokens - cache_write, 0),
        output_tokens=usage.completion_tokens,
        cache_read_tokens=details.cached_tokens,
        cache_write_tokens=cache_write,
    )


def _billed_usage(response: Any) -> ConverseUsage | None:
    """The usage of a response whose reply is out of shape, when its usage itself can be read."""
    try:
        return _converse_usage(ChatUsage.model_validate(response.usage, from_attributes=True))
    except (AttributeError, ValidationError):
        return None


# LiteLLM reports a missing key as a 500 from some providers; no retry can fix it.
_MISSING_KEY_MARKERS = ("missing credentials", "api_key client option must be set", "no api key provided")
# Whose exceptions are the host's (LiteLLM's own and the SDKs it calls through); any other is a bug of ours.
_HOST_PACKAGES = ("litellm", "openai", "httpx", "httpcore")


def _classify(exc: Exception) -> ErrorType:
    """``provider_transient`` for throttling, 5xx, timeouts and dropped connections; ``provider_rejected`` for a
    request refused for what it holds (too long for the model, invalid); else fatal."""
    if any(marker in str(exc).lower() for marker in _MISSING_KEY_MARKERS):
        return ErrorType.PROVIDER_FATAL
    return error_type_for_status(getattr(exc, "status_code", None))


class LiteLLMClient(ModelClient):
    """Bedrock-runtime look-alike over ``litellm.completion``: one request per call (``calls.converse`` owns
    retries and asking a cut-off reply again). Holds no session, so threads can share it."""

    provider = "litellm"

    def __init__(
        self,
        *,
        timeout_s: float = CHUNK_TIMEOUT_S,
        call_settings: CallSettings | None = None,
        **completion_kwargs: Any,
    ) -> None:
        super().__init__(call_settings)
        self._timeout = timeout_s
        # Extra ``litellm.completion`` arguments, such as ``api_base`` or ``api_key`` (tests: ``mock_response``).
        # JUDGE_API_BASE / JUDGE_API_KEY point every call at one OpenAI-compatible host unless passed here.
        host = {"api_base": self.call_settings.api_base, "api_key": os.environ.get("JUDGE_API_KEY") or None}
        self._extra = {**{k: v for k, v in host.items() if v}, **completion_kwargs}

    @classmethod
    def create(
        cls, model_id: str, *, api_key: str | None = None, call_settings: CallSettings | None = None
    ) -> LiteLLMClient:
        if missing := _missing_keys(model_id):
            raise ModelUnavailableError(f"{model_id} needs {', '.join(missing)} (or JUDGE_API_KEY)")
        return cls(call_settings=call_settings)

    def takes_reply_schema(self, model_id: str) -> bool:
        """Only a model LiteLLM's list says takes a JSON-Schema ``response_format``; LiteLLM sends it in that host's
        form."""
        return catalog.takes_reply_schema(self.catalog_name(model_id))

    @classmethod
    def catalog_name(cls, model_id: str) -> str:
        return cls.host_model(model_id)

    @classmethod
    def key_label(cls, model_id: str) -> str:
        return ", ".join(_missing_keys(model_id)) or "the LiteLLM provider's key or JUDGE_API_KEY"

    @classmethod
    def read_call_settings(cls) -> CallSettings:
        return CallSettings(api_base=_api_base(), thinking=_thinking_settings(), routing=_openrouter_routing())

    def converse(self, request: dict[str, Any], *, after_timeout: bool = False) -> ConverseReply:
        sent = self.call_settings
        request = {**request, "modelId": self.host_model(request["modelId"])}
        body = to_chat_request(**request, thinking=sent.thinking, routing=sent.routing)
        response = self._complete(body)
        try:
            return to_converse_response(response)
        except (json.JSONDecodeError, ValidationError) as e:  # asked again; the reply was still billed
            problem = (
                f"a reply out of shape: {shape_problems(e)}"
                if isinstance(e, ValidationError)
                else f"a tool call whose arguments aren't JSON: {e}"
            )
            raise LiteLLMError(
                f"{body['model']} sent {problem}"[:RESULT_ERROR_CHARS],
                error_type=ErrorType.PROVIDER_TRANSIENT,
                usage=_billed_usage(response),
            ) from e

    def _complete(self, body: dict[str, Any]) -> Any:
        litellm = catalog.import_litellm()
        try:
            stream = litellm.completion(
                **body,
                **self._extra,
                stream=True,
                stream_options={"include_usage": True},
                timeout=self._timeout,
                stream_timeout=self._timeout,
                num_retries=0,
                drop_params=False,
            )
            response = litellm.stream_chunk_builder(list(stream), messages=body["messages"])
        except Exception as e:  # noqa: BLE001 — the host's are classified for converse's retries
            if not raised_by_host(e, _HOST_PACKAGES):
                raise  # a bug of ours (the stream fold, a bad argument): never retried as a host's blip
            if isinstance(e, litellm.UnsupportedParamsError):
                # Never drop a setting to make a model fit: a score asked for differently isn't the same score.
                raise LiteLLMError(
                    f"{body['model']} refuses a setting web-evals sends to every model, so it can't be the judge "
                    f"(web-evals never drops a setting): {e}"[:RESULT_ERROR_CHARS],
                    error_type=ErrorType.PROVIDER_FATAL,
                ) from e
            raise LiteLLMError(
                f"{body['model']} call failed: {e}"[:RESULT_ERROR_CHARS],
                error_type=_classify(e),
                retry_after=retry_after_of(e),
            ) from e
        if response is None or not getattr(response, "choices", None):
            raise LiteLLMError(f"{body['model']} returned an empty stream", error_type=ErrorType.PROVIDER_TRANSIENT)
        return response
