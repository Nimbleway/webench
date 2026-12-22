"""Every model call the judge makes, whichever client serves it (``refs`` picks the client).

Calls are written in Bedrock Converse shapes (``shapes``: messages, tool use, usage), the one format all three
clients speak. This module retries transient failures, sizes each request and meters token usage (``usage``).
"""

from __future__ import annotations

import time
from typing import Any

from web_evals.clients.common import GaveUp, retry
from web_evals.clients.models import catalog
from web_evals.clients.models.base import ModelClient, ProviderCallError
from web_evals.clients.models.payloads import ConverseReply
from web_evals.clients.models.shapes import (
    effort_fields,
    output_config,
    thinking_budget_of,
    thinking_fields,
    with_cache_points,
    without_cache_points,
)
from web_evals.clients.models.usage import record_usage
from web_evals.errors import ErrorType, ModelCallError
from web_evals.observe import emit, traced, tracing_on

# A reasoning model thinks before it answers, and its thinking counts against max_tokens. A judge version's caps are
# sized for the answer alone, so every call, on every host, gets this much more room, or a reply would be cut off
# mid-thought (and some hosts refuse a tiny cap such as the probe's 5).
REASONING_HEADROOM_TOKENS = 16_000
# A reply cut off at max_tokens is asked again once with this much room before it fails.
ESCALATED_HEADROOM_TOKENS = 48_000
# A probe (a cap of at most PROBE_MAX_TOKENS, such as the 5-token "Reply OK") needs only a little room to think.
PROBE_MAX_TOKENS = 16
PROBE_HEADROOM_TOKENS = 2_000


def _headroom_for(max_tokens: int, *, escalated: bool = False, thinking_budget: int = 0) -> int:
    """The room a call gets beyond its cap: never less than its thinking budget, so the budget is spent on top of
    the answer's own room (a host also refuses a budget that isn't below ``max_tokens``)."""
    if max_tokens <= PROBE_MAX_TOKENS:
        base = PROBE_HEADROOM_TOKENS
    else:
        base = ESCALATED_HEADROOM_TOKENS if escalated else REASONING_HEADROOM_TOKENS
    return max(base, thinking_budget)


_MAX_BACKOFF_SECONDS = 30.0


class ModelCutOffError(ProviderCallError):
    """A reply still cut off at ``max_tokens``. Never fatal: a fatal error stops the whole run, and a long answer
    is a problem with this item, not the setup. With the extra room it is retried like a blip; at the model's own
    output limit (``final``) it is not sent again, since the same request would be cut off again."""

    def __init__(self, message: str, *, final: bool = False) -> None:
        super().__init__(message, error_type=ErrorType.PROVIDER_TRANSIENT)
        self.final = final


def cut_off(resp: ConverseReply, sent: int) -> bool:
    """Whether ``resp``, asked with ``sent`` max tokens, was cut off: the host says so, or its output filled the cap
    (some hosts don't say). One rule for every client."""
    return resp.stop_reason == "max_tokens" or resp.usage.output_tokens >= sent


_SCHEMA_WORDS = ("outputconfig", "output_config", "textformat", "response_format", "json_schema", "structured output")


def _schema_refused(exc: ProviderCallError) -> bool:
    """Whether ``exc`` refused a request for its reply schema (the host names it in its error). A refused schema is
    a request the host can't take, whichever class the client gave the error."""
    return exc.error_type != ErrorType.PROVIDER_TRANSIENT and any(w in str(exc).lower() for w in _SCHEMA_WORDS)


def _cache_refused(exc: ProviderCallError) -> bool:
    """Whether ``exc`` refused a request for its cache points (the host names them in its error)."""
    return exc.error_type == ErrorType.PROVIDER_REJECTED and "cach" in str(exc).lower()


def _without_refused(client: ModelClient, request: dict[str, Any], exc: ProviderCallError) -> dict[str, Any] | None:
    """``request`` without the feature ``exc`` refused (its reply schema or its cache points), which that model's
    later calls on ``client`` go without; None when ``exc`` refused neither."""
    if "outputConfig" in request and _schema_refused(exc):
        client.refused_reply_schema.add(request["modelId"])
        return {k: v for k, v in request.items() if k != "outputConfig"}
    if _cache_refused(exc) and (plain := without_cache_points(request)) != request:
        client.refused_cache_points.add(request["modelId"])
        return plain
    return None


def _without_known_refusals(client: ModelClient, request: dict[str, Any]) -> dict[str, Any]:
    """``request`` without what its model already refused on ``client`` (its reply schema, its cache points), so a
    retry doesn't send it again to be refused again."""
    model_id = request["modelId"]
    if model_id in client.refused_reply_schema and "outputConfig" in request:
        request = {k: v for k, v in request.items() if k != "outputConfig"}
    if model_id in client.refused_cache_points:
        request = without_cache_points(request)
    return request


def _send(client: ModelClient, request: dict[str, Any], after_timeout: bool) -> ConverseReply:
    """One request. A host that refuses a feature of it (its reply schema, its cache points) gets it again at once
    without that one, until it takes the request or refuses it for anything else."""
    while True:
        try:
            return client.converse(request, after_timeout=after_timeout)
        except ProviderCallError as e:
            plain = _without_refused(client, request, e)
            if plain is None:
                raise
            request = plain


def _converse_with_room(
    client: ModelClient, kwargs: dict[str, Any], after_timeout: bool, usage_id: str
) -> ConverseReply:
    """One attempt: the version's cap plus reasoning headroom, no more than the client's model may write, and a
    reply cut off at ``max_tokens`` asked once more with more room, so a score parser never reads a cut-off reply
    (it could take an earlier complete JSON object from it). A probe's reply is used as it is. A cut-off reply's
    tokens are metered (under ``usage_id``) like any other call's."""
    cap = int(kwargs["inferenceConfig"]["maxTokens"])
    budget = thinking_budget_of(kwargs)
    at_limit = "reply hit max_tokens at the model's output limit ({}); asking again would be cut off again"
    name = client.catalog_name(kwargs["modelId"])
    limit = None if name is None else catalog.output_limit(name)
    sent = 0
    for escalated in (False, True):
        wanted = cap + _headroom_for(cap, escalated=escalated, thinking_budget=budget)
        room = min(wanted, limit) if limit else wanted
        if room <= sent:
            raise ModelCutOffError(at_limit.format(sent), final=True)
        sent = room
        request = {**kwargs, "inferenceConfig": {**kwargs["inferenceConfig"], "maxTokens": room}}
        resp = _send(client, request, after_timeout)
        if cap <= PROBE_MAX_TOKENS or not cut_off(resp, room):
            return resp
        record_usage(usage_id, resp.usage, resp.served_model)
        if room < wanted:
            raise ModelCutOffError(at_limit.format(room), final=True)
    raise ModelCutOffError("reply hit max_tokens (truncated) even with extra room")


def _thinking(
    client: ModelClient, model_id: str, budget: int | None, effort: str | None, temperature: float | None
) -> tuple[dict[str, Any] | None, float | None]:
    """The ``additionalModelRequestFields`` a call to ``model_id`` sends for its thinking (None: none), and the
    temperature it may still send: the setting its model takes (``thinking_control``), without a temperature where
    a Claude model refuses one (an effort model always; an older Claude once it thinks)."""
    control = client.thinking_control(model_id)
    if control == "effort":
        return (None if effort is None else effort_fields(effort)), None
    if control == "budget" and budget is not None:
        thinks_on_claude = budget > 0 and catalog.is_claude(model_id)
        return thinking_fields(budget), None if thinks_on_claude else temperature
    return None, temperature


def _trace_call(
    model_id: str, system: str | None, last: dict[str, Any], resp: ConverseReply, *, attempts: int, started: float
) -> None:
    """A call that succeeded, into the answer's trace if it is traced: what it added to the messages and the reply."""
    if tracing_on():
        traced(
            "model_call",
            model=model_id,
            served_as=resp.served_model,
            system=system,
            input=_traced_input(last),
            output=resp.message.content,
            stop_reason=resp.stop_reason,
            usage=resp.usage.model_dump(by_alias=True),
            attempts=attempts,
            seconds=round(time.monotonic() - started, 2),
        )


def _traced_input(message: dict[str, Any]) -> dict[str, Any]:
    """The message a call adds to what was sent before (a tool loop sends its whole history every turn), with each
    tool result's text left out: the trace keeps it once, on its ``tool_call``."""
    content = [
        {"toolResult": {"toolUseId": block["toolResult"]["toolUseId"], "content": "(see its tool_call)"}}
        if "toolResult" in block
        else block
        for block in message.get("content") or []
    ]
    return {**message, "content": content}


def converse(
    messages: list[dict[str, Any]],
    *,
    client: ModelClient,
    model_id: str,
    system: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 2048,
    temperature: float | None = 0.0,
    retries: int = 5,
    output_schema: tuple[str, dict[str, Any]] | None = None,
    thinking_budget: int | None = None,
    effort: str | None = None,
) -> ConverseReply:
    """One Converse call (optionally with tools); returns the reply.

    The model is sent the one thinking setting it takes (``ModelClient.thinking_control``), each client in its host's
    form; None for either means the host's default:

    - ``effort`` (``low`` to ``max``) to a model that thinks by effort (Claude 4.6 and newer), as adaptive thinking
      (``shapes.effort_fields``). Such a call never sends a temperature: Claude 4.7 and newer refuse one, and 4.6
      needs the default once it thinks.
    - ``thinking_budget`` (tokens; 0 turns thinking off) to a model that takes a budget, as
      ``shapes.thinking_fields``. A Claude model thinking on a budget gets no temperature either (Anthropic allows
      only the default, 1). The call's reasoning headroom is never less than the budget.

    ``output_schema`` (``(name, JSON Schema)``) asks the host to hold the reply's text to that schema while the model
    writes it (strict structured output), so a reply can't come back as prose or another shape. Each client sends it
    in its host's form, if it takes one (``takes_reply_schema``); a host that refuses it gets the call again without
    it, and that model's later calls on this client go without one. The caller still checks the reply: a schema the
    host can't enforce is only a request. A call with tools sends none: a schema on a tool loop's turn kept a model
    (GLM-5.3 on Valar) from calling its tools.

    ``temperature=None`` omits it, as does a Claude model that allows only its default (above). Transient
    failures are retried with exponential backoff + jitter; fatal ones (auth, validation,
    missing model) raise at once. Raises ``ModelCallError``; an error that isn't the host's (a client's
    ``ProviderCallError``) is a bug, raised as it is, never retried.

    A call with tools is one turn of a tool loop, which sends its whole history again next turn, so it is marked for
    prompt caching (``with_cache_points``) where the client's model can cache (``takes_cache_points``); each client
    sends the marks in its host's form. A one-off call (a dimension, a stage) is not marked: nothing would read its
    cache. A host that still refuses the marks gets the call again without them, and that model's later calls on this
    client go unmarked.
    """
    kwargs = _request(
        messages, client, model_id, system, tools, max_tokens, temperature, output_schema, thinking_budget, effort
    )
    after_timeout = False
    started = time.monotonic()

    def attempt(n: int) -> ConverseReply:
        usage_id = client.usage_id(model_id, after_timeout=after_timeout)
        resp = _converse_with_room(client, _without_known_refusals(client, kwargs), after_timeout, usage_id)
        record_usage(usage_id, resp.usage, resp.served_model)
        _trace_call(model_id, system, messages[-1], resp, attempts=n, started=started)
        return resp

    def failed(n: int, e: ProviderCallError) -> None:
        nonlocal after_timeout
        if e.usage is not None:  # a reply it couldn't use was still billed: the cost cap counts it
            record_usage(client.usage_id(model_id, after_timeout=after_timeout), e.usage)
        # The same request would hit the host's timeout again: its remaining attempts may go another way.
        after_timeout = after_timeout or e.timed_out
        traced("model_error", model=model_id, attempt=n, error_type=e.error_type.value, error=str(e)[:500])

    def said(n: int, e: ProviderCallError, wait: float) -> None:
        emit("model_retry", model=model_id, attempt=n, error_type=e.error_type.value, wait_s=round(wait, 1),
             error=str(e)[:200])  # fmt: skip

    try:
        # Only a client's ``ProviderCallError`` is the host's; anything else is a bug here, raised as it is.
        return retry(
            attempt,
            catch=ProviderCallError,
            attempts=retries,
            retryable=_retryable,
            cap_s=_MAX_BACKOFF_SECONDS,
            on_failure=failed,
            on_retry=said,
        )
    except GaveUp as gave_up:
        raise _gave_up_error(model_id, gave_up) from gave_up.error


def _gave_up_error(model_id: str, gave_up: GaveUp) -> ModelCallError:
    """The ``ModelCallError`` ``converse`` raises once ``retry`` gave up on ``model_id``."""
    e = gave_up.error
    assert isinstance(e, ProviderCallError)
    if gave_up.exhausted:
        message, error_type = f"failed after {gave_up.attempts} attempts: {e}", ErrorType.PROVIDER_TRANSIENT
    elif e.error_type == ErrorType.PROVIDER_FATAL:
        message, error_type = f"failed (fatal): {e}", e.error_type
    else:
        message, error_type = f"failed: {e}", e.error_type
    return ModelCallError(f"{model_id} converse {message}", error_type=error_type, attempts=gave_up.attempts)


def _request(
    messages: list[dict[str, Any]],
    client: ModelClient,
    model_id: str,
    system: str | None,
    tools: list[dict[str, Any]] | None,
    max_tokens: int,
    temperature: float | None,
    output_schema: tuple[str, dict[str, Any]] | None,
    thinking_budget: int | None,
    effort: str | None,
) -> dict[str, Any]:
    """The Converse request ``converse`` sends, as its docstring says what goes in it."""
    thinking, temperature = _thinking(client, model_id, thinking_budget, effort, temperature)
    inference: dict[str, Any] = {"maxTokens": max_tokens}
    if temperature is not None:
        inference["temperature"] = temperature
    kwargs: dict[str, Any] = {"modelId": model_id, "messages": messages, "inferenceConfig": inference}
    if system:
        kwargs["system"] = [{"text": system}]
    if tools:
        # Must stay on every call once the history contains tool blocks.
        kwargs["toolConfig"] = {"tools": tools}
        if model_id not in client.refused_cache_points and client.takes_cache_points(model_id):
            kwargs = with_cache_points(kwargs)
    if thinking is not None:
        kwargs["additionalModelRequestFields"] = thinking
    if (
        output_schema
        and not tools
        and model_id not in client.refused_reply_schema
        and client.takes_reply_schema(model_id)
    ):
        kwargs["outputConfig"] = output_config(*output_schema)
    return kwargs


def _retryable(e: ProviderCallError) -> bool:
    """A blip, or a cut-off reply that more room may fit; not one cut off at the model's own limit."""
    return e.error_type == ErrorType.PROVIDER_TRANSIENT and not (isinstance(e, ModelCutOffError) and e.final)


def converse_text(
    prompt: str,
    *,
    client: ModelClient,
    model_id: str,
    max_tokens: int = 2048,
    temperature: float | None = 0.0,
    retries: int = 5,
    output_schema: tuple[str, dict[str, Any]] | None = None,
    thinking_budget: int | None = None,
    effort: str | None = None,
) -> str:
    """Run one single-turn Converse call and return concatenated text content."""
    resp = converse(
        [{"role": "user", "content": [{"text": prompt}]}],
        client=client,
        model_id=model_id,
        max_tokens=max_tokens,
        temperature=temperature,
        retries=retries,
        output_schema=output_schema,
        thinking_budget=thinking_budget,
        effort=effort,
    )
    return resp.text
