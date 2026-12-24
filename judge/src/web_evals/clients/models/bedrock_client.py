"""Bedrock through boto3's ``bedrock-runtime`` (``bedrock:<model>`` refs; boto3 is sent the bare model id).

``BedrockClient.converse`` sends one ``ConverseStream`` request and folds its events into the response ``Converse``
returns, so it speaks the same shapes as the Valar and LiteLLM clients. Its errors are classified for
``calls.converse``'s retries (``BedrockError``). The version's thinking goes as the request's
``additionalModelRequestFields``, which boto3 sends as it is: ``thinking={"type": "adaptive"}`` and
``output_config={"effort": ...}`` for Claude 4.6 and newer, a ``thinking`` budget for older Claude
(``ModelClient.thinking_control``).
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from functools import cache
from typing import Any

from pydantic import ValidationError

from web_evals.clients.common import raised_by_host, retry_after_of
from web_evals.clients.models.base import (
    CHUNK_TIMEOUT_S,
    CallSettings,
    ModelClient,
    ModelUnavailableError,
    ProviderCallError,
)
from web_evals.clients.models.payloads import ConverseReply, ConverseUsage, shape_problems
from web_evals.clients.models.shapes import StreamedBlocks, converse_response, reasoning_block, tool_input
from web_evals.errors import ErrorType


def _aws_region() -> str | None:
    """The Bedrock region: ``AWS_REGION``, else boto3's own config."""
    return os.environ.get("AWS_REGION") or None


@cache
def _boto3() -> Any:
    """boto3, imported once, on first use: it comes with the ``litellm`` extra. None when it isn't
    installed."""
    try:
        import boto3
    except ImportError:
        return None
    return boto3


def _setup_problem() -> str | None:
    """Why a ``bedrock:`` model can't run here (no region, no credentials), checked locally; None if it can."""
    boto3 = _boto3()
    if boto3 is None:
        return "bedrock: models need boto3: pip install 'web-evals[litellm]'"
    session = boto3.Session(region_name=_aws_region())
    if not session.region_name:
        return "bedrock: models need a region: set AWS_REGION"
    if session.get_credentials() is None:
        return "bedrock: models need AWS credentials"
    return None


@cache
def _endpoint(region: str | None) -> str | None:
    """The ``bedrock-runtime`` URL boto3 calls for ``region`` (its endpoint settings included), with no call and no
    credentials; None without boto3 or a region."""
    boto3 = _boto3()
    session = None if boto3 is None else boto3.Session(region_name=region)
    if session is None or not session.region_name:
        return None
    return str(session.client("bedrock-runtime").meta.endpoint_url)


_TRANSIENT_CODES = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "InternalServerException",
        "ModelTimeoutException",
        "ModelNotReadyException",
        "ModelStreamErrorException",
        "RequestTimeout",
        "RequestTimeoutException",
    }
)


# Bedrock's refusal of one request for what it holds (input too long, an invalid request): that answer's error.
_REJECTED_CODES = frozenset({"ValidationException"})
# botocore's own check of a request before sending it: the same request fails the same way.
_REJECTED_LOCALLY = frozenset({"ParamValidationError"})
# botocore setup errors: every call would fail the same way.
_FATAL_SETUP_ERRORS = frozenset({"NoCredentialsError", "PartialCredentialsError", "NoRegionError"})
_TRANSIENT = frozenset(c.casefold() for c in _TRANSIENT_CODES)
_REJECTED = frozenset(c.casefold() for c in _REJECTED_CODES)


def _bedrock_error_type(exc: Exception) -> ErrorType:
    """``provider_transient``, ``provider_rejected`` or ``provider_fatal`` for an exception boto3's Converse raised."""
    if type(exc).__name__ in _FATAL_SETUP_ERRORS:
        return ErrorType.PROVIDER_FATAL
    if type(exc).__name__ in _REJECTED_LOCALLY:
        return ErrorType.PROVIDER_REJECTED
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        # Compared without case: an error inside a stream (``EventStreamError``) carries its member name, lowerCamel
        # (``throttlingException``), where a request's error carries PascalCase.
        code = ((response.get("Error") or {}).get("Code") or "").casefold()
        if code in _TRANSIENT:
            return ErrorType.PROVIDER_TRANSIENT
        return ErrorType.PROVIDER_REJECTED if code in _REJECTED else ErrorType.PROVIDER_FATAL
    # botocore connection / read timeouts and similar carry no error code.
    return ErrorType.PROVIDER_TRANSIENT


def _from_host(exc: Exception) -> bool:
    """Whether boto3's Converse raised ``exc`` (an AWS error, botocore's own, a network error; a stream's error event
    too), not a bug of ours. botocore's errors are also known by name and by the AWS error ``response`` they carry."""
    known = _FATAL_SETUP_ERRORS | _REJECTED_LOCALLY
    return (
        raised_by_host(exc, ("botocore", "boto3", "urllib3"))
        or type(exc).__name__ in known
        or isinstance(getattr(exc, "response", None), dict)
    )


class BedrockError(ProviderCallError):
    """A failed Bedrock call."""


class BedrockClient(ModelClient):
    """boto3's ``bedrock-runtime`` as a client of ``converse``: one request per call, sized like Valar's and
    LiteLLM's, and its errors classified (``BedrockError``). boto3 clients are thread-safe."""

    provider = "bedrock"

    def __init__(self, runtime: Any, call_settings: CallSettings | None = None) -> None:
        super().__init__(call_settings)
        self.runtime = runtime

    @classmethod
    def create(
        cls, model_id: str, *, api_key: str | None = None, call_settings: CallSettings | None = None
    ) -> BedrockClient:
        """A client over boto3's ``bedrock-runtime`` in the configured region."""
        if problem := _setup_problem():
            raise ModelUnavailableError(problem)
        from botocore.config import Config  # installed with boto3, which _setup_problem found

        # Like LiteLLM's: the same time between streamed chunks, and no retries of boto3's own under converse's.
        config = Config(read_timeout=CHUNK_TIMEOUT_S, retries={"total_max_attempts": 1})
        return cls(_boto3().client("bedrock-runtime", region_name=_aws_region(), config=config), call_settings)

    @classmethod
    def key_label(cls, model_id: str) -> str:
        return "AWS credentials"

    @classmethod
    def read_call_settings(cls) -> CallSettings:
        url = _endpoint(_aws_region())
        return CallSettings(hosts={"bedrock": url} if url else {})

    @classmethod
    def catalog_name(cls, model_id: str) -> str:
        # Above the output limit Bedrock raises a ValidationException, which stops the run.
        return f"bedrock/{cls.host_model(model_id)}"

    def takes_reply_schema(self, model_id: str) -> bool:
        """Unless boto3 is too old to know structured output."""
        try:
            members = self.runtime.meta.service_model.operation_model("ConverseStream").input_shape.members
        except Exception:  # noqa: BLE001 — a stand-in runtime (tests) takes what it is given
            return True
        return "outputConfig" in members

    def converse(self, request: dict[str, Any], *, after_timeout: bool = False) -> ConverseReply:
        """One ``ConverseStream`` request, folded into the response ``Converse`` returns. Streamed like Valar and
        LiteLLM, so boto3's read timeout applies between events, not to a long reply as a whole."""
        request = {**request, "modelId": self.host_model(request["modelId"])}
        try:
            return fold_converse_stream(self.runtime.converse_stream(**request)["stream"])
        except BedrockError:
            raise
        except Exception as e:  # noqa: BLE001 — the host's are classified for converse's retries
            if not _from_host(e):
                if isinstance(e, ValidationError):  # usage out of shape, named without the stream's text
                    raise BedrockError(
                        f"Bedrock stream out of shape: {shape_problems(e)}", error_type=ErrorType.PROVIDER_TRANSIENT
                    ) from e
                if isinstance(e, KeyError | TypeError | ValueError):  # as Valar's: events out of order or shape
                    raise BedrockError(
                        f"Bedrock stream out of shape: {e}", error_type=ErrorType.PROVIDER_TRANSIENT
                    ) from e
                raise  # a bug of ours: never retried as a host's blip
            raise BedrockError(str(e), error_type=_bedrock_error_type(e), retry_after=retry_after_of(e)) from e


def fold_converse_stream(events: Iterable[dict[str, Any]]) -> ConverseReply:
    """The ``Converse`` response a ``ConverseStream`` event stream adds up to: its content blocks (text, tool calls
    with their JSON input, reasoning; ``StreamedBlocks``), stop reason and usage. A stream that ends before
    ``messageStop`` raises a transient ``BedrockError``, like Valar's."""
    blocks = StreamedBlocks()
    stop_reason, usage, stopped = "end_turn", ConverseUsage(), False
    for event in events:
        if start := event.get("contentBlockStart"):
            if tool := start["start"].get("toolUse"):
                blocks.open(start["contentBlockIndex"], {"toolUse": dict(tool)})
        elif delta_event := event.get("contentBlockDelta"):
            _add_delta(blocks, delta_event["contentBlockIndex"], delta_event["delta"])
        elif "messageStop" in event:
            stop_reason, stopped = event["messageStop"].get("stopReason") or stop_reason, True
        elif metadata := event.get("metadata"):
            usage = ConverseUsage.model_validate(metadata.get("usage") or {})
    if not stopped:
        raise BedrockError("Bedrock stream ended before messageStop", error_type=ErrorType.PROVIDER_TRANSIENT)
    cut_off = stop_reason == "max_tokens"
    return converse_response([_finished(b, fields, cut_off) for b, fields in blocks.joined()], stop_reason, usage)


def _add_delta(blocks: StreamedBlocks, index: int, delta: dict[str, Any]) -> None:
    """One ``contentBlockDelta``: text and reasoning open their block on their first piece; a tool call's was opened
    by its ``contentBlockStart``."""
    if "text" in delta:
        if index not in blocks:
            blocks.open(index, {"text": ""})
        blocks.add(index, "text", delta["text"])
    elif "toolUse" in delta:
        blocks.add(index, "input", delta["toolUse"].get("input") or "")
    elif reasoning := delta.get("reasoningContent"):
        if index not in blocks:
            blocks.open(index, reasoning_block("", None))
        blocks.add(index, "text", reasoning.get("text") or "")
        if signature := reasoning.get("signature"):
            blocks.add(index, "signature", signature)


def _finished(block: dict[str, Any], fields: dict[str, str], cut_off: bool) -> dict[str, Any]:
    """A Converse block with its streamed fields joined in."""
    if "toolUse" in block:
        block["toolUse"]["input"] = tool_input(fields.get("input", ""), cut_off)
    elif "text" in block:
        block["text"] = fields.get("text", "")
    else:
        block.update(reasoning_block(fields.get("text", ""), fields.get("signature")))
    return block
