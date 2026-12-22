"""Typed model replies: the one every client returns (``ConverseReply``) and the hosts' own replies it is read from
(Valar's Anthropic Messages reply, LiteLLM's ``ModelResponse``), each checked once, where it arrives.

A field a host adds is dropped (``extra="ignore"``); a field it leaves out, or sends as null, is its default.
Content blocks stay Converse's own dicts: a tool loop sends them back to the model as they are.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Discriminator, Field, Tag, ValidationError

END_TURN = "end_turn"
# A token count, text or stop reason a host may leave out or send as null.
Tokens = Annotated[int, BeforeValidator(lambda value: value or 0)]
Text = Annotated[str, BeforeValidator(lambda value: value or "")]
StopReason = Annotated[str, BeforeValidator(lambda value: value or END_TURN)]
# What only names the host that served a call: never a reason to refuse the reply it came with.
Label = Annotated[str | None, BeforeValidator(lambda value: None if value is None else str(value))]
Metadata = Annotated[dict[str, Any], BeforeValidator(lambda value: value if isinstance(value, dict) else {})]
# A nested model a host may send as null.
OrEmpty = BeforeValidator(lambda value: value or {})


def shape_problems(error: ValidationError) -> str:
    """What is out of shape in a reply, by field and reason, never the rejected value: a reply's text must not reach
    the run's events or saved errors through an error message."""
    problems = error.errors(include_input=False, include_url=False)
    return "; ".join(f"{'.'.join(map(str, p['loc'])) or '(root)'}: {p['msg']}" for p in problems[:4])


class Payload(BaseModel):
    """A reply as a host or client sends it: read by field name or by the host's own (``alias``), fields it adds
    kept out, and never changed once read."""

    model_config = ConfigDict(frozen=True, extra="ignore", validate_by_name=True, validate_by_alias=True)


class ConverseUsage(Payload):
    """A Converse reply's ``usage``. ``inputTokens`` leaves out the cached tokens, which the cache fields count."""

    input_tokens: Tokens = Field(0, alias="inputTokens")
    output_tokens: Tokens = Field(0, alias="outputTokens")
    cache_read_tokens: Tokens = Field(0, alias="cacheReadInputTokens")
    cache_write_tokens: Tokens = Field(0, alias="cacheWriteInputTokens")


class ConverseMessage(Payload):
    """The assistant's message: its Converse content blocks (text, ``toolUse``, ``reasoningContent``)."""

    role: Literal["assistant"] = "assistant"
    content: list[dict[str, Any]]


class ConverseOutput(Payload):
    message: ConverseMessage


class ConverseReply(Payload):
    """A Converse reply, as every client returns it. ``servedModel`` is web-evals' own field, which Converse lacks:
    what the host says served the call, when it says (the usage meter records it)."""

    output: ConverseOutput
    stop_reason: StopReason = Field(END_TURN, alias="stopReason")
    usage: Annotated[ConverseUsage, OrEmpty] = ConverseUsage()
    served_model: Label = Field(None, alias="servedModel")

    @property
    def message(self) -> ConverseMessage:
        return self.output.message

    @property
    def text(self) -> str:
        """The reply's text, its reasoning and tool calls left out."""
        return "".join(block.get("text", "") for block in self.message.content)


class MessagesUsage(Payload):
    input_tokens: Tokens = 0
    output_tokens: Tokens = 0
    cache_read_input_tokens: Tokens = 0
    cache_creation_input_tokens: Tokens = 0


class MessagesText(Payload):
    type: Literal["text"]
    text: Text = ""


class MessagesToolUse(Payload):
    """A tool call. Its ``input`` is the decoded JSON, or the raw text when the reply was cut off mid input."""

    type: Literal["tool_use"]
    id: str
    name: str
    input: Any = None


class MessagesThinking(Payload):
    type: Literal["thinking"]
    thinking: Text = ""
    signature: Text = ""


class MessagesOtherBlock(Payload):
    """A block web-evals doesn't read (``redacted_thinking``, a server tool's, one without a type), left out of the
    Converse reply."""

    type: str | None = None


_KNOWN_BLOCKS = ("text", "tool_use", "thinking")


def _block_kind(block: Any) -> str:
    kind = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
    return kind if kind in _KNOWN_BLOCKS else "other"


MessagesBlock = Annotated[
    Annotated[MessagesText, Tag("text")]
    | Annotated[MessagesToolUse, Tag("tool_use")]
    | Annotated[MessagesThinking, Tag("thinking")]
    | Annotated[MessagesOtherBlock, Tag("other")],
    Discriminator(_block_kind),
]


class MessagesReply(Payload):
    """An Anthropic Messages reply (what a synchronous call returns; Valar's stream is folded into one)."""

    content: list[MessagesBlock] = []
    stop_reason: StopReason = END_TURN
    usage: Annotated[MessagesUsage, OrEmpty] = MessagesUsage()
    model: Label = None


class ChatFunction(Payload):
    name: str
    arguments: str | None = None


class ChatToolCall(Payload):
    id: str
    function: ChatFunction


class ChatThinkingBlock(Payload):
    """One of LiteLLM's ``thinking_blocks``: Anthropic's thinking, or another kind (``redacted_thinking``)."""

    type: str
    thinking: Text = ""
    signature: Text = ""


class ChatMessage(Payload):
    content: str | None = None
    reasoning_content: str | None = None
    thinking_blocks: list[ChatThinkingBlock] | None = None
    tool_calls: list[ChatToolCall] | None = None


class ChatChoice(Payload):
    message: ChatMessage
    finish_reason: str | None = None


class ChatPromptDetails(Payload):
    cached_tokens: Tokens = 0
    cache_creation_tokens: Tokens = 0
    cache_write_tokens: Tokens = 0


class ChatUsage(Payload):
    """LiteLLM's usage. ``prompt_tokens`` counts the cached tokens too; some providers report cache writes only among
    the prompt details."""

    prompt_tokens: Tokens = 0
    completion_tokens: Tokens = 0
    cache_creation_input_tokens: Tokens = 0
    prompt_tokens_details: ChatPromptDetails | None = None


class ChatReply(Payload):
    """A LiteLLM ``ModelResponse``, read from its attributes (``model_validate(response, from_attributes=True)``).
    ``provider`` is OpenRouter's upstream provider and ``system_fingerprint`` OpenAI's backend, when they say."""

    choices: list[ChatChoice] = Field(min_length=1)
    usage: ChatUsage | None = None
    model: Label = None
    provider: Label = None
    system_fingerprint: Label = None
    hidden_params: Metadata = Field(default_factory=dict, alias="_hidden_params")
