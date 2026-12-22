"""The agent's arms: how a model gets to the web, if at all, when it answers a question.

- ``alone``: no tool. The model answers from what it knows.
- ``native``: the vendor's own built-in web search and fetch, run on the vendor's side. Only Claude and GPT have one.
- ``webrouter``: one ``web`` tool backed by WebRouter (``web.py``), as ``webench validate`` runs it. A model must be
  able to call a tool for it; some Bedrock models can't where they are reached (``BEDROCK_TOOL_CALLING``).

Which vendor serves a model, and whether it has a built-in search, is decided here and nowhere else. Standard
library only: the worker imports it inside an agent config's own environment.
"""

import re
from typing import Literal

Arm = Literal["alone", "native", "webrouter"]
ARMS: tuple[Arm, ...] = ("alone", "native", "webrouter")
DEFAULT_ARM: Arm = "webrouter"

NATIVE_MODELS = frozenset(
    {
        "claude-fable-5-2",
        "claude-haiku-5-5",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "gpt-5.6-luna",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6.3-astra",
        "o3",
    }
)
"""Models supported on the native arm, including Responses web search on gpt-6.3-astra.
https://developers.openai.com/api/docs/models/gpt-6.3-astra"""
NATIVE_SEARCH_FEE_USD = {"anthropic": 0.01, "openai": 0.01}
"""USD per built-in web search: Anthropic's $10 per 1,000; OpenAI's priced the same, as the published runs did."""

BEDROCK_REGION = "us-west-2"
"""Where Bedrock models are called when the environment names no region: the ``us.`` ids need a US region."""
BEDROCK_MODELS = {
    "grok-4.7": "us.xai.grok-4.7",
    "kimi-k3.1": "us.moonshotai.kimi-k3.1",
    "mistral-large-3": "mistral.mistral-large-3-675b-instruct",
    "qwen3-235b": "qwen.qwen3-235b-a22b-2507-v1:0",
    "nova-pro": "us.amazon.nova-pro-v1:0",
    "minimax-m2.5": "minimax.minimax-m2.5",
    "gpt-oss-120b": "openai.gpt-oss-120b-1:0",
    "gemma-3-27b": "google.gemma-3-27b-it",
}
"""Models reached through Amazon Bedrock, by the name an agent config gives them, and their Bedrock model ids."""


BEDROCK_TOOL_CALLING = frozenset({"grok-4.7", "kimi-k3.1", "qwen3-235b", "nova-pro"})
"""The Bedrock models that can call a tool of ours through the ``bedrock-runtime`` endpoint, which is how they are
reached (Converse). From each model's Bedrock model card (read 2026-12-10): it lists "Client-side tool calling" under
"Features supported using bedrock-runtime endpoint" for these, and Nova's own guide documents Converse tool use. The
cards of the other four (Gemma 3 27B, MiniMax M2.5, Mistral Large 3, gpt-oss-120b) list it for the ``bedrock-mantle``
endpoint only, which this harness doesn't call. Add a model here when its card, or a run, says it calls tools on
``bedrock-runtime``."""


class NoToolCalling(ValueError):
    """The ``webrouter`` arm asked of a Bedrock model that can't call a tool where it is reached."""


class UnknownArm(ValueError):
    """An arm that isn't one of ``ARMS``."""


class NoNativeSearch(ValueError):
    """The ``native`` arm asked of a model whose API has no built-in web search."""


def openai_base_model(model: str) -> str:
    """For a fine-tune, its base model (including its snapshot). The SDK still takes the full fine-tune ID."""
    return model.split(":", 2)[1] if model.startswith("ft:") else model


def model_vendor(model: str) -> str | None:
    """The model's SDK provider, or None when the worker has no adapter for it."""
    if model in BEDROCK_MODELS:
        return "bedrock"
    if model.startswith("claude-"):
        return "anthropic"
    if re.match(r"gpt-[0-9]|o[134](?:-|$)", openai_base_model(model)):
        return "openai"
    return None


def check_arm(model: str, arm: str) -> Arm:
    """Check the worker can run this model on this arm before scheduling a job or opening a client."""
    if arm not in ARMS:
        raise UnknownArm(f"unknown arm {arm!r} for {model}: an arm is one of {', '.join(ARMS)}")
    if arm == "native" and model not in NATIVE_MODELS:
        raise NoNativeSearch(f"{model} has no supported built-in web search on the native arm")
    if model_vendor(model) is None:
        raise ValueError(f"{model} has no supported provider for the {arm} arm")
    if arm == "webrouter" and model in BEDROCK_MODELS and model not in BEDROCK_TOOL_CALLING:
        raise NoToolCalling(
            f"{model} can't call a tool on Bedrock's runtime endpoint, so it can't answer on the webrouter arm: "
            "use alone"
        )
    return arm


def search_fee_usd(model: str, arm: str) -> float:
    """What one of ``model``'s built-in web searches costs on ``arm``: its vendor's fee on ``native``, else 0."""
    vendor = model_vendor(model)
    return NATIVE_SEARCH_FEE_USD.get(vendor, 0.0) if arm == "native" and vendor is not None else 0.0
