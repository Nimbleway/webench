"""Which client serves a model: the ``provider:model`` refs of ``--model`` and ``Judge(model=...)``, and the client
for each.

A ``valar:<model>`` id runs on Valar (``valar_client``), a ``litellm:<model>`` one on any LiteLLM model
(``litellm_client``), and a ``bedrock:<model>`` one on Bedrock through boto3 (``bedrock_client``). Every call and usage
record keeps the prefix, so it says which provider served it.
"""

from __future__ import annotations

from importlib.util import find_spec

from web_evals.clients.models.base import CallSettings, ModelClient, ModelUnavailableError
from web_evals.clients.models.bedrock_client import BedrockClient
from web_evals.clients.models.litellm_client import LiteLLMClient
from web_evals.clients.models.valar_client import ValarClient

# Every model client by the provider prefix of the model ids it serves.
_CLIENTS: dict[str, type[ModelClient]] = {cls.provider: cls for cls in (ValarClient, BedrockClient, LiteLLMClient)}


def provider_of(model: str) -> str | None:
    """The provider a ``provider:model`` id names (``valar``, ``bedrock``, ``litellm``); None for any other name."""
    provider, _, name = model.partition(":")
    return provider if provider in _CLIENTS and name else None


def model_ref(model: str) -> str:
    """The ref for a model a user names: ``valar:<m>`` and ``bedrock:<m>`` as given, anything else
    (``openrouter/z-ai/glm-5``, ``litellm:gpt-4.1``) served by LiteLLM."""
    return model if provider_of(model) else f"litellm:{model}"


def client_class(model_id: str) -> type[ModelClient]:
    """The client class serving ``model_id``.

    Raises:
        ValueError: ``model_id`` names no provider (``model_ref`` gives only ids that do).
    """
    provider = provider_of(model_id)
    if provider is None:
        raise ValueError(f"{model_id!r} names no model provider: valar:, bedrock: or litellm:")
    return _CLIENTS[provider]


def client_for_model(
    model_id: str, *, api_key: str | None = None, call_settings: CallSettings | None = None
) -> ModelClient:
    """Converse client for the provider serving ``model_id``, with ``api_key`` (for a client that takes one) and
    sending ``call_settings`` (the environment's by default), without a call.

    Raises:
        ModelUnavailableError: the provider isn't set up here (a key, the Valar settings, AWS region or credentials,
            or LiteLLM for any model but Valar's).
    """
    if provider_of(model_id) != ValarClient.provider and find_spec("litellm") is None:
        raise ModelUnavailableError(f"{model_id} needs LiteLLM: pip install 'web-evals[litellm]'")
    return client_class(model_id).create(model_id, api_key=api_key, call_settings=call_settings)
