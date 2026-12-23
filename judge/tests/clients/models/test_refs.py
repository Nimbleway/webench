"""Model refs: which client a model name goes to, and the provider prefix each keeps."""

import pytest

from web_evals.clients.models import refs
from web_evals.clients.models.litellm_client import LiteLLMClient

GLM = "valar:zai-org/GLM-5.2"


@pytest.mark.parametrize(
    ("model", "ref"),
    [
        ("valar:zai-org/GLM-5.3", "valar:zai-org/GLM-5.3"),
        ("bedrock:global.anthropic.claude-sonnet-4-6", "bedrock:global.anthropic.claude-sonnet-4-6"),
        ("openrouter/z-ai/glm-5", "litellm:openrouter/z-ai/glm-5"),
        ("gpt-5", "litellm:gpt-5"),
        ("litellm:gpt-5", "litellm:gpt-5"),
    ],
)
def test_a_model_name_maps_to_its_client(model: str, ref: str) -> None:
    assert refs.model_ref(model) == ref


def test_a_litellm_ref_gets_a_litellm_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert refs.model_ref("litellm:gpt-5") == "litellm:gpt-5"
    assert isinstance(refs.client_for_model("litellm:gpt-5"), LiteLLMClient)


def test_model_refs_keep_their_provider() -> None:
    bedrock = "bedrock:global.anthropic.claude-sonnet-4-6"
    assert refs.model_ref(bedrock) == bedrock
    assert refs.model_ref("valar:zai-org/GLM-5.2") == GLM
    assert [refs.provider_of(m) for m in (bedrock, GLM, "litellm:gpt-4.1", "gpt-4.1", "bedrock:")] == [
        "bedrock",
        "valar",
        "litellm",
        None,
        None,
    ]
    assert refs.model_ref("valar:") == "litellm:valar:"  # no model named: not a Valar ref
