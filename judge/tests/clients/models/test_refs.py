"""Model refs: which client a model name goes to, and the provider prefix each keeps."""

import pytest

from web_evals.clients.models import refs
from web_evals.clients.models.base import ModelUnavailableError
from web_evals.clients.models.litellm_client import LiteLLMClient
from web_evals.clients.models.valar_client import ValarClient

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


@pytest.mark.parametrize("model", ["litellm:gpt-5", "bedrock:zai.glm-5"])
def test_without_litellm_only_valar_models_run(model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(refs, "find_spec", lambda _name: None)
    monkeypatch.setenv("VALAR_API_KEY", "k")
    with pytest.raises(ModelUnavailableError, match=r"pip install 'web-evals\[litellm\]'"):
        refs.client_for_model(model)
    assert isinstance(refs.client_for_model("valar:zai-org/GLM-5.3"), ValarClient)
