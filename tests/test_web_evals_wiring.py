"""web_evals_scorer wires the real web-evals package (no call is made): its evidence tools, its Evidence loader and
its not-configured error."""

from typing import Any

import pytest
import web_evals

from tests.fixtures import prompt, response
from webench.errors import InvalidCalibration, InvalidEvidencePolicy, NoNeutralEvidenceVendor
from webench.scoring.policy import EvidencePolicy
from webench.scoring.protocol import ScoreItem
from webench.scoring.web_evals import to_judge_input, web_evals_scorer

PROVIDERS = web_evals.WebRouterEvidence.KNOWN_PROVIDERS


class _Judge:
    version = "fake-version"

    @property
    def evidence_providers(self) -> list[str]:
        return list(PROVIDERS)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_evidence_tools_are_web_evals_own_for_the_vendor(provider: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for env in ("NIMBLE_API_KEY", "EXA_API_KEY", "PARALLEL_API_KEY"):
        monkeypatch.setenv(env, "placeholder")
    judge: Any = _Judge()
    tools = web_evals_scorer(judge).tools_for(provider)
    assert isinstance(tools, web_evals.WebRouterEvidence) and tools.provider == provider


def test_loads_web_evals_evidence_and_maps_its_not_configured_error() -> None:
    judge: Any = _Judge()
    scorer = web_evals_scorer(judge)
    assert scorer.load_evidence == web_evals.Evidence.model_validate  # type: ignore[comparison-overlap]
    assert scorer.not_configured == (web_evals.JudgeNotConfigured, web_evals.EvidenceAuthError)
    assert scorer.scorer_version == f"fake-version@{web_evals.__version__}"


def test_builds_the_real_judge_on_the_version_reference_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VALAR_API_KEY", raising=False)  # building makes no call, so needs no key
    scorer = web_evals_scorer()
    judge: Any = scorer.judge
    assert dict(judge.models) == web_evals.reference_models()
    assert scorer.scorer_version == f"{web_evals.JUDGE_VERSION}@{web_evals.__version__}"


def test_the_evidence_vendor_is_web_evals_own_pick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VALAR_API_KEY", raising=False)
    scorer = web_evals_scorer()
    judge: Any = scorer.judge
    for vendor in ("nimble", "exa", "parallel"):
        r = response("p1", f"{vendor}.research@high").model_copy(update={"text": f"{vendor}'s answer"})
        item = ScoreItem(prompt=prompt("p1"), response=r, vendor=vendor)
        assert scorer.evidence_vendor(item) == judge.evidence_provider_for(to_judge_input(item), exclude=vendor)


def test_judge_tokens_are_priced_as_web_evals_prices_them() -> None:
    # The default judge model is on Valar, which litellm's list doesn't price: web-evals' own list does.
    price = web_evals_scorer().price
    assert price is web_evals.token_cost_usd
    for model in web_evals.reference_models().values():
        assert price(model, 1_000, 100, 10_000, 0) is not None


def test_the_prompts_output_schema_reaches_the_judge() -> None:
    schema = {"type": "object", "properties": {"verdict": {"type": "string"}}}
    r = response("p1", "nimble.research@high")
    with_schema = ScoreItem(prompt=prompt("p1", output_schema=schema), response=r, vendor="nimble")
    assert to_judge_input(with_schema).output_schema == schema
    assert to_judge_input(ScoreItem(prompt=prompt("p1"), response=r, vendor="nimble")).output_schema is None


@pytest.fixture
def no_valar_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VALAR_API_KEY", raising=False)  # building a scorer makes no call, so needs no key


def nimbles_answer(n: int = 0) -> ScoreItem:
    r = response("p1", "nimble.research@high").model_copy(update={"text": f"nimble's answer {n}"})
    return ScoreItem(prompt=prompt("p1", text=f"question {n}"), response=r, vendor="nimble")


@pytest.mark.usefixtures("no_valar_key")
def test_a_policy_names_the_scorers_version_and_an_unknown_provider_is_refused() -> None:
    """Scores made with fewer evidence providers, or with an answer's own, aren't comparable with the full set's:
    they get their own verdict file."""
    full = web_evals_scorer()
    assert full.scorer_version == f"{web_evals.JUDGE_VERSION}@{web_evals.__version__}"
    without = web_evals_scorer(policy=EvidencePolicy(exclude=("nimble", "exa")))
    assert (without.scorer_version, without.evidence_vendors) == (f"{full.scorer_version}+no-exa-nimble", ("parallel",))
    own = web_evals_scorer(policy=EvidencePolicy(exclude=("nimble", "exa"), allow_own=True))
    assert own.scorer_version == f"{without.scorer_version}+own-evidence"
    for unusable in (("bing",), ("exa", "nimble", "parallel")):  # one it doesn't know; every one there is
        with pytest.raises(InvalidEvidencePolicy):
            web_evals_scorer(policy=EvidencePolicy(exclude=unusable))


@pytest.mark.usefixtures("no_valar_key")
def test_the_real_judge_never_picks_an_excluded_provider_nor_its_own_unless_allowed() -> None:
    scorer = web_evals_scorer(policy=EvidencePolicy(exclude=("exa",)))
    assert {scorer.evidence_vendor(nimbles_answer(n)) for n in range(30)} == {"parallel"}
    with pytest.raises(NoNeutralEvidenceVendor):
        web_evals_scorer(policy=EvidencePolicy(exclude=("exa", "parallel"))).evidence_vendor(nimbles_answer())
    own = web_evals_scorer(policy=EvidencePolicy(exclude=("exa", "parallel"), allow_own=True))
    assert own.evidence_vendor(nimbles_answer()) == "nimble"


@pytest.mark.parametrize("name", ["", " ", "web-evals-v1", "WEB-EVALS-V1.0"])
def test_a_judge_version_that_doesnt_ship_is_refused_not_replaced_by_the_default(name: str) -> None:
    with pytest.raises(InvalidCalibration, match="unknown judge version"):
        web_evals_scorer(version=name)
