import json
import platform
import time
from datetime import UTC, datetime
from typing import Any

import pytest

from fakes import JUDGE_MODEL, V1, VERIFIED, VERIFY_TURNS, FakeTools, JudgeFakes, ShipVersion, saved_evidence, stage_of
from web_evals import (
    DIMENSIONS,
    JUDGE_VERSION,
    Citation,
    ErrorType,
    Evidence,
    EvidenceAuthError,
    EvidenceForAnotherAnswer,
    Judge,
    JudgeInput,
    JudgeNotConfigured,
    Settings,
    UnknownEvidenceProvider,
    UnknownJudgeVersion,
    UnknownRole,
    WebRouterEvidence,
    __version__,
)
from web_evals.clients.models.base import ProviderCallError
from web_evals.clients.models.valar_client import ValarClient
from web_evals.scoring import judge_version
from web_evals.scoring.evidence import evidence_keys, verifier
from web_evals.types import Runtime

GLM = "valar:zai-org/GLM-5.3"
EVIDENCE_CFG = V1.evidence
ITEM = JudgeInput(
    question="What is the capital of Australia?",
    answer="Canberra is the capital of Australia [1].",
    citations=[Citation(url="https://example.com/australia", title="Australia")],
)
REPORT = {"verification": {"claims": []}, "tool_calls": ["web_search:a", "fetch_page:b"]}
# Dimensions scored with the evidence below: all but schema_compliance, which has no schema to check.
SCORED = len(DIMENSIONS) - 1


def _judge() -> Judge:
    return Judge(model=JUDGE_MODEL, valar_api_key="valar-test")


def test_results_record_the_version_and_key_on_it(fake_judge: JudgeFakes, ship_version: ShipVersion) -> None:
    judge = Judge(model=JUDGE_MODEL, valar_api_key="valar-test", version="web-evals-v1.0")
    evidence = judge.gather_evidence(ITEM)
    assert judge.version == evidence.judge_version == "web-evals-v1.0"
    assert evidence.key == judge.evidence_key(ITEM)
    assert evidence.settings.evidence == "version"
    # The key (and so the evidence provider each answer gets) is the version's.
    ship_version("web-evals-v1.1")
    assert (
        Judge(model=JUDGE_MODEL, valar_api_key="valar-test", version="web-evals-v1.1").evidence_key(ITEM)
        != evidence.key
    )


def test_the_evidence_key_is_known_before_gathering_and_saved_evidence_scores_the_same(
    fake_judge: JudgeFakes,
) -> None:
    judge = _judge()
    key = judge.evidence_key(ITEM)
    assert fake_judge.model.calls == []  # the key needs no call
    evidence = judge.gather_evidence(ITEM)
    assert evidence.key == key
    saved = evidence.model_dump_json()
    reloaded = Evidence.model_validate_json(saved)
    assert reloaded == evidence
    assert judge.score(ITEM, reloaded).overall == judge.score(ITEM, evidence).overall == 7.0
    assert len(fake_judge.model.questions()) == 1  # scoring saved evidence gathers nothing


def test_evidence_is_gathered_once_with_the_passed_tools_and_metered(fake_judge: JudgeFakes) -> None:
    tools = FakeTools()
    evidence = _judge().gather_evidence(ITEM, tools)

    assert [kind for kind, _, _ in tools.calls] == ["search", "fetch"] and fake_judge.web_calls == []
    assert "[1] Australia — https://example.com/australia" in fake_judge.model.prompts("completeness")[0]
    assert evidence.report is not None and evidence.error is None
    assert evidence.report.verification.summary == VERIFIED["summary"]
    assert evidence.web_calls == 2
    # Five verifier calls (requirements, completeness, three verify turns) of 10 input and 5 output tokens each.
    assert [(u.role, u.model, u.calls, u.input_tokens, u.output_tokens) for u in evidence.usage] == [
        ("verifier", GLM, 5, 50, 25)
    ]
    assert len(evidence.key) == 32


def test_a_failed_gather_is_the_evidences_error_and_is_not_gathered_again(fake_judge: JudgeFakes) -> None:
    fake_judge.model.replies["requirements"] = ProviderCallError(
        "verifier unreachable", error_type="provider_transient"
    )
    evidence = _judge().gather_evidence(ITEM, FakeTools())
    assert evidence.report is None and evidence.error_type == "provider_transient"
    asked = len(fake_judge.model.questions())

    judgement = _judge().score(ITEM, evidence)
    assert len(fake_judge.model.questions()) == asked
    factual = judgement.dimensions["factual_accuracy"]
    assert (factual.status, factual.error_type) == ("error", "provider_transient")
    assert factual.error is not None and factual.error.startswith("evidence:")
    assert judgement.dimensions["sources_cited"].evidence == "unavailable"
    assert judgement.overall is None and judgement.scored == 2  # never the mean of what survived


def test_an_output_schema_reaches_the_verifier_and_the_scorer(fake_judge: JudgeFakes) -> None:
    schema = {"type": "object", "properties": {"founder": {"type": "string"}}, "required": ["founder"]}
    item = ITEM.model_copy(update={"output_schema": schema})
    with_schema = _judge().gather_evidence(item, FakeTools())
    without = _judge().gather_evidence(ITEM, FakeTools())
    judgement = _judge().score(item, with_schema)

    with_prompt, without_prompt = fake_judge.model.prompts("requirements")
    assert json.dumps(schema) in with_prompt and json.dumps(schema) not in without_prompt
    assert "founder" in fake_judge.model.prompts("schema_compliance")[0]
    assert with_schema.key != without.key  # the schema is part of what was judged
    assert judgement.dimensions["schema_compliance"].status == "scored"


def test_without_a_schema_schema_compliance_is_not_applicable(fake_judge: JudgeFakes) -> None:
    judge = _judge()
    judgement = judge.score(ITEM, saved_evidence(judge, ITEM, REPORT))
    assert judgement.dimensions["schema_compliance"].status == "not_applicable"
    assert fake_judge.model.prompts("schema_compliance") == []  # no schema needs no model call


def test_overall_is_the_mean_of_the_dimensions_that_scored(fake_judge: JudgeFakes) -> None:
    grades = {"factual_accuracy": 9.0, "coverage": 6.0}

    def grade(request: dict[str, Any]) -> dict[str, Any]:
        return {"score": grades.get(stage_of(request), 7.5), "text": "x"}

    fake_judge.model.replies["grade"] = grade
    judge = _judge()
    judgement = judge.score(ITEM, saved_evidence(judge, ITEM, REPORT))
    assert judgement.overall == 7.5
    assert judgement.scored == SCORED
    assert judgement.evidence_web_calls == 2
    # One judge call per scored dimension, of 10 input and 5 output tokens each.
    assert [(u.role, u.model, u.calls, u.input_tokens, u.output_tokens) for u in judgement.usage] == [
        ("judge", GLM, SCORED, 10 * SCORED, 5 * SCORED)
    ]


def test_a_refused_key_is_not_configured(fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_judge.model.replies["requirements"] = ProviderCallError("Valar HTTP 401", error_type="provider_fatal")
    with pytest.raises(JudgeNotConfigured):
        _judge().gather_evidence(ITEM, FakeTools())
    del fake_judge.model.replies["requirements"]
    with pytest.raises(JudgeNotConfigured, match="402 quota"):
        _judge().gather_evidence(ITEM, FakeTools(fail=EvidenceAuthError("402 quota")))
    monkeypatch.delenv("VALAR_API_KEY")
    with pytest.raises(JudgeNotConfigured):
        Judge(model=JUDGE_MODEL, valar_api_key="").check()


# The provider each of these questions gets under web-evals-v1.0, for every answer to it. A change here reshuffles
# which provider fact-checks which question, and so moves published scores.
GOLDEN_PROVIDERS = [
    "nimble", "nimble", "exa", "exa", "nimble", "exa", "nimble", "exa", "nimble", "parallel",
    "parallel", "parallel", "nimble", "nimble", "parallel", "exa", "nimble", "nimble", "parallel", "parallel",
    "nimble", "exa", "exa", "exa", "exa", "parallel", "parallel", "exa", "exa", "parallel",
]  # fmt: skip


def test_each_question_keeps_its_evidence_provider(fake_judge: JudgeFakes) -> None:
    judge = _judge()
    recorded: list[str | None] = []
    served: list[set[str]] = []
    for i in range(30):
        item = JudgeInput(
            question=f"Question {i}?",
            answer=f"Answer {i} [1].",
            citations=[Citation(url=f"https://example.com/{i}", title="t")],
        )
        fake_judge.web_calls.clear()
        recorded.append(judge.gather_evidence(item).evidence_provider)
        served.append(set(fake_judge.providers()))
    assert recorded == GOLDEN_PROVIDERS
    assert served == [{provider} for provider in GOLDEN_PROVIDERS]  # the calls went to the provider recorded


def test_dimension_calls_share_one_client_across_threads(fake_judge: JudgeFakes) -> None:
    def slow(request: dict[str, Any]) -> None:
        time.sleep(0.02)  # keep the calls in flight together, on several threads

    fake_judge.model.replies["grade"] = slow
    judge = _judge()
    judge.score(ITEM, saved_evidence(judge, ITEM, REPORT))
    served = fake_judge.model.clients
    assert len({thread for thread, _ in served}) >= 2
    assert len({id(client) for _, client in served}) == 1  # one client per model, made once
    assert all(isinstance(client, ValarClient) for _, client in served)


def test_a_model_override_replaces_both_roles_and_is_recorded(
    fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("VALAR_API_KEY")
    judge = Judge(model="openrouter/z-ai/glm-5")
    judge.check()  # no Valar key needed
    evidence = judge.gather_evidence(ITEM)
    judgement = judge.score(ITEM, evidence)

    ref = "litellm:openrouter/z-ai/glm-5"
    assert {request["modelId"] for _, request in fake_judge.model.calls} == {ref}
    assert {type(client).__name__ for _, client in fake_judge.model.clients} == {"LiteLLMClient"}
    assert len(fake_judge.model.graded()) == SCORED  # the judge's calls too
    assert evidence.settings.models == judgement.settings.models == {"judge": ref, "verifier": ref}
    assert judge_version.load_version(JUDGE_VERSION).reference_models.judge == GLM  # the file is untouched


@pytest.mark.parametrize("model", [None, "", {}])
def test_a_judge_without_a_model_is_refused_before_any_call(model: Any, fake_judge: JudgeFakes) -> None:
    with pytest.raises(ValueError, match="no default model") as refused:
        Judge(valar_api_key="valar-test", model=model)
    message = str(refused.value)
    assert message.startswith("Judge(model=...) is required: no model for judge and verifier.")
    for form in ("valar:zai-org/GLM-5.3", "bedrock:global.anthropic.claude-sonnet-4-6", "openrouter/z-ai/glm-5"):
        assert form in message
    assert "web-evals-v1.0's published scores were measured with valar:zai-org/GLM-5.3" in message
    assert fake_judge.model.calls == [] and fake_judge.model.clients == []


def test_results_record_what_the_run_was_asked_with(fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXA_BASE_URL", "https://exa.example/")
    valar = {"valar": "https://api.valarhq.ai"}
    pages = {"nimble": "https://sdk.nimbleway.com", "exa": "https://exa.example", "parallel": "https://api.parallel.ai"}
    settings = _judge().settings()
    assert set(settings.dependencies) <= {"litellm", "webrouter", "boto3"} and settings.dependencies
    assert settings == Settings(
        models={"judge": GLM, "verifier": GLM},
        api_base=None,
        thinking={},
        hosts={**pages, **valar},  # before an answer: every provider the version may pick
        window="standard",
        fallback_window="asap",
        version_sha256=V1.sha256,
        thinking_budget=V1.params.thinking_budget,
        effort=V1.params.effort,
        thinking_control={"judge": "budget", "verifier": "budget"},  # GLM on Valar thinks on a budget
        dependencies=settings.dependencies,  # the installed libraries' versions
        evidence="version",
        web_evals=__version__,
        runtime=Runtime(
            python=f"{platform.python_implementation()} {platform.python_version()}", platform=platform.platform()
        ),
    )
    published = _judge().gather_evidence(ITEM)
    served = {published.evidence_provider: pages[str(published.evidence_provider)]}
    assert published.settings.hosts == {**served, **valar}  # the provider that served this answer
    # Moved after the evidence was gathered: the judgement records where its page reads went.
    monkeypatch.setenv("EXA_BASE_URL", "https://moved.example")
    assert _judge().score(ITEM, published).settings.hosts == {**served, **valar}
    pinned = _judge().gather_evidence(ITEM, FakeTools())  # tools that don't name a provider
    assert pinned.settings.evidence == "custom"
    assert pinned.settings.hosts == valar
    assert _judge().score(ITEM, pinned).settings.evidence == "custom"


def test_valar_records_its_host_and_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VALAR_BASE_URL", "https://valar.example/")
    monkeypatch.setenv("WEB_EVALS_VALAR_WINDOW", "flex")
    settings = _judge().settings("custom")
    assert (settings.hosts, settings.window, settings.fallback_window) == (
        {"valar": "https://valar.example"},
        "flex",
        "asap",
    )


def test_a_judgement_records_the_release_that_scored_it_and_the_one_that_gathered_its_evidence(
    fake_judge: JudgeFakes,
) -> None:
    judge = _judge()
    fresh = judge.gather_evidence(ITEM)
    current = judge.score(ITEM, fresh)
    assert (current.settings.web_evals, current.evidence_web_evals) == (__version__, __version__)
    old = fresh.model_copy(update={"settings": fresh.settings.model_copy(update={"web_evals": "0.9.0"})})
    scored = judge.score(ITEM, old)
    assert (scored.settings.web_evals, scored.evidence_web_evals) == (__version__, "0.9.0")


def test_evidence_from_another_version_is_refused(fake_judge: JudgeFakes, ship_version: ShipVersion) -> None:
    evidence = _judge().gather_evidence(ITEM)
    ship_version("web-evals-v1.1")  # v1.0's file under another name
    other = Judge(model=JUDGE_MODEL, valar_api_key="valar-test", version="web-evals-v1.1")
    with pytest.raises(ValueError, match="can't be scored"):
        other.score(ITEM, evidence)


def test_a_version_naming_a_tool_the_code_cannot_run_is_refused(ship_version: ShipVersion) -> None:
    v1_0 = V1
    tools = [v1_0.evidence.tools[0].model_copy(update={"name": "web_lookup"}), *v1_0.evidence.tools[1:]]
    renamed = v1_0.model_copy(update={"evidence": v1_0.evidence.model_copy(update={"tools": tools})})
    with pytest.raises(ValueError, match="web_lookup"):
        verifier.check_tools(renamed.evidence)
    ship_version("web-evals-v1.1", lambda d: d["evidence"]["tools"][0].update(name="web_lookup"))
    with pytest.raises(ValueError, match="web_lookup"):
        Judge(model=JUDGE_MODEL, valar_api_key="valar-test", version="web-evals-v1.1")


@pytest.mark.parametrize("name", ["web-evals-v1.1", "web-evals-v9", "WEB-EVALS-V1.0", "../web-evals-v1.0", ""])
def test_an_unknown_version_is_refused(name: str) -> None:
    with pytest.raises(UnknownJudgeVersion, match="unknown judge version"):
        judge_version.load_version(name)
    with pytest.raises(UnknownJudgeVersion, match="unknown judge version"):
        Judge(model=JUDGE_MODEL, valar_api_key="valar-test", version=name)
    with pytest.raises(UnknownJudgeVersion, match="unknown judge version"):
        Judge(valar_api_key="valar-test", version=name, model="openrouter/x/y")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda d: d["evidence"]["budgets"].pop("max_claims"), "max_claims"),
        (lambda d: d["scoring"].update(grade_json_sufix="x"), "grade_json_sufix"),
        (lambda d: d["params"]["judge"].update(max_tokens="many"), "max_tokens"),
    ],
)
def test_a_version_file_with_a_key_missing_unknown_or_mistyped_fails_when_loaded(
    change: Any, error: str, ship_version: ShipVersion
) -> None:
    ship_version(JUDGE_VERSION, change)
    with pytest.raises(ValueError, match=error):
        judge_version.load_version(JUDGE_VERSION)


def test_results_record_the_thinking_settings_sent(fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEB_EVALS_REASONING_EFFORT", "high")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    litellm_judge = Judge(model="openrouter/z-ai/glm-5")
    evidence = litellm_judge.gather_evidence(ITEM)
    assert evidence.settings.thinking == {"reasoning_effort": "high"}
    assert litellm_judge.score(ITEM, evidence).settings.thinking == {"reasoning_effort": "high"}
    # Valar sends no thinking setting (GLM-5.3 thinks by default), so nothing is recorded.
    assert _judge().gather_evidence(ITEM).settings.thinking == {}


def test_a_judge_reads_its_call_settings_once(fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEB_EVALS_REASONING_EFFORT", "high")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    judge = Judge(model="openrouter/z-ai/glm-5")
    recorded = judge.settings().thinking
    monkeypatch.setenv("WEB_EVALS_REASONING_EFFORT", "low")  # too late: what its calls send is already read
    evidence = judge.gather_evidence(ITEM)
    sent = fake_judge.model.clients[-1][1].call_settings.thinking
    assert recorded == evidence.settings.thinking == sent == {"reasoning_effort": "high"}


def test_an_openai_compatible_host_is_recorded(fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_API_BASE", "https://llm.example/v1")
    monkeypatch.setenv("JUDGE_API_KEY", "host-key")
    judge = Judge(model="openai/zai-org/GLM-5.3")
    assert judge.gather_evidence(ITEM).settings.api_base == "https://llm.example/v1"
    assert _judge().gather_evidence(ITEM).settings.api_base is None  # Valar ignores it


def test_a_missing_litellm_key_stops_the_run_before_any_call(fake_judge: JudgeFakes) -> None:
    with pytest.raises(JudgeNotConfigured, match="OPENAI_API_KEY"):
        Judge(model="gpt-4.1").gather_evidence(ITEM)
    assert fake_judge.model.calls == []


def test_bedrock_without_a_region_stops_the_run_before_any_call(fake_judge: JudgeFakes) -> None:
    with pytest.raises(JudgeNotConfigured, match="AWS_REGION"):
        Judge(model="bedrock:anthropic.test-model").gather_evidence(ITEM)
    assert fake_judge.model.calls == []


def test_a_passed_check_is_not_redone(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[str | None] = []
    real = ValarClient.__init__

    def counting(self: ValarClient, api_key: str | None = None, **kwargs: Any) -> None:
        made.append(api_key)
        real(self, api_key, **kwargs)

    monkeypatch.setattr(ValarClient, "__init__", counting)
    judge = _judge()
    judge.check()
    judge.check()
    assert made == ["valar-test"]  # both roles run on one model: one client, made once


def test_a_judgement_records_the_verifier_that_gathered_its_evidence(
    fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    evidence = Judge(model="openrouter/z-ai/glm-5").gather_evidence(ITEM, FakeTools())
    judgement = _judge().score(ITEM, evidence)
    assert judgement.settings.models == {"judge": GLM, "verifier": "litellm:openrouter/z-ai/glm-5"}
    assert judgement.settings.evidence == "custom"
    assert judgement.settings.api_base is None and judgement.settings.thinking == {}  # what the Valar judge sent


def test_evidence_for_another_answer_is_refused(fake_judge: JudgeFakes) -> None:
    evidence = _judge().gather_evidence(ITEM)
    other = ITEM.model_copy(update={"answer": "Sydney is the capital of Australia [1]."})
    with pytest.raises(EvidenceForAnotherAnswer, match="another answer.*gather_evidence"):
        _judge().score(other, evidence)


def test_dimensions_are_asked_with_the_versions_judge_settings(fake_judge: JudgeFakes) -> None:
    judge = _judge()
    judge.score(ITEM, judge.gather_evidence(ITEM))
    params = V1.params
    assert params.judge.model_dump() == {"temperature": 0, "max_tokens": 1024}
    sent = [request["inferenceConfig"] for stage, request in fake_judge.model.calls if stage in DIMENSIONS]
    assert len(sent) == SCORED
    assert {config["temperature"] for config in sent} == {0.0} and all(type(c["temperature"]) is float for c in sent)
    # Each call gets the same room to think on top of its cap: the judge's cap, not the verifier's.
    [verifier_room] = {request["inferenceConfig"]["maxTokens"] for request in fake_judge.model.requests("requirements")}
    assert {config["maxTokens"] for config in sent} == {verifier_room - params.verifier.max_tokens + 1024}


def test_a_rejected_verifier_request_is_this_answers_evidence_error(fake_judge: JudgeFakes) -> None:
    fake_judge.model.replies["requirements"] = ProviderCallError("input is too long", error_type="provider_rejected")
    evidence = _judge().gather_evidence(ITEM)
    assert (evidence.report, evidence.error_type) == (None, "provider_rejected")
    # The provider the answer's key picks is recorded even when its evidence failed.
    assert evidence.evidence_provider == evidence_keys.evidence_provider(
        EVIDENCE_CFG.search_providers, evidence_keys.question_key(JUDGE_VERSION, ITEM.question, None)
    )


def test_a_dimension_scored_without_evidence_says_so(fake_judge: JudgeFakes) -> None:
    fake_judge.model.replies["verify"] = ProviderCallError("input is too long", error_type="provider_rejected")
    evidence = _judge().gather_evidence(ITEM, FakeTools())
    assert evidence.error_type == "provider_rejected"
    judgement = _judge().score(ITEM, evidence)
    assert judgement.dimensions["sources_cited"].evidence == "unavailable"
    assert judgement.dimensions["coverage"].error_type == "provider_rejected"


def test_claims_judged_without_a_web_call_are_scored_as_unverifiable(fake_judge: JudgeFakes) -> None:
    fake_judge.model.replies["verify"] = [VERIFIED]  # a report without a single web call
    tools = FakeTools()
    evidence = _judge().gather_evidence(ITEM, tools)
    assert evidence.error is None and evidence.report is not None and evidence.web_calls == 0 and tools.calls == []
    assert {c.verdict for c in evidence.report.verification.claims} == {"unverifiable"}
    judgement = _judge().score(ITEM, evidence)
    assert judgement.scored == SCORED and judgement.overall == 7.0 and judgement.evidence_web_calls == 0


@pytest.mark.parametrize(
    "answer",
    ["", "  \n\t ", "null", '{"name": null, "hq": "", "rows": [], "ceo": "N/A"}', '[{"a": null}, {"a": {"b": []}}]'],
    ids=["empty", "whitespace", "json-null", "all-null-object", "all-null-rows"],
)
def test_an_answer_with_nothing_to_check_is_scored_without_a_fact_check(fake_judge: JudgeFakes, answer: str) -> None:
    schema = {"type": "object", "properties": {"name": {"type": ["string", "null"]}}}
    item = JudgeInput(question="Which companies?", answer=answer, citations=ITEM.citations, output_schema=schema)
    tools = FakeTools()
    evidence = _judge().gather_evidence(item, tools)
    assert fake_judge.model.calls == [] and tools.calls == [] and fake_judge.web_calls == []  # no model, no web call
    assert evidence.error is None and evidence.usage == [] and evidence.web_calls == 0
    assert evidence.report is not None and evidence.report.skipped == "empty answer"
    assert evidence.report.verification.claims == [] and evidence.report.requirements == []
    judgement = _judge().score(item, evidence)
    assert judgement.scored == len(DIMENSIONS) and judgement.overall == 7.0
    assert all(d.status == "scored" and d.evidence is None for d in judgement.dimensions.values())
    assert Evidence.model_validate_json(evidence.model_dump_json()) == evidence


def _golden_items() -> list[JudgeInput]:
    return [
        JudgeInput(
            question=f"Question {i}?",
            answer=f"Answer {i} [1].",
            citations=[Citation(url=f"https://example.com/{i}", title="t")],
        )
        for i in range(30)
    ]


def test_an_excluded_provider_never_checks_and_other_questions_keep_theirs(fake_judge: JudgeFakes) -> None:
    judge = Judge(model=JUDGE_MODEL, valar_api_key="valar-test", exclude_evidence_providers=["nimble"])
    recorded = []
    for item in _golden_items():
        evidence = judge.gather_evidence(item)
        recorded.append(evidence.evidence_provider)
        assert evidence.settings.excluded_evidence == ["nimble"]
    assert "nimble" not in recorded and "nimble" not in fake_judge.providers()
    kept = [(was, now) for was, now in zip(GOLDEN_PROVIDERS, recorded, strict=True) if was != "nimble"]
    assert all(was == now for was, now in kept)  # only nimble's questions moved
    assert judge.evidence_providers == ["exa", "parallel"]
    assert judge.excluded_evidence_providers == ("nimble",)


def test_the_excluded_pick_is_the_same_every_time(fake_judge: JudgeFakes) -> None:
    def picks() -> list[str]:
        judge = Judge(model=JUDGE_MODEL, exclude_evidence_providers=["nimble"])
        return [judge.evidence_provider_for(item) for item in _golden_items()]

    assert picks() == picks() and set(picks()) == {"exa", "parallel"}


def test_tools_of_an_excluded_provider_are_refused_before_any_call(fake_judge: JudgeFakes) -> None:
    judge = Judge(model=JUDGE_MODEL, valar_api_key="valar-test", exclude_evidence_providers=["nimble"])
    with pytest.raises(UnknownEvidenceProvider, match="'nimble' is excluded"):
        judge.gather_evidence(ITEM, WebRouterEvidence("nimble"))
    assert fake_judge.model.calls == [] and fake_judge.web_calls == []


def test_the_answers_own_provider_and_the_judges_exclusions_are_both_kept_out(fake_judge: JudgeFakes) -> None:
    judge = Judge(model=JUDGE_MODEL, exclude_evidence_providers=["nimble"])
    assert {judge.evidence_provider_for(item, exclude="exa") for item in _golden_items()} == {"parallel"}


def test_with_only_the_answers_own_provider_left_it_is_returned_not_an_excluded_one(fake_judge: JudgeFakes) -> None:
    judge = Judge(model=JUDGE_MODEL, exclude_evidence_providers=["nimble", "parallel"])
    # The caller decides what an answer gets when no other provider is left (webench refuses it).
    assert {judge.evidence_provider_for(item, exclude="exa") for item in _golden_items()} == {"exa"}


def test_every_provider_an_answer_used_is_kept_out(fake_judge: JudgeFakes) -> None:
    # An agent's answer may have been written from several providers' results: none of them checks it.
    judge = Judge(model=JUDGE_MODEL)
    assert {judge.evidence_provider_for(item, exclude=["exa", "nimble"]) for item in _golden_items()} == {"parallel"}


def test_a_list_of_one_excludes_as_its_name_does(fake_judge: JudgeFakes) -> None:
    judge = Judge(model=JUDGE_MODEL)
    for item in _golden_items():
        assert judge.evidence_provider_for(item, exclude=["exa"]) == judge.evidence_provider_for(item, exclude="exa")


def test_a_name_that_is_no_evidence_provider_excludes_nothing(fake_judge: JudgeFakes) -> None:
    judge = Judge(model=JUDGE_MODEL)
    for item in _golden_items():
        assert judge.evidence_provider_for(item, exclude=["tavily"]) == judge.evidence_provider_for(item)


def test_with_only_providers_the_answer_used_left_one_of_them_is_returned(fake_judge: JudgeFakes) -> None:
    judge = Judge(model=JUDGE_MODEL, exclude_evidence_providers=["nimble"])
    picks = {judge.evidence_provider_for(item, exclude=["exa", "parallel"]) for item in _golden_items()}
    assert picks and picks <= {"exa", "parallel"}  # never the provider this judge excludes: the caller decides


def test_no_exclusion_records_an_empty_list(fake_judge: JudgeFakes) -> None:
    assert _judge().gather_evidence(ITEM).settings.excluded_evidence == []
    assert _judge().excluded_evidence_providers == ()


@pytest.mark.parametrize(
    ("exclude", "match"),
    [(["bing"], "can't exclude evidence provider 'bing'"), (["nimble", "exa", "parallel"], "every evidence provider")],
)
def test_an_exclusion_that_cant_work_is_refused_before_any_call(
    fake_judge: JudgeFakes, exclude: list[str], match: str
) -> None:
    with pytest.raises(UnknownEvidenceProvider, match=match):
        Judge(model=JUDGE_MODEL, exclude_evidence_providers=exclude)
    assert fake_judge.model.calls == []


def test_one_excluded_provider_may_be_given_as_a_string(fake_judge: JudgeFakes) -> None:
    assert Judge(model=JUDGE_MODEL, exclude_evidence_providers="nimble").excluded_evidence_providers == ("nimble",)


@pytest.mark.parametrize(
    "answer", ['{"count": 0}', '{"open": false}', '{"name": null} but Acme is one', "N/A"], ids=str
)
def test_an_answer_with_a_value_is_fact_checked(fake_judge: JudgeFakes, answer: str) -> None:
    evidence = _judge().gather_evidence(JudgeInput(question="Q?", answer=answer))
    assert evidence.report is not None and evidence.report.skipped is None
    assert fake_judge.model.questions() == ["Q?"]


def test_every_answer_to_one_question_is_checked_with_the_same_provider(fake_judge: JudgeFakes) -> None:
    judge = _judge()
    for question in ("Which city is larger, Lyon or Lille?", "Who founded Acme?"):
        fake_judge.web_calls.clear()
        recorded = {judge.gather_evidence(JudgeInput(question=question, answer=f"Answer {i}")).evidence_provider
                    for i in range(12)}  # fmt: skip
        assert len(recorded) == 1 and set(fake_judge.providers()) == recorded


def test_saved_evidence_is_scored_as_of_the_day_it_was_gathered(fake_judge: JudgeFakes) -> None:
    evidence = _judge().gather_evidence(ITEM)
    assert evidence.gathered_at.tzinfo is not None
    last_week = evidence.model_copy(update={"gathered_at": datetime(2026, 1, 2, 23, 0, tzinfo=UTC)})
    _judge().score(ITEM, last_week)
    assert any("Judge as of 2026-01-02 " in p for p in fake_judge.model.graded().values())


def test_the_picked_providers_missing_key_is_not_configured(
    fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("NIMBLE_API_KEY", "EXA_API_KEY", "PARALLEL_API_KEY"):
        monkeypatch.delenv(key)
    with pytest.raises(JudgeNotConfigured, match="_API_KEY"):
        _judge().gather_evidence(ITEM)
    assert fake_judge.model.calls == []


def test_web_calls_are_counted_from_the_report_and_a_stored_count_is_ignored() -> None:
    judge = _judge()
    report = {**REPORT, "tool_calls": ["web_search:{}"] * 3}
    evidence = saved_evidence(judge, ITEM, report, web_calls=99)

    assert evidence.web_calls == 3
    assert Evidence.model_validate_json(evidence.model_dump_json()).model_dump()["web_calls"] == 3
    assert saved_evidence(judge, ITEM, None).web_calls == 0


def test_probe_makes_one_short_call_per_model(fake_judge: JudgeFakes) -> None:
    judge = _judge()
    judge.probe()
    judge.probe("verifier")
    assert [stage for stage, _ in fake_judge.model.calls] == ["other"] * 3


def test_a_refused_key_on_probe_is_not_configured(fake_judge: JudgeFakes) -> None:
    fake_judge.model.replies["other"] = ProviderCallError("401 refused", error_type=ErrorType.PROVIDER_FATAL)
    with pytest.raises(JudgeNotConfigured, match="401 refused"):
        _judge().probe("judge")


def test_an_unknown_role_is_refused_before_any_call(fake_judge: JudgeFakes) -> None:
    with pytest.raises(UnknownRole, match="unknown role"):
        _judge().check("grader")
    with pytest.raises(UnknownRole, match="unknown role"):
        _judge().probe("grader")
    assert fake_judge.model.calls == []


def test_each_stage_and_dimension_is_sent_its_thinking_budget(fake_judge: JudgeFakes) -> None:
    item = ITEM.model_copy(update={"output_schema": {"type": "object", "properties": {"a": {}}}})
    judge = _judge()
    judge.score(item, judge.gather_evidence(item))
    sent: dict[str, set[Any]] = {}
    for stage, request in fake_judge.model.calls:
        sent.setdefault(stage, set()).add(json.dumps(request.get("additionalModelRequestFields")))
    budget = V1.params.thinking_budget
    wanted = {
        "requirements": budget.verifier.requirements,
        "completeness": budget.verifier.completeness,
        "verify": budget.verifier.verify,
        **{d: budget.judge.for_dimension(d) for d in V1.dimensions},
    }
    assert (wanted["schema_compliance"], wanted["sources_cited"], wanted["coverage"]) == (8192, 8192, 2048)
    assert sent == {
        stage: {json.dumps({"thinking": {"type": "enabled", "budget_tokens": n}})} for stage, n in wanted.items()
    }


def test_a_failed_fact_check_keeps_the_web_calls_it_made(fake_judge: JudgeFakes) -> None:
    # They were made, so they are counted (and priced) though no report came of them.
    search = VERIFY_TURNS[0]
    fake_judge.model.replies["verify"] = [
        search,
        ProviderCallError("input is too long", error_type="provider_rejected"),
    ]
    evidence = _judge().gather_evidence(ITEM, FakeTools())
    assert evidence.report is None and evidence.error_type == "provider_rejected"
    assert evidence.web_calls == 1
