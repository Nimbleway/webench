"""web-evals-v1.0, the shipped judge version: its evidence providers (Nimble, Exa or Parallel, one per question,
so no single provider's index decides what counts as verified), its dated sources_cited prompt, scoring when the
evidence fails, and its rendered request text. No network.

The rendered requests are pinned in ``tests/golden/v1_0_requests.json``. The file's digest (``test_frozen``) does not
catch the code that reads it changing a request, such as a key read in the wrong place. The promise still goes one
way: code may change v1.0's requests between releases, but only on purpose. A change here means regenerating the
golden file (``pytest --regen-golden``) and adding a CHANGELOG line that says v1.0's requests changed."""

from __future__ import annotations

import collections
import hashlib
import json
import re
from datetime import date
from typing import Any

import pytest

from fakes import (
    JUDGE_MODEL,
    V1,
    FakeTools,
    Golden,
    JudgeFakes,
    RecordingJudge,
    ScriptedModel,
    gather,
    judge_call,
    saved_evidence,
    text_reply,
    tool_reply,
)
from web_evals import DIMENSIONS, JUDGE_VERSION, Citation, Judge, JudgeError, JudgeInput
from web_evals.scoring import judge_version, schema_check, scorer
from web_evals.scoring.answer_format import format_answer_for_judge
from web_evals.scoring.evidence import evidence_keys, report_text, verifier
from web_evals.scoring.evidence.evidence_report import EvidenceReport
from web_evals.scoring.scorer import score_answer

SCORED_DIMENSIONS = ("factual_accuracy", "coverage", "result_quality", "sources_cited", "hallucination")


REPORT = {
    "requirements": [{"id": "r1", "requirement": "revenue", "critical": True}],
    "checks": [{"id": "r1", "status": "covered"}],
    "verification": {
        "claims": [{"verdict": "supported", "claim": "rev $1", "evidence_url": "https://a"}],
        "citation_checks": [
            {"url": "https://ok", "claim": "c1", "supports": True},
            {"url": "https://bad", "claim": "c2", "supports": False},
        ],
        "hallucinations": [{"what": "fake CFO"}],
        "summary": "S",
    },
}


EVIDENCE = V1.evidence


def _item_for(provider: str) -> JudgeInput:
    """An answer to a question the version fact-checks with ``provider``."""
    for i in range(100):
        item = JudgeInput(question=f"Question {i}?", answer="A.")
        if (
            evidence_keys.evidence_provider(
                EVIDENCE.search_providers, evidence_keys.question_key(JUDGE_VERSION, item.question, None)
            )
            == provider
        ):
            return item
    raise AssertionError(provider)


def _dimension_prompts(fake_judge: JudgeFakes) -> dict[str, str]:
    """The prompt each dimension is graded with, for an answer with a schema and an empty fact-check."""
    judge = Judge(model=JUDGE_MODEL, valar_api_key="valar-test")
    item = JudgeInput(question="Q?", answer="A.", output_schema={"type": "object", "properties": {"a": {}}})
    evidence = saved_evidence(judge, item, {"verification": {}})
    judge.score(item, evidence)
    return fake_judge.model.graded()


def test_the_default_version_is_v1_0() -> None:
    assert JUDGE_VERSION == judge_version.load_version(JUDGE_VERSION).version == "web-evals-v1.0"
    assert (
        DIMENSIONS == V1.dimensions == Judge(model=JUDGE_MODEL, valar_api_key="k").dimensions and len(DIMENSIONS) == 6
    )
    assert V1.evidence.search_providers == ["nimble", "exa", "parallel"]


def test_provider_is_deterministic_and_uniform_across_answers() -> None:
    cfg = V1.evidence
    keys = [hashlib.sha256(str(i).encode()).hexdigest()[:32] for i in range(6000)]
    picks = [evidence_keys.evidence_provider(cfg.search_providers, k) for k in keys]
    assert picks == [evidence_keys.evidence_provider(cfg.search_providers, k) for k in keys]
    share = {p: n / len(keys) for p, n in collections.Counter(picks).items()}
    assert set(share) == {"nimble", "exa", "parallel"}
    assert all(abs(s - 1 / 3) < 0.03 for s in share.values()), share


@pytest.mark.parametrize("provider", ["nimble", "exa", "parallel"])
def test_gather_evidence_uses_the_chosen_providers_client_and_records_it(provider: str, fake_judge: JudgeFakes) -> None:
    evidence = Judge(model=JUDGE_MODEL, valar_api_key="valar-test").gather_evidence(_item_for(provider))
    assert set(fake_judge.providers()) == {provider}
    assert evidence.evidence_provider == provider


@pytest.mark.parametrize(("provider_attr", "recorded"), [(None, "custom"), ("parallel", "parallel")])
def test_tools_passed_in_are_recorded_as_what_served_the_calls(
    provider_attr: str | None, recorded: str, fake_judge: JudgeFakes
) -> None:
    tools = FakeTools(provider=provider_attr)
    evidence = Judge(model=JUDGE_MODEL, valar_api_key="valar-test").gather_evidence(
        _item_for("exa"), tools
    )  # not the key's pick
    assert evidence.evidence_provider == recorded
    assert len(tools.calls) == 2 and fake_judge.web_calls == []


DATED = ("factual_accuracy", "coverage", "result_quality", "sources_cited", "hallucination")


@pytest.mark.parametrize("dimension", DATED)
def test_a_dated_prompt_is_dated_with_the_judging_date(dimension: str, fake_judge: JudgeFakes) -> None:
    p = _dimension_prompts(fake_judge)[dimension]
    assert re.search(r"Judge as of \d{4}-\d{2}-\d{2} \(the date the answer was checked", p)


def test_sources_cited_reads_the_citation_checks_with_typical_scores(fake_judge: JudgeFakes) -> None:
    p = _dimension_prompts(fake_judge)["sources_cited"]
    assert "Use the citation checks below" in p and "- Typical scores:" in p


def test_sources_cited_credits_only_the_answers_own_linked_sources(fake_judge: JudgeFakes) -> None:
    p = _dimension_prompts(fake_judge)["sources_cited"]
    assert "Pages the fact-checker found on its own" in p and "never raise this score" in p
    assert "with no URL) is weak support" in p and "score 6 or lower" in p


def test_citation_view_shows_every_checked_citation() -> None:
    cites = report_text.render_evidence(EvidenceReport.model_validate(REPORT), ["citation_checks_all"], EVIDENCE)
    assert "[supports] c1 — https://ok" in cites and "[does NOT support] c2 — https://bad" in cites
    assert report_text.render_evidence(
        EvidenceReport.model_validate({"verification": {}}), ["citation_checks_all"], EVIDENCE
    ) == ("No cited URLs were opened (budget exhausted or none cited).")
    assert "Cited URLs" not in report_text.render_evidence(
        EvidenceReport.model_validate(REPORT), ["citation_checks"], EVIDENCE
    )


def test_the_other_prompts_ignore_the_date(fake_judge: JudgeFakes) -> None:
    prompts = _dimension_prompts(fake_judge)
    assert set(prompts) == {*SCORED_DIMENSIONS, "schema_compliance"}
    for dimension, rendered in prompts.items():
        if dimension in DATED:
            continue
        assert "Judge as of" not in rendered and "{" not in rendered.split("Candidate answer:")[0], dimension


def test_evidence_failure_still_scores_sources_cited_and_result_quality() -> None:
    failure = JudgeError("nimble 503", error_type="provider_transient")
    judge = RecordingJudge()
    blob = scorer.score_answer(question="Q?", answer="A.", grade=judge, version_file=V1, evidence_error=failure)
    status = {m: e.status for m, e in blob.items()}
    assert status["result_quality"] == status["sources_cited"] == "scored"
    assert status["factual_accuracy"] == status["coverage"] == status["hallucination"] == "error"
    assert blob["sources_cited"].evidence == "unavailable"
    assert "Evidence unavailable: the fact-check stage failed" in judge.prompts["sources_cited"]


def test_result_quality_reads_the_fact_check_and_scores_without_it_if_it_failed() -> None:
    version_file = V1
    report = {"verification": {"claims": [{"claim": "Acme Labs exists", "verdict": "supported"}],
                               "missed_items": ["Beta Corp"], "hallucinations": [{"what": "Gamma Inc"}]}}  # fmt: skip
    judge = RecordingJudge()
    score_answer(
        question="q", answer="a", grade=judge, version_file=version_file, evidence=EvidenceReport.model_validate(report)
    )
    with_report = judge.prompts["result_quality"]
    assert "Acme Labs exists" in with_report and "Beta Corp" in with_report and "Gamma Inc" in with_report
    failed = JudgeError("down", error_type="provider_transient")
    blob = score_answer(question="q", answer="a", grade=judge, version_file=version_file, evidence_error=failed)
    assert blob["result_quality"].status == "scored" and blob["result_quality"].evidence == "unavailable"


RENDERED_REPORT = {
    "requirements": [{"id": "r1", "requirement": "rev", "critical": True}, "bare", {"id": "r2", "requirement": "m"}],
    "checks": [{"id": "r1", "status": "partial"}],
    "verification": {
        "claims": [{"claim": "c", "verdict": "supported", "correct_value": "v", "evidence_url": "u"}, "bare claim"],
        "citation_checks": [
            {"claim": "a", "url": "u", "supports": True},
            {"claim": "b", "url": "v", "supports": False},
            {"claim": "c", "url": "w"},
        ],
        "missed_items": ["m1"],
        "wrongly_included_items": ["w1"],
        "hallucinations": [{"what": "h"}, "h2"],
        "summary": "s",
    },
}


SECTIONS = [
    "requirements",
    "claims",
    "citation_checks_all",
    "citation_checks",
    "missed_items",
    "hallucinations",
    "summary",
]


AS_OF = date(2026, 1, 2)


SCHEMA = {"type": "object", "properties": {"a": {}, "b": {}}, "required": ["a", "b"]}
NULLABLE_SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": ["string", "null"]}, "b": {"type": ["string", "null"]}},
}


SCORED_REPORT = {
    "requirements": [{"id": "r1", "requirement": "rev", "critical": True}],
    "checks": [{"id": "r1", "status": "partial"}],
    "verification": {
        "claims": [{"claim": "c", "verdict": "supported", "evidence_url": "u"}],
        "citation_checks": [{"claim": "a", "url": "u", "supports": False}],
        "missed_items": ["m1"],
        "hallucinations": [{"what": "h"}],
        "summary": "s",
    },
}


def _rendered() -> list[Any]:
    client = ScriptedModel(["garbage", '{"score": 6, "text": "ok"}'])
    judge = judge_call(client, "some.unlisted")
    scorer.grade_prompt("P", judge=judge, texts=V1.scoring)
    evidence_requests = _evidence_requests()
    # What the verifier read back for the tool it named that doesn't exist, inside its tool_result block.
    unknown_tool = evidence_requests[3]["messages"][-1]["content"][0]["toolResult"]["content"][0]["text"]
    return [
        report_text.render_evidence(EvidenceReport.model_validate(RENDERED_REPORT), SECTIONS, EVIDENCE),
        report_text.render_evidence(
            EvidenceReport.model_validate({"verification": {}}), ["citation_checks_all"], EVIDENCE
        ),
        verifier.verifier_tools(EVIDENCE),
        unknown_tool.removeprefix("<tool_result>\n").removesuffix("\n</tool_result>"),
        schema_check.schema_field_check('{"a": "x", "b": ""}', SCHEMA, V1.scoring.schema_field_check),
        schema_check.schema_field_check('{"a": null, "b": "N/A"}', NULLABLE_SCHEMA, V1.scoring.schema_field_check),
        V1.scoring.schema_field_check.block,
        V1.scoring.evidence_unavailable_note,
        [c["messages"] for c in client.sent],
        evidence_requests,
    ]


def _evidence_requests() -> list[Any]:
    req = {"set_question": True, "requirements": [{"id": "r1", "requirement": "rev", "critical": True}]}
    replies = [
        text_reply(json.dumps(req)),
        text_reply(json.dumps({"checks": [{"id": "r1", "status": "covered"}]})),
        tool_reply("nope", {}),
        text_reply("not json"),
        text_reply(json.dumps({"claims": [], "summary": "ok"})),
    ]
    return gather(replies, question="Q", answer="A", schema=SCHEMA, tools=FakeTools(results="r", page="p"))[1]


def _rendered_dimension_prompts(**kwargs: Any) -> list[str]:
    judge = RecordingJudge()
    citations = [Citation(title="T", url="https://x.io")]
    answer = format_answer_for_judge('{"a": "x", "b": ""}', citations, version_file=V1)
    score_answer(
        question="Q?", answer=answer, output_schema=SCHEMA, grade=judge, version_file=V1, as_of=AS_OF, **kwargs
    )
    return sorted(judge.prompts.values())


def test_v1_0_requests_match_the_golden_file(golden: Golden) -> None:
    unavailable = JudgeError("x", error_type="provider_transient")
    golden(
        "v1_0_requests.json",
        {
            "requests": _rendered(),
            "dimension_prompts": [
                _rendered_dimension_prompts(evidence=EvidenceReport.model_validate(SCORED_REPORT)),
                _rendered_dimension_prompts(evidence_error=unavailable),
            ],
        },
        "v1.0's requests changed: if on purpose, regenerate the file (pytest --regen-golden) and say in CHANGELOG "
        "that v1.0's requests changed",
    )


@pytest.mark.parametrize("dimension", ["factual_accuracy", "coverage", "result_quality", "schema_compliance"])
def test_an_open_rubric_keeps_the_prompts_data_tags(dimension: str, fake_judge: JudgeFakes) -> None:
    p = _dimension_prompts(fake_judge)[dimension]
    assert "Text inside the tags below" in p and "<answer>\nA.\n</answer>" in p
    assert "Use values in between." in p and "- Your score must match your rationale" in p
