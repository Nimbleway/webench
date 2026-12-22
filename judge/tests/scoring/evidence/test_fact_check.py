"""The fact-check: the evidence pipeline and how score_answer reads its report. Each stage's reply must have the shape
its prompt asks for: a reply that doesn't is asked again once, with what was wrong, and a second bad reply is the
evidence's error, never a report built on a misread reply."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import pytest

from fakes import (
    COMP,
    JUDGE_MODEL,
    QUOTA,
    REQ,
    V1,
    VERIFIED,
    FakeHTTP,
    FakeResponse,
    FakeTools,
    RecordingJudge,
    gather,
    saved_evidence,
    text_reply,
    tool_reply,
)
from web_evals import Evidence, Judge, JudgeError, JudgeInput
from web_evals.clients.evidence import providers
from web_evals.errors import EvidenceAuthError
from web_evals.scoring.evidence import fact_check, report_text, verdicts
from web_evals.scoring.evidence.evidence_report import (
    EvidenceReport,
    ReportCheck,
    ReportCitation,
    ReportClaim,
    ReportRequirement,
    ReportVerification,
)
from web_evals.scoring.judge_version import JudgeVersion
from web_evals.scoring.replies import shape_error
from web_evals.scoring.scorer import score_answer

EVIDENCE = V1.evidence


def _happy_replies() -> list[dict]:
    return [
        text_reply(json.dumps(REQ)),
        text_reply(json.dumps(COMP)),
        tool_reply("web_search", {"query": "nvidia fy25 revenue"}),
        text_reply(json.dumps(VERIFIED)),
    ]


def _with_budgets(**changes: Any) -> JudgeVersion:
    evidence = V1.evidence
    budgets = evidence.budgets.model_copy(update=changes)
    return V1.model_copy(update={"evidence": evidence.model_copy(update={"budgets": budgets})})


def test_version_file_carries_the_whole_evidence_pipeline() -> None:
    ev = V1.evidence
    for key in (
        "requirements_prompt",
        "completeness_prompt",
        "verify_system_prompt",
        "budgets",
        "metric_sections",
        "reference_block",
    ):
        assert getattr(ev, key), key
    ev.verify_system_prompt.format(**ev.budgets.model_dump())  # every placeholder is a budget
    assert set(ev.metric_sections) <= {
        "factual_accuracy",
        "coverage",
        "result_quality",
        "sources_cited",
        "hallucination",
    }


def test_fact_check_runs_stages_and_uses_verifier_without_temperature() -> None:
    tools = FakeTools()
    report, calls = gather(_happy_replies(), schema={"type": "object"}, tools=tools)

    assert report.requirements[0].id == "r1"
    assert report.checks == [ReportCheck.model_validate(c) for c in COMP["checks"]]
    assert report.verification.summary == "Mostly right."
    assert len(report.tool_calls) == 1 and tools.calls[0][0] == "search"
    assert "usage" not in report  # Evidence.usage counts these calls
    assert all(c["modelId"] == "m" for c in calls)
    assert all("temperature" not in c["inferenceConfig"] for c in calls)
    # toolConfig stays on every verify-loop call once tool blocks are in the history
    assert all("toolConfig" in c for c in calls[2:])


def test_tool_budget_is_enforced() -> None:
    version = _with_budgets(max_tool_calls=1)
    replies = [
        text_reply(json.dumps(REQ)),
        text_reply(json.dumps(COMP)),
        tool_reply("web_search", {"query": "a"}),
        tool_reply("fetch_page", {"url": "https://b"}),
        text_reply(json.dumps(VERIFIED)),
    ]
    tools = FakeTools()
    report, calls = gather(replies, tools=tools, version=version)

    assert len(tools.calls) == 1 and len(report.tool_calls) == 1
    last_result = calls[-1]["messages"][-1]["content"][0]["toolResult"]["content"][0]["text"]
    assert "budget used up" in last_result


def test_one_turn_cannot_ask_past_the_tool_budget() -> None:
    version = _with_budgets(max_tool_calls=2)
    many = tool_reply("web_search", {"query": "q0"}, "t0")
    many["output"]["message"]["content"] = [
        {"toolUse": {"toolUseId": f"t{i}", "name": "web_search", "input": {"query": f"q{i}"}}} for i in range(5)
    ]
    replies = [text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)), many, text_reply(json.dumps(VERIFIED))]
    tools = FakeTools()
    report, calls = gather(replies, tools=tools, version=version)

    assert len(tools.calls) == 2 and len(report.tool_calls) == 2
    results = [c["toolResult"]["content"][0]["text"] for c in calls[-1]["messages"][-1]["content"]]
    assert len(results) == 5 and all("budget used up" in r for r in results[2:])
    assert not any("budget used up" in r for r in results[:2])


def test_some_tool_errors_go_back_to_the_model_and_are_recorded() -> None:
    replies = [
        text_reply(json.dumps(REQ)),
        text_reply(json.dumps(COMP)),
        tool_reply("web_search", {"query": "a"}),
        tool_reply("fetch_page", {"url": "https://ir.example"}),
        text_reply(json.dumps(VERIFIED)),
    ]
    report, calls = gather(replies, tools=FakeTools(fail=RuntimeError("502")))
    results = [
        c["toolResult"]["content"][0]["text"] for m in calls[-1]["messages"] for c in m["content"] if "toolResult" in c
    ]
    assert any(r.startswith("<tool_result>\nTool error") for r in results)
    assert "<tool_result>\npage text\n</tool_result>" in results
    assert report.verification and report.tool_errors == 1 and len(report.tool_calls) == 2


def test_evidence_with_every_tool_call_failed_is_an_error_not_a_blind_report(
    backoff_waits: list[float],
) -> None:
    # Nimble trial quota ran out mid-run (2026-10-06): every call failed, the verifier wrote a
    # report anyway and all six scores were produced without evidence. Never again.
    verify = [tool_reply("web_search", {"query": "a"}), text_reply(json.dumps(VERIFIED))]
    replies = [text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)), *verify, *verify, *verify]
    with pytest.raises(JudgeError) as ei:
        gather(replies, tools=FakeTools(fail=RuntimeError("502")))
    assert ei.value.error_type == "provider_transient" and "no web results" in str(ei.value)
    assert backoff_waits == [fact_check.EVIDENCE_RETRY_WAIT_S, 2 * fact_check.EVIDENCE_RETRY_WAIT_S]


@pytest.mark.usefixtures("no_backoff")
def test_evidence_is_verified_again_after_a_short_nimble_outage() -> None:
    # Every web call of the verify loop failed: a short provider outage, not a blind report.

    failed: list[str] = []

    def blip_once(query: str) -> str:
        if not failed:
            failed.append(query)
            raise RuntimeError("500")
        return "- NVIDIA IR | https://ir.nvidia.com\n  revenue $130.5B"

    verify = [tool_reply("web_search", {"query": "a"}), text_reply(json.dumps(VERIFIED))]
    replies = [text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)), *verify, *verify]
    report, _ = gather(replies, tools=FakeTools(results=blip_once))
    assert report.verification and report.tool_errors == 0


def test_auth_or_quota_errors_end_the_fact_check() -> None:
    replies = [
        text_reply(json.dumps(REQ)),
        text_reply(json.dumps(COMP)),
        tool_reply("web_search", {"query": "a"}),
        text_reply(json.dumps(VERIFIED)),
    ]
    with pytest.raises(EvidenceAuthError, match="402 quota"):
        gather(replies, tools=FakeTools(fail=EvidenceAuthError("402 quota")))


def test_a_page_whose_text_starts_like_a_tool_error_is_not_a_failed_call() -> None:
    replies = [
        text_reply(json.dumps(REQ)),
        text_reply(json.dumps(COMP)),
        tool_reply("fetch_page", {"url": "https://docs.example/errors"}),
        text_reply(json.dumps(VERIFIED)),
    ]
    report, _ = gather(replies, tools=FakeTools(page="Tool error: a page that documents a tool's error messages"))
    assert report.tool_errors == 0 and len(report.tool_calls) == 1


@pytest.mark.parametrize("body", [None, QUOTA], ids=["empty", "quota"])
def test_a_page_read_refused_with_a_403_is_one_failed_call_the_verifier_reads(
    body: dict[str, Any] | None, http: FakeHTTP
) -> None:
    reader = providers.NimbleProvider(api_key="k")
    http.replies.append(FakeResponse(403, body))
    replies = [
        text_reply(json.dumps(REQ)),
        text_reply(json.dumps(COMP)),
        tool_reply("fetch_page", {"url": "https://example.com/blocked"}),
        tool_reply("web_search", {"query": "nvidia"}, "t2"),
        text_reply(json.dumps(VERIFIED)),
    ]
    report, calls = gather(replies, tools=FakeTools(page=lambda url: reader.fetch(url, page_chars=8_000)))
    result = calls[3]["messages"][-1]["content"][0]["toolResult"]["content"][0]["text"]
    assert result.startswith("<tool_result>\nTool error: EvidenceRefused: Nimble refused this request (403)")
    assert report.tool_errors == 1 and len(report.tool_calls) == 2


def test_render_evidence_respects_sections() -> None:
    report = {"requirements": REQ["requirements"], "checks": COMP["checks"], "verification": VERIFIED}
    full = report_text.render_evidence(
        EvidenceReport.model_validate(report),
        ["requirements", "claims", "citation_checks", "missed_items", "hallucinations", "summary"],
        EVIDENCE,
    )
    assert "[covered] (critical) NVIDIA revenue" in full
    assert "[supported] NVIDIA FY25 revenue $130.5B — https://ir.nvidia.com" in full
    assert "[citation does not support claim] margin 75%" in full
    assert "Hallucinations: invented CFO quote" in full

    halluc = report_text.render_evidence(EvidenceReport.model_validate(report), ["claims", "hallucinations"], EVIDENCE)
    assert "NVIDIA revenue" not in halluc.split("Checked claims:")[0]
    assert "Fact-checker summary" not in halluc


def test_one_evidence_report_serves_every_dimension() -> None:
    report = {
        "requirements": REQ["requirements"],
        "checks": COMP["checks"],
        "verification": VERIFIED,
        "tool_calls": ["web_search:x"],
        "seconds": 1.0,
    }
    judge = RecordingJudge(score=7)
    blob = score_answer(
        question="Q?",
        answer="A.",
        grade=judge,
        version_file=V1,
        evidence=EvidenceReport.model_validate(report),
    )

    assert {
        "factual_accuracy",
        "coverage",
        "result_quality",
        "sources_cited",
        "schema_compliance",
        "hallucination",
    } <= set(blob)
    assert all(blob[m].status == "scored" for m in blob if m != "schema_compliance")
    assert blob["schema_compliance"].status == "not_applicable"  # no output schema
    with_reference = [p for p in judge.prompts.values() if "Fact-check report" in p]
    assert len(with_reference) == 5  # every scored dimension: schema_compliance has no schema here


def test_saved_evidence_scores_without_gathering() -> None:
    report = {"verification": VERIFIED, "tool_calls": ["web_search:x"]}
    blob = score_answer(
        question="Q?",
        answer="A.",
        grade=RecordingJudge(score=7),
        version_file=V1,
        evidence=EvidenceReport.model_validate(report),
    )
    assert blob["factual_accuracy"].score == 7.0


def test_one_turns_tool_calls_run_together_and_return_in_the_order_asked() -> None:
    together = threading.Barrier(2, timeout=10)  # passes only if both calls are in flight at once

    def slow_first(query: str) -> str:
        together.wait()
        time.sleep(0.05 if query == "first" else 0)
        return f"rows for {query}"

    two = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {"toolUse": {"toolUseId": "a", "name": "web_search", "input": {"query": "first"}}},
                    {"toolUse": {"toolUseId": "b", "name": "web_search", "input": {"query": "second"}}},
                ],
            }
        },
        "usage": {"inputTokens": 1, "outputTokens": 1},
    }
    replies = [text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)), two, text_reply(json.dumps(VERIFIED))]
    report, calls = gather(replies, tools=FakeTools(results=slow_first))
    results = calls[-1]["messages"][-1]["content"]
    assert [(r["toolResult"]["toolUseId"], r["toolResult"]["content"][0]["text"]) for r in results] == [
        ("a", "<tool_result>\nrows for first\n</tool_result>"),
        ("b", "<tool_result>\nrows for second\n</tool_result>"),
    ]
    assert report.tool_calls == ['web_search:{"query": "first"}', 'web_search:{"query": "second"}']


def test_a_hash_before_a_cited_url_keeps_it_a_citation() -> None:
    check = ReportCitation(url="https://example.com/ir", supports=False)
    answer = "# Revenue\nBuilt in C#. Sources:\n[1] IR — https://example.com/ir."
    out = verdicts.split_citation_checks(ReportVerification(citation_checks=[check]), answer)
    assert out.citation_checks == [check]


def test_a_url_the_answer_only_contains_a_prefix_of_is_not_its_citation() -> None:
    checks = [
        ReportCitation(url="https://example.com/ir"),
        ReportCitation(url="example.com"),
        ReportCitation(url="https://www.Example.com/ir-2019/archive/"),
    ]
    out = verdicts.split_citation_checks(
        ReportVerification(citation_checks=checks), "See https://example.com/ir-2019/archive"
    )
    assert out.citation_checks == checks[2:]
    assert out.independent_checks == checks[:2]


def test_fact_check_keeps_only_the_answers_own_citations() -> None:
    report, _ = gather(_happy_replies(), answer="A, from https://ir.nvidia.com.")
    verification = report.verification
    assert verification.citation_checks == []
    assert [c.url for c in verification.independent_checks] == ["https://x.example"]


def test_claims_judged_without_a_web_call_are_unverifiable() -> None:
    # The verifier's own belief is no evidence (a "reformat this given data" task has nothing to look up): its
    # verdicts become unverifiable, URL or not, and the report still says no web call was made.
    verified = {
        **VERIFIED,
        "claims": [
            {"claim": "with a URL", "verdict": "supported", "evidence_url": "https://ir.nvidia.com"},
            {"claim": "without one", "verdict": "contradicted", "correct_value": 3},
            {"claim": "already unverifiable", "verdict": "unverifiable"},
        ],
    }
    replies = [text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)), text_reply(json.dumps(verified))]
    report, _ = gather(replies, answer="A, see https://x.example")
    assert [(c.verdict, c.verifier_verdict, c.evidence_url_unseen) for c in report.verification.claims] == [
        ("unverifiable", "supported", True),
        ("unverifiable", "contradicted", True),
        ("unverifiable", None, False),
    ]
    [citation] = report.verification.citation_checks
    assert (citation.supports, citation.verifier_supports, citation.unopened) == (None, False, True)
    assert report.tool_calls == [] and report.claim_support_rate() == 0.0 and report.citation_precision() is None
    assert report.skipped is None


def test_claims_judged_without_a_web_call_are_scored() -> None:
    replies = [text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)), text_reply(json.dumps(VERIFIED))]
    report, _ = gather(replies)
    blob = score_answer(question="Q", answer="A", output_schema=None, grade=RecordingJudge(), version_file=V1,
                        evidence=report)  # fmt: skip
    assert {d.status for name, d in blob.items() if name != "schema_compliance"} == {"scored"}
    assert all(d.evidence is None for d in blob.values())


def test_with_a_web_call_a_claim_without_a_url_keeps_its_verdict() -> None:
    claim = ReportClaim(claim="c", verdict="supported")
    checked = verdicts.flag_unseen_evidence(ReportVerification(claims=[claim]), set(), set(), web_calls=True)
    assert checked.claims == [claim]


def test_no_web_call_is_made_once_the_time_budget_is_spent() -> None:
    version = _with_budgets(max_seconds=-1)
    tools = FakeTools()
    replies = [*_happy_replies()[:3], text_reply(json.dumps({"claims": [], "summary": "out of time"}))]
    report, _ = gather(replies, tools=tools, version=version)
    assert tools.calls == [] and report.tool_calls == []


def test_a_verdict_resting_on_a_url_the_verifier_never_saw_is_unverified() -> None:
    verified = {
        "claims": [
            {"claim": "seen", "verdict": "supported", "evidence_url": "https://ir.nvidia.com"},
            {"claim": "made up", "verdict": "supported", "evidence_url": "https://made.up/report"},
        ],
        "citation_checks": [{"url": "https://cited.example/a", "claim": "c", "supports": True}],
        "summary": "ok",
    }
    replies = [*_happy_replies()[:3], text_reply(json.dumps(verified))]
    report, _ = gather(replies, answer="A, see https://cited.example/a")
    seen, made_up = report.verification.claims
    assert seen.verdict == "supported" and not seen.evidence_url_unseen
    assert (made_up.verdict, made_up.verifier_verdict, made_up.evidence_url_unseen) == (
        "unverifiable",
        "supported",
        True,
    )
    [citation] = report.verification.citation_checks
    assert citation.supports is None and citation.verifier_supports is True and citation.unopened is True
    text = report_text.render_evidence(report, ["claims", "citation_checks_all"], V1.evidence)
    assert "never searched or opened" in text and "never opened" in text


def test_saved_evidence_reads_back_to_the_same_report_text() -> None:
    verified = {
        "claims": [
            {"claim": "seen", "verdict": "supported", "evidence_url": "https://ir.nvidia.com", "evidence": "p. 3"},
            {"claim": "made up", "verdict": "contradicted", "evidence_url": "https://made.up/r", "correct_value": 2},
        ],
        "citation_checks": [
            {"url": "https://cited.example/a", "claim": "c", "supports": True},
            {"url": "https://other.example", "claim": "d", "supports": False},
        ],
        "missed_items": ["m1", 2],
        "wrongly_included_items": ["w1"],
        "hallucinations": [{"what": "invented CFO quote", "kind": "fabricated"}],
        "summary": "ok",
    }
    answer = "A, see https://cited.example/a"
    report, _ = gather([*_happy_replies()[:3], text_reply(json.dumps(verified))], answer=answer)
    evidence = saved_evidence(
        Judge(model=JUDGE_MODEL, valar_api_key="x"), JudgeInput(question="Q?", answer=answer), report
    )

    loaded = Evidence.model_validate_json(evidence.model_dump_json())
    assert loaded == evidence and loaded.report is not None
    sections = sorted(report_text.REPORT_SECTIONS)
    assert report_text.render_evidence(loaded.report, sections, V1.evidence) == report_text.render_evidence(
        report, sections, V1.evidence
    )


def _gather(*replies: dict[str, Any]) -> tuple[EvidenceReport, list[dict[str, Any]]]:
    return gather(list(replies), question="Revenue?", answer="Revenue was $5B (https://a.example).")


def _text(call: dict[str, Any]) -> str:
    return call["messages"][-1]["content"][0]["text"]


def test_a_requirements_reply_of_the_wrong_shape_is_asked_again() -> None:
    bad = {"requirements": ["revenue"]}  # strings where objects belong
    report, calls = _gather(
        text_reply(json.dumps(bad)), text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)),
        tool_reply("web_search", {"query": "revenue"}), text_reply(json.dumps(VERIFIED)),
    )  # fmt: skip
    assert report.requirements == [ReportRequirement.model_validate(r) for r in REQ["requirements"]]
    assert _text(calls[1]).startswith(_text(calls[0])) and "requirements" in _text(calls[1])[len(_text(calls[0])) :]


def test_a_completeness_reply_wrong_twice_is_the_evidences_error() -> None:
    bad = {"checks": [{"id": "r1", "status": "done"}]}
    with pytest.raises(JudgeError) as err:
        _gather(text_reply(json.dumps(REQ)), text_reply(json.dumps(bad)), text_reply(json.dumps(bad)))
    assert err.value.error_type == "parse" and "status" in str(err.value)


def test_a_verification_of_the_wrong_shape_gets_the_repair_turn_with_what_was_wrong() -> None:
    bad = {"claims": ["revenue $5B is right"], "summary": "ok"}
    report, calls = _gather(
        text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)), tool_reply("web_search", {"query": "revenue"}),
        text_reply(json.dumps(bad)), text_reply(json.dumps(VERIFIED)),
    )  # fmt: skip
    assert report.verification.claims == [ReportClaim.model_validate(c) for c in VERIFIED["claims"]]
    repair = _text(calls[-1])
    assert "claims" in repair and repair != V1.evidence.repair_prompt


def test_a_verification_writing_a_field_the_checks_set_wrongly_gets_the_repair_turn() -> None:
    bad = {**VERIFIED, "independent_checks": "none"}  # a field ``verdicts`` sets, not one the verifier is asked for
    report, calls = _gather(
        text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)), tool_reply("web_search", {"query": "revenue"}),
        text_reply(json.dumps(bad)), text_reply(json.dumps(VERIFIED)),
    )  # fmt: skip
    assert "independent_checks" in _text(calls[-1]) and report.verification.summary == VERIFIED["summary"]


def test_a_verification_wrong_twice_is_the_evidences_error() -> None:
    bad = {"claims": [{"claim": "x", "verdict": "probably"}], "summary": "ok"}
    with pytest.raises(JudgeError) as err:
        _gather(
            text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)), tool_reply("web_search", {"query": "r"}),
            text_reply(json.dumps(bad)), text_reply(json.dumps(bad)),
        )  # fmt: skip
    assert err.value.error_type == "parse" and "verdict" in str(err.value)


def test_a_verification_that_is_not_json_still_gets_the_plain_repair_turn() -> None:
    report, calls = _gather(
        text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)), tool_reply("web_search", {"query": "r"}),
        text_reply("I checked it, all fine."), text_reply(json.dumps(VERIFIED)),
    )  # fmt: skip
    assert _text(calls[-1]) == V1.evidence.repair_prompt and report.verification.summary == VERIFIED["summary"]


def test_checks_match_requirements_by_a_normalised_id() -> None:
    req = {**REQ, "requirements": [{"id": 1, "requirement": "a"}, {"id": "R2", "requirement": "b"}]}
    comp = {"checks": [{"id": "1", "status": "covered"}, {"id": "r2", "status": "missing"}]}
    replies = [text_reply(json.dumps(req)), text_reply(json.dumps(comp)), *_happy_replies()[2:]]
    report, calls = gather(replies)
    assert len(calls) == 4  # no re-ask
    text = "\n".join(report_text._requirements(report, EVIDENCE.report_text))
    assert EVIDENCE.report_text.requirement_missing not in text


@pytest.mark.parametrize(
    ("checks", "problem"),
    [
        ([{"id": "r9", "status": "covered"}], "no check for requirement id(s) r1; checks for unknown id(s) r9"),
        ([{"id": "r1", "status": "covered"}, {"id": "R1", "status": "missing"}], "more than one check for id(s) r1"),
    ],
)
def test_checks_that_dont_match_the_requirements_are_asked_again(checks: list, problem: str) -> None:
    replies = [text_reply(json.dumps(REQ)), text_reply(json.dumps({"checks": checks})), *_happy_replies()[1:]]
    report, calls = gather(replies)
    assert problem in calls[2]["messages"][0]["content"][0]["text"]  # the re-ask says what was wrong
    assert report.checks == [ReportCheck.model_validate(c) for c in COMP["checks"]]


def test_a_verification_writing_a_field_the_checks_set_is_told_in_the_shape_checks_words() -> None:
    bad = {**VERIFIED, "independent_checks": "none"}  # a field ``verdicts`` sets: only ReportVerification refuses it
    _, calls = _gather(
        text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)), tool_reply("web_search", {"query": "revenue"}),
        text_reply(json.dumps(bad)), text_reply(json.dumps(VERIFIED)),
    )  # fmt: skip
    wrong = shape_error(ReportVerification, bad)
    assert wrong is not None and _text(calls[-1]) == EVIDENCE.repair_shape_prompt.format(error=wrong)


def test_a_tool_the_verifier_makes_up_is_no_web_call() -> None:
    # Only a made-up tool was called: no web call was made, so a verdict without a URL is the verifier's own belief.
    verified = {**VERIFIED, "claims": [{"claim": "c", "verdict": "supported"}]}
    replies = [
        text_reply(json.dumps(REQ)),
        text_reply(json.dumps(COMP)),
        tool_reply("google_search", {"query": "a"}),
        text_reply(json.dumps(verified)),
    ]
    tools = FakeTools()
    report, _ = gather(replies, tools=tools)
    assert tools.calls == [] and report.tool_calls == []
    assert [c.verdict for c in report.verification.claims] == ["unverifiable"]


def test_a_made_up_tool_doesnt_hide_that_every_web_call_failed(backoff_waits: list[float]) -> None:
    made_up_and_failed = tool_reply("web_search", {"query": "a"})
    made_up_and_failed["output"]["message"]["content"].append(
        {"toolUse": {"toolUseId": "t-made-up", "name": "google_search", "input": {"query": "a"}}}
    )
    verify = [made_up_and_failed, text_reply(json.dumps(VERIFIED))]
    replies = [text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)), *verify, *verify, *verify]
    with pytest.raises(JudgeError, match="all 1 tool calls failed"):
        gather(replies, tools=FakeTools(fail=RuntimeError("502")))
    assert len(backoff_waits) == 2


def test_a_made_up_tool_still_uses_up_the_tool_budget() -> None:
    version = _with_budgets(max_tool_calls=1)
    replies = [
        text_reply(json.dumps(REQ)),
        text_reply(json.dumps(COMP)),
        tool_reply("google_search", {"query": "a"}),
        tool_reply("web_search", {"query": "b"}),
        text_reply(json.dumps(VERIFIED)),
    ]
    tools = FakeTools()
    report, _ = gather(replies, tools=tools, version=version)
    assert tools.calls == [] and report.tool_calls == []


@pytest.mark.parametrize(("value", "shown"), [(0, "0"), (False, "False"), ("$5B", "$5B"), (None, None), ("  ", None)])
def test_a_correct_value_is_shown_unless_there_is_none(value: Any, shown: str | None) -> None:
    claim = ReportClaim(claim="c", verdict="contradicted", correct_value=value)
    report = EvidenceReport(verification=ReportVerification(claims=[claim]))
    [line] = report_text._claims(report, EVIDENCE.report_text)[1:]
    suffix = EVIDENCE.report_text.claim_correct_value.format(correct_value=shown)
    assert line.endswith(suffix) if shown is not None else "evidence says" not in line


def test_requirement_ids_that_read_as_one_are_asked_again() -> None:
    # ``1`` and ``"1"`` are one id to the checks: one check would cover both, or two would fail the evidence.
    twice = {**REQ, "requirements": [{"id": 1, "requirement": "a"}, {"id": "1", "requirement": "b"}]}
    replies = [text_reply(json.dumps(twice)), *_happy_replies()]
    report, calls = gather(replies)
    assert "requirement id(s) 1 given more than once" in _text(calls[1])
    assert report.requirements == [ReportRequirement.model_validate(r) for r in REQ["requirements"]]


def test_a_fact_check_that_fails_after_its_web_calls_says_which_calls_it_made() -> None:
    # They were made, so they cost: the failure carries them for the evidence to record.
    bad = {"claims": [{"claim": "x", "verdict": "probably"}], "summary": "ok"}
    with pytest.raises(JudgeError) as err:
        _gather(
            text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)), tool_reply("web_search", {"query": "r"}),
            text_reply(json.dumps(bad)), text_reply(json.dumps(bad)),
        )  # fmt: skip
    assert err.value.tool_calls == ['web_search:{"query": "r"}']


def test_a_fact_check_whose_web_calls_all_failed_says_which_it_made(backoff_waits: list[float]) -> None:
    verify = [tool_reply("web_search", {"query": "a"}), text_reply(json.dumps(VERIFIED))]
    replies = [text_reply(json.dumps(REQ)), text_reply(json.dumps(COMP)), *verify, *verify, *verify]
    with pytest.raises(JudgeError) as err:
        gather(replies, tools=FakeTools(fail=RuntimeError("502")))
    assert err.value.tool_calls == ['web_search:{"query": "a"}']
