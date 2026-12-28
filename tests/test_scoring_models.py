"""The scoring module's declarations."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from tests.fixtures import prompt, response
from webench.errors import NoNeutralEvidenceVendor, ScorerNotConfigured, ScoringStopped, WebenchError
from webench.scoring.judge_shapes import Citation, JudgeInput
from webench.scoring.protocol import EvidenceRecord, ScoreItem
from webench.scoring.run import ScoreSummary
from webench.vendors.errors import is_out_of_credit

T = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)


def evidence(**kw: object) -> EvidenceRecord:
    base: dict[str, object] = {
        "scorer_version": "web-evals-v1.0@1.0.0",
        "evidence_key": "0" * 32,
        "evidence_vendor": "exa",
        "web_evals": {"key": "0" * 32},
        "ok": True,
        "gathered_at": T,
    }
    return EvidenceRecord.model_validate(base | kw)


def test_evidence_record_defaults() -> None:
    ev = evidence()
    assert ev.schema_version == 1
    assert (ev.error, ev.tokens_in, ev.tokens_out, ev.cost_usd) == (None, 0, 0, None)


def test_evidence_record_round_trips() -> None:
    ev = evidence(ok=False, error="search failed", tokens_in=100, tokens_out=10)
    assert EvidenceRecord.model_validate_json(ev.model_dump_json()) == ev


def test_evidence_record_refuses_unknown_fields_and_versions() -> None:
    with pytest.raises(ValidationError):
        evidence(extra_field=1)
    with pytest.raises(ValidationError):
        evidence(schema_version=2)


def test_evidence_record_is_frozen() -> None:
    with pytest.raises(ValidationError):
        evidence().ok = False  # type: ignore[misc]


def test_score_item_holds_prompt_response_vendor() -> None:
    item = ScoreItem(prompt=prompt("p1"), response=response("p1"), vendor="exa")
    assert (item.prompt.id, item.response.prompt_id, item.vendor) == ("p1", "p1", "exa")


def test_judge_input_defaults() -> None:
    ji = JudgeInput(question="q", answer="a")
    assert (ji.citations, ji.output_schema) == ([], None)
    assert Citation(url="https://a.example").title is None


def test_score_summary_fields() -> None:
    names = list(ScoreSummary.model_fields)
    assert names == [
        "scored",
        "partial",
        "errors",
        "timeouts",
        "reused_evidence",
        "skipped",
        "stopped",
        "cost_usd",
        "known_usd",
    ]


def test_errors_are_webench_errors() -> None:
    summary = ScoreSummary(
        scored=0,
        partial=0,
        errors=0,
        timeouts=0,
        reused_evidence=0,
        skipped=0,
        stopped="HTTP 402",
        cost_usd=None,
        known_usd=0.0,
    )
    stopped = ScoringStopped("HTTP 402", summary)
    assert (stopped.reason, stopped.summary.stopped) == ("HTTP 402", "HTTP 402")
    no_vendor = NoNeutralEvidenceVendor("nimble", ("nimble",))
    assert (no_vendor.answering_vendor, no_vendor.allowed) == ("nimble", ("nimble",))
    for e in (ScorerNotConfigured("no key"), stopped, no_vendor):
        assert isinstance(e, WebenchError)


@pytest.mark.parametrize(
    "text",
    [
        "HTTP 402 from exa",
        "exa search failed (402)",
        "anthropic: billing_error",
        "Your credit balance is too low",
        "insufficient credits",
        "Insufficient_funds",
        "insufficient balance",
        "402 Payment Required",
    ],
)
def test_billing_pattern_matches(text: str) -> None:
    assert is_out_of_credit(text)


@pytest.mark.parametrize("text", ["HTTP 429 rate limited", "timeout", "HTTP 500", "4020 results"])
def test_billing_pattern_ignores_other_errors(text: str) -> None:
    assert not is_out_of_credit(text)
