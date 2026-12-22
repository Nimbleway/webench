"""One answer's failure stays that answer's; a setting every call would fail on stops the run."""

from pathlib import Path

import pytest
from botocore.exceptions import NoCredentialsError, NoRegionError

from fakes import JUDGE_MODEL, MODEL_ARGS, FakeRuntime, JudgeFakes, answers_file, question_of, read_rows, saved_evidence
from web_evals import Judge, JudgeInput, JudgeNotConfigured, cli
from web_evals.clients.common import error_type_for_status
from web_evals.clients.models.bedrock_client import BedrockClient, BedrockError
from web_evals.scoring import judge_version
from web_evals.scoring.evidence import report_text
from web_evals.scoring.evidence.evidence_report import EvidenceReport

GOOD = {"verification": {"claims": []}, "tool_calls": ["web_search:a"], "seconds": 1.0}
# A verifier reply with strings where objects belong: the JSON parser accepts any dict.
ODD = {
    "verification": {"claims": ["Nadella is CEO"], "hallucinations": ["made-up date"]},
    "requirements": ["name the CEO"],
    "tool_calls": ["web_search:a"],
    "seconds": 1.0,
    "evidence_provider": "exa",
}


def _answers(tmp_path: Path, n: int) -> Path:
    return answers_file(tmp_path, *({"id": f"a{i}", "question": f"q{i}", "answer": "x"} for i in range(n)))


def test_an_odd_verifier_reply_is_scored_not_raised(fake_judge: JudgeFakes) -> None:
    judge = Judge(model=JUDGE_MODEL, valar_api_key="valar-test")
    item = JudgeInput(question="q", answer="a")
    evidence = saved_evidence(judge, item, ODD)
    judgement = judge.score(item, evidence)
    assert judgement.overall is not None and judgement.dimensions["coverage"].score == 7.0
    text = report_text.render_evidence(
        EvidenceReport.model_validate(ODD),
        ["requirements", "claims", "hallucinations"],
        judge_version.load_version(judge.version).evidence,
    )
    assert "Nadella is CEO" in text and "made-up date" in text and "name the CEO" in text


def test_one_answers_unexpected_error_is_its_row_and_the_run_goes_on(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    # A reply out of shape (a ValidationError) for q1 only: a bug, not a blip.
    fake_judge.model.replies["requirements"] = lambda request: {"output": {}} if question_of(request) == "q1" else None
    out = tmp_path / "scores.jsonl"
    assert cli.main(["score", *MODEL_ARGS, str(_answers(tmp_path, 3)), "-o", str(out), "--concurrency", "1"]) == 1
    rows = read_rows(out)
    assert [r["id"] for r in rows] == ["a0", "a1", "a2"]
    assert rows[1]["error"].startswith("failed: ValidationError")
    assert rows[0]["judgement"]["overall"] == rows[2]["judgement"]["overall"] is not None


def test_a_bad_valar_window_stops_the_run_with_exit_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VALAR_API_KEY", "valar-test")
    monkeypatch.setenv("WEB_EVALS_VALAR_WINDOW", "fast")  # not asap, priority, standard or flex
    assert cli.main(["score", *MODEL_ARGS, str(_answers(tmp_path, 2)), "-o", str(tmp_path / "s.jsonl")]) == 2


def test_gather_and_score_without_a_key_raise_judge_not_configured() -> None:
    judge = Judge(model=JUDGE_MODEL)
    item = JudgeInput(question="q", answer="a")
    with pytest.raises(JudgeNotConfigured):
        judge.gather_evidence(item)
    evidence = saved_evidence(judge, item, GOOD)
    with pytest.raises(JudgeNotConfigured):
        judge.score(item, evidence)


@pytest.mark.parametrize("error", [NoCredentialsError(), NoRegionError()])
def test_aws_setup_errors_are_fatal_not_retried(error: Exception) -> None:
    with pytest.raises(BedrockError) as raised:
        BedrockClient(FakeRuntime([error])).converse(
            {"modelId": "m", "messages": [], "inferenceConfig": {"maxTokens": 5}}
        )
    assert raised.value.error_type == "provider_fatal"
    assert raised.value.error_type == "provider_fatal"


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (None, "provider_transient"),  # no answer at all: a dropped connection
        (429, "provider_transient"),
        (529, "provider_transient"),  # a model host overloaded
        (400, "provider_rejected"),
        (413, "provider_rejected"),
        (401, "provider_fatal"),
        (404, "provider_fatal"),
        (402, "provider_fatal"),  # the account: out of credit
        (524, "provider_transient"),  # any 5xx, such as a proxy's timeout
        (507, "provider_transient"),
        (418, "provider_rejected"),  # any other 4xx: this request only
    ],
)
def test_every_http_client_reads_a_status_the_same_way(status: int | None, error_type: str) -> None:
    assert error_type_for_status(status) == error_type
