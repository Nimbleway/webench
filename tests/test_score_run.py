"""Scoring a run: plan, evidence reuse, stop, timeouts, one writer."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import SCORER, agent_config, agent_response, prompt, response, web_call
from tests.judge_fakes import FakeEvidence, FakeJudge, FakeJudgeNotConfigured, dims, scorer, vendor_of, write_run
from webench.errors import ScoringStopped
from webench.models import Response, ResponseStatus, Verdict
from webench.scoring.judge_shapes import JudgeInput, Usage
from webench.scoring.protocol import EvidenceRecord
from webench.scoring.run import score_run
from webench.scoring.store import evidence_path, first_pass, read_evidence, write_evidence
from webench.scoring.used import vendors_used
from webench.scoring.web_evals import WebEvalsScorer
from webench.store import RunFolder, read_jsonl

KEY_ONE = "00000001" + "a" * 24


def answered(pid: str, text: str, cfg: str = "nimble.research@high", status: ResponseStatus = "ok") -> Response:
    """A response for ``pid`` with its own text (the fake judge is scripted per text)."""
    r = response(pid, cfg, status=status, response_id=f"r-{pid}-{cfg.split('.')[0]}")
    return r.model_copy(update={"text": text}) if r.status == "ok" else r


def run_with(tmp_path: Path, responses: list[Response]) -> RunFolder:
    pids = sorted({r.prompt_id for r in responses})
    return write_run(tmp_path, [prompt(p) for p in pids], responses)


def verdicts(folder: RunFolder, version: str = SCORER) -> list[Verdict]:
    return read_jsonl(folder.verdicts(version), Verdict)


def test_evidence_reused_on_rescore(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered("p1", "one"), answered("p2", "two")])
    judge = FakeJudge()
    first = score_run(folder, scorer(judge), vendor_of=vendor_of)
    assert (len(judge.gathered), first.reused_evidence, first.scored) == (2, 0, 2)
    folder.verdicts(SCORER).unlink()  # re-score the same responses with the same scorer version
    second = score_run(folder, scorer(judge), vendor_of=vendor_of)
    assert (len(judge.gathered), second.reused_evidence, second.scored) == (2, 2, 2)


def test_failed_evidence_is_retried(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered("p1", "one", "exa.research@high")])
    judge = FakeJudge()
    judge.keys["one"] = KEY_ONE
    judge.question_keys["prompt p1"] = KEY_ONE  # the question's pick is exa; exa answered → parallel
    write_evidence(
        first_pass(folder, SCORER),
        EvidenceRecord(
            scorer_version=SCORER,
            evidence_key=KEY_ONE,
            evidence_vendor="parallel",
            web_evals={"key": KEY_ONE, "report": None, "error": "search failed"},
            ok=False,
            error="search failed",
            gathered_at=datetime(2026, 11, 24, tzinfo=UTC),
        ),
    )
    score_run(folder, scorer(judge), vendor_of=vendor_of)
    assert judge.gathered == [("one", "parallel")]
    stored = read_evidence(first_pass(folder, SCORER), KEY_ONE, "parallel")
    assert stored is not None and stored.ok


def test_only_final_ok_answers_scored(tmp_path: Path) -> None:
    folder = run_with(
        tmp_path,
        [
            answered("p1", "ok answer"),
            answered("p2", "", status="vendor_error"),
            answered("p3", "", status="our_error"),
            answered("p4", "", status="pending"),
            answered("p5", "old answer").model_copy(update={"response_id": "r-p5-old"}),
            answered("p5", "new answer").model_copy(update={"response_id": "r-p5-new"}),
        ],
    )
    judge = FakeJudge()
    summary = score_run(folder, scorer(judge), vendor_of=vendor_of)
    assert sorted(judge.scored) == ["new answer", "ok answer"]
    assert sorted(v.response_id for v in verdicts(folder)) == ["r-p1-nimble", "r-p5-new"]
    assert summary.scored == 2


def test_counted_verdict_skips(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered("p1", "good"), answered("p2", "flaky")])
    judge = FakeJudge()
    judge.judgements["flaky"] = dims(errors=2)  # 0 scored: an error verdict, not counted
    first = score_run(folder, scorer(judge), vendor_of=vendor_of)
    assert (first.scored, first.errors) == (1, 1)
    del judge.judgements["flaky"]
    judge.scored.clear()
    second = score_run(folder, scorer(judge), vendor_of=vendor_of)
    assert judge.scored == ["flaky"]
    assert (second.scored, second.errors) == (1, 0)
    assert sorted((v.response_id, v.status) for v in verdicts(folder)) == [
        ("r-p1-nimble", "ok"),
        ("r-p2-nimble", "error"),
        ("r-p2-nimble", "ok"),
    ]


def test_new_scorer_version_new_files(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered("p1", "one", "exa.research@high")])
    judge = FakeJudge()
    judge.keys["one"] = KEY_ONE
    judge.question_keys["prompt p1"] = KEY_ONE  # exa answered → parallel
    score_run(folder, scorer(judge), vendor_of=vendor_of)
    newer = FakeJudge("web-evals-v1.1")
    newer.keys["one"] = KEY_ONE
    newer.question_keys["prompt p1"] = KEY_ONE
    s = scorer(newer)
    assert s.scorer_version == "web-evals-v1.1@1.0.0"
    summary = score_run(folder, s, vendor_of=vendor_of)
    assert summary.scored == 1 and len(newer.gathered) == 1  # nothing reused across versions
    old_file, new_file = folder.verdicts(SCORER), folder.verdicts("web-evals-v1.1@1.0.0")
    assert old_file != new_file and old_file.exists() and new_file.exists()
    old_ev = evidence_path(first_pass(folder, SCORER), KEY_ONE, "parallel")
    new_ev = evidence_path(first_pass(folder, "web-evals-v1.1@1.0.0"), KEY_ONE, "parallel")
    assert old_ev.parent != new_ev.parent and old_ev.exists() and new_ev.exists()


def test_billing_error_stops_run(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered(f"p{i}", f"answer {i}") for i in range(1, 5)])
    judge = FakeJudge()
    judge.raises["answer 2"] = "exa search failed: HTTP 402 Payment Required"
    with pytest.raises(ScoringStopped) as stopped:
        score_run(folder, scorer(judge), vendor_of=vendor_of, workers=1)
    assert stopped.value.summary.stopped is not None and "402" in stopped.value.summary.stopped
    written = verdicts(folder)
    assert len(written) <= 1
    assert "r-p2-nimble" not in {v.response_id for v in written}


class OutOfCreditEvidence(FakeJudge):
    """A judge whose evidence vendor is out of credit: every gather comes back with that error and no report."""

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> FakeEvidence:
        self.gathered.append((item.answer, str(tools)))
        return FakeEvidence(key=self.evidence_key(item), report=None, error="Exa HTTP 402: out of credits")


def test_out_of_credit_evidence_stops_before_another_gather_or_the_judge(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered("p1", "answer 1")])
    judge = OutOfCreditEvidence()
    with pytest.raises(ScoringStopped, match="402"):
        score_run(folder, scorer(judge), vendor_of=vendor_of, workers=1)
    assert (len(judge.gathered), judge.scored) == (1, [])  # no second gather, and no billed judge call
    assert verdicts(folder) == []


PROMPT_TOO_LONG = (
    'valar:judge converse failed (fatal): Valar HTTP 400: {"type":"error","error":{"type":'
    '"invalid_request_error","message":"prompt is too long: 6191596 tokens > 200000 maximum"}}'
)


def test_one_responses_fatal_error_is_its_verdict(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered(f"p{i}", f"answer {i}") for i in range(1, 5)])
    judge = FakeJudge()
    judge.fatal["answer 2"] = PROMPT_TOO_LONG
    summary = score_run(folder, scorer(judge), vendor_of=vendor_of, workers=1)
    assert (summary.stopped, summary.scored, summary.errors) == (None, 3, 1)
    by_id = {v.response_id: v for v in verdicts(folder)}
    assert by_id["r-p2-nimble"].status == "error"
    assert "prompt is too long" in (by_id["r-p2-nimble"].error or "")


@pytest.mark.parametrize(
    "reason",
    [
        "Valar HTTP 400: invalid_request_error: Your credit balance is too low",
        "Valar HTTP 401: authentication_error: invalid x-api-key",
        "A valar: model needs VALAR_API_KEY",
        'Valar HTTP 400: {"type":"invalid_request_error","message":"this model requires a ValarCode coding key"}',
        'Valar HTTP 400: {"type":"invalid_request_error","message":"max_tokens must be less than 8192"}',
    ],
)
def test_account_wide_fatal_error_stops_run(tmp_path: Path, reason: str) -> None:
    folder = run_with(tmp_path, [answered(f"p{i}", f"answer {i}") for i in range(1, 5)])
    judge = FakeJudge()
    judge.fatal["answer 2"] = reason
    with pytest.raises(ScoringStopped) as stopped:
        score_run(folder, scorer(judge), vendor_of=vendor_of, workers=1)
    assert stopped.value.summary.stopped == reason
    assert "r-p2-nimble" not in {v.response_id for v in verdicts(folder)}


def test_same_error_on_responses_in_a_row_stops_run(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered(f"p{i}", f"answer {i}") for i in range(1, 7)])
    judge = FakeJudge()
    for i in (1, 2, 3):
        judge.raises[f"answer {i}"] = "judge refused: something new"
    with pytest.raises(ScoringStopped) as stopped:
        score_run(folder, scorer(judge), vendor_of=vendor_of, workers=1)
    assert (
        stopped.value.summary.stopped == "3 responses in a row failed with: RuntimeError: judge refused: something new"
    )
    assert (stopped.value.summary.errors, stopped.value.summary.scored) == (3, 0)


def test_different_errors_in_a_row_dont_stop_run(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered(f"p{i}", f"answer {i}") for i in range(1, 6)])
    judge = FakeJudge()
    for i in (1, 2, 4, 5):
        judge.raises[f"answer {i}"] = f"judge refused answer {i}" if i != 4 else "judge refused answer 1"
    summary = score_run(folder, scorer(judge), vendor_of=vendor_of, workers=1)
    assert (summary.stopped, summary.errors, summary.scored) == (None, 4, 1)


def test_not_configured_stops_before_spend(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered("p1", "one")])
    judge = FakeJudge()
    judge.not_configured = "VALAR_API_KEY is not set"
    summary = score_run(folder, scorer(judge), vendor_of=vendor_of)
    assert summary.stopped is not None and "VALAR_API_KEY" in summary.stopped
    assert (judge.gathered, judge.scored, summary.scored) == ([], [], 0)
    assert not folder.verdicts(SCORER).exists()


def test_evidence_tools_refused_stops_once_without_error_verdicts(tmp_path: Path) -> None:
    """An evidence key missing (web-evals' EvidenceAuthError, raised building the tools) is one not-configured stop."""

    class FakeEvidenceAuthError(Exception):
        """Stands in for web_evals.EvidenceAuthError."""

    def no_tools(vendor: str) -> Any:
        raise FakeEvidenceAuthError(f"{vendor.upper()}_API_KEY is not set")

    folder = run_with(tmp_path, [answered(f"p{i}", f"answer {i}") for i in range(1, 4)])
    judge = FakeJudge()
    refused = WebEvalsScorer(
        judge,
        release="1.0.0",
        tools_for=no_tools,
        load_evidence=FakeEvidence.model_validate,
        not_configured=(FakeJudgeNotConfigured, FakeEvidenceAuthError),
        price=lambda model, *tokens: None,
        web_price=lambda calls, vendor: None,
    )
    with pytest.raises(ScoringStopped) as stopped:
        score_run(folder, refused, vendor_of=vendor_of, workers=1)
    assert str(stopped.value.summary.stopped).endswith("_API_KEY is not set")
    assert (stopped.value.summary.errors, stopped.value.summary.scored, judge.scored) == (0, 0, [])
    assert not folder.verdicts(SCORER).exists() or verdicts(folder) == []


def test_timeout_records_error_verdict(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered("p1", "slow")])
    judge = FakeJudge()
    judge.sleeps["slow"] = 1.0
    first = score_run(folder, scorer(judge), vendor_of=vendor_of, item_timeout_s=0.1)
    assert first.timeouts == 1
    assert [(v.status, v.error) for v in verdicts(folder)] == [("error", "timeout")]
    del judge.sleeps["slow"]
    second = score_run(folder, scorer(judge), vendor_of=vendor_of, item_timeout_s=0.1)
    assert (second.scored, second.timeouts) == (1, 0)
    assert [v.status for v in verdicts(folder)][-1] == "ok"


def test_verdict_lines_never_interleave(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered(f"p{i:02d}", f"answer {i}") for i in range(50)])
    summary = score_run(folder, scorer(FakeJudge()), vendor_of=vendor_of, workers=8)
    lines = folder.verdicts(SCORER).read_text().splitlines()
    assert summary.scored == 50 and len(lines) == 50
    assert len({Verdict.model_validate_json(line).response_id for line in lines}) == 50


def test_evidence_file_name_has_vendor(tmp_path: Path) -> None:
    folder = run_with(
        tmp_path,
        [answered("p1", "same text", "nimble.research@high"), answered("p1", "same text", "exa.research@high")],
    )
    judge = FakeJudge()
    judge.keys["same text"] = KEY_ONE
    judge.question_keys["prompt p1"] = KEY_ONE  # the question's pick is exa: nimble answered → exa; exa → parallel
    score_run(folder, scorer(judge), vendor_of=vendor_of)
    names = sorted(p.name for p in evidence_path(first_pass(folder, SCORER), KEY_ONE, "exa").parent.iterdir())
    assert names == [f"{KEY_ONE}-exa.json", f"{KEY_ONE}-parallel.json"]
    assert sorted(judge.gathered) == [("same text", "exa"), ("same text", "parallel")]


def agents_run(tmp_path: Path, *served_by: str) -> tuple[RunFolder, FakeJudge]:
    """A folder with one agent's answer to p1 (the question's pick is exa), written from ``served_by``."""
    answer = agent_response("p1", agent_config(), steps=[web_call(served_by=served) for served in served_by])
    judge = FakeJudge()
    judge.question_keys["prompt p1"] = KEY_ONE
    return write_run(tmp_path, [prompt("p1")], [answer]), judge


def test_an_agents_answer_is_checked_by_a_vendor_it_didnt_use(tmp_path: Path) -> None:
    folder, judge = agents_run(tmp_path, "search:exa", "extract:nimble")
    summary = score_run(folder, scorer(judge), vendor_of=lambda _: "", also_used_of=vendors_used)
    assert summary.scored == 1 and judge.gathered == [("An answer.", "parallel")]
    assert verdicts(folder)[0].evidence_vendor == "parallel"


def test_an_agents_answer_that_used_every_evidence_vendor_isnt_scored(tmp_path: Path) -> None:
    folder, judge = agents_run(tmp_path, "search:exa", "extract:nimble", "research:parallel")
    summary = score_run(folder, scorer(judge), vendor_of=lambda _: "", also_used_of=vendors_used)
    assert (summary.scored, summary.skipped) == (0, 1) and judge.gathered == []


def test_without_also_used_of_only_the_answering_vendor_is_kept_out(tmp_path: Path) -> None:
    folder, judge = agents_run(tmp_path, "search:exa")
    score_run(folder, scorer(judge), vendor_of=lambda _: "")
    assert judge.gathered == [("An answer.", "exa")]


@pytest.mark.parametrize("times_out", [False, True], ids=["unknown-judge-price", "scoring-timeout"])
def test_known_gather_cost_stops_the_next_answer(tmp_path: Path, times_out: bool) -> None:
    folder = run_with(tmp_path, [answered(f"p{i}", f"answer {i}") for i in range(4)])
    judge = FakeJudge()
    judge.verifier_usage.insert(0, Usage(role="verifier", model="unknown", calls=1, input_tokens=2, output_tokens=1))
    if times_out:
        judge.sleeps = {f"answer {i}": 1.0 for i in range(4)}
    priced = scorer(judge, price=lambda model, *tokens: 0.25 if model == "valar:verifier" else None)
    with pytest.raises(ScoringStopped, match=r"spent \$0\.25") as stopped:
        score_run(folder, priced, vendor_of=vendor_of, workers=1, item_timeout_s=0.2, max_usd=0.25)
    assert len(judge.gathered) == len(verdicts(folder)) == 1
    assert stopped.value.summary.timeouts == int(times_out)
    assert stopped.value.summary.known_usd == 0.25


def test_gather_retry_verdict_and_reuse_each_count_only_new_spend(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered("p1", "retry"), answered("p2", "reuse")])
    judge = FakeJudge()
    judge.gather_fails.add("retry")
    priced = scorer(judge, price=lambda model, *tokens: 0.25 if model == "valar:verifier" else 0.50)
    first = score_run(folder, priced, vendor_of=vendor_of, workers=1)
    assert (len(judge.gathered), first.known_usd) == (3, 1.75)
    assert [v.cost_usd for v in verdicts(folder)] == [1.00, 0.75]
    folder.verdicts(SCORER).unlink()
    second = score_run(folder, priced, vendor_of=vendor_of, workers=1)
    assert (len(judge.gathered), second.reused_evidence, second.known_usd) == (5, 1, 1.50)
    assert [v.cost_usd for v in verdicts(folder)] == [1.00, 0.50]
