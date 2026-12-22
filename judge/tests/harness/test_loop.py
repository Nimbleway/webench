"""A scoring run: run directories and resume, the cost cap and dry runs through the CLI, and the scoring loop."""

import io
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from fakes import (
    JUDGE_MODEL,
    MODEL_ARGS,
    JudgeFakes,
    answers_file,
    prices_file,
    question_of,
    read_rows,
    saved_evidence,
    score_record,
)
from web_evals import JUDGE_VERSION, Judge, JudgeNotConfigured, cli
from web_evals.clients.models.base import ProviderCallError
from web_evals.harness import costs, loop
from web_evals.harness.records import AnswerRecord, Cost, Item, Manifest, ScoreRecord, read_answers
from web_evals.types import Usage

MODEL = "valar:zai-org/GLM-5.3"


@pytest.fixture
def priced_judge(fake_judge: JudgeFakes) -> JudgeFakes:
    """The faked judge, each call spending 100 input and 10 output tokens: an answer's five verifier calls and five
    scored dimensions spend 1,000 and 100, and its evidence 2 web calls. A question starting ``fail-once`` fails its
    first fact-check."""
    fake_judge.model.usage = {"inputTokens": 100, "outputTokens": 10}
    failed: set[str] = set()

    def requirements(request: dict[str, Any]) -> Any:
        question = question_of(request)
        if question.startswith("fail-once") and question not in failed:
            failed.add(question)
            return ProviderCallError("blip", error_type="provider_rejected")
        return None

    fake_judge.model.replies["requirements"] = requirements
    fake_judge.model.replies["grade"] = {"score": 7, "text": "<b>ok</b>"}
    return fake_judge


PRICES = {
    "models": {MODEL: {"input_per_mtok": 1.0, "output_per_mtok": 10.0}},
    "web_calls": {"exa": 0.01, "nimble": 0.01, "parallel": 0.01},
}


def _write(tmp_path: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    return answers_file(tmp_path, *rows, name=name)


def _answers(tmp_path: Path, *questions: str) -> Path:
    return _write(tmp_path, "answers.jsonl", [{"id": q, "question": q, "answer": "x"} for q in questions])


def test_a_run_dir_holds_a_manifest_one_file_per_answer_and_its_reports(
    tmp_path: Path, priced_judge: JudgeFakes
) -> None:
    answers, run = _answers(tmp_path, "q1", "q2"), tmp_path / "run"
    assert (
        cli.main(
            ["score", *MODEL_ARGS, str(answers), "--run-dir", str(run), "--prices", str(prices_file(tmp_path, PRICES))]
        )
        == 0
    )
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["judge_version"] == JUDGE_VERSION
    assert manifest["version_sha256"] == Judge(model=JUDGE_MODEL, valar_api_key="x").version_sha256
    assert manifest["evidence"] == "version"
    # Every call setting but where calls go and the fallback window (``records._NOT_FINGERPRINTED``).
    assert manifest["call_settings"] == {"api_base": None, "thinking": {}, "window": "standard", "routing": {}}
    assert sorted(p.name for p in (run / "answers").iterdir()) == ["000001.json", "000002.json"]
    rows = read_rows(run / "scores.jsonl")
    assert [r["id"] for r in rows] == ["q1", "q2"]
    # 1,000 input tokens at $1/M + 100 output at $10/M, and 2 web calls at $0.01.
    assert rows[0]["cost"] == {"models_usd": 0.002, "web_calls_usd": 0.02, "total_usd": 0.022, "unpriced": []}
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["answers"] == summary["scored"] == 2
    assert summary["cost"]["total_usd"] == 0.044
    assert "<html" in (run / "report.html").read_text(encoding="utf-8")
    assert not (run / ".lock").exists()


def test_resume_skips_what_scored_and_redoes_what_failed(tmp_path: Path, priced_judge: JudgeFakes) -> None:
    answers, run = _answers(tmp_path, "q1", "fail-once"), tmp_path / "run"
    assert (
        cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(run)]) == 1
    )  # the second answer's fact-check failed
    priced_judge.model.calls.clear()
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(run), "--resume"]) == 0  # it passes this time
    assert priced_judge.model.questions() == ["fail-once"]
    assert json.loads((run / "summary.json").read_text(encoding="utf-8"))["scored"] == 2


def test_a_finished_run_dir_needs_resume_and_matching_settings(
    tmp_path: Path, priced_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers, run = _answers(tmp_path, "q1"), tmp_path / "run"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(run)]) == 0
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(run)]) == 2
    assert "--resume" in capsys.readouterr().err
    _answers(tmp_path, "q1", "q2")  # the input changed
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(run), "--resume"]) == 2
    assert "other settings (input_sha256)" in capsys.readouterr().err


def test_a_locked_run_dir_is_refused(
    tmp_path: Path, priced_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers, run = _answers(tmp_path, "q1"), tmp_path / "run"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(run)]) == 0
    (run / ".lock").write_text("pid 1 on elsewhere", encoding="utf-8")
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(run), "--resume"]) == 2
    assert "locked by another run (pid 1 on elsewhere)" in capsys.readouterr().err


@pytest.mark.usefixtures("no_list_prices")
def test_a_cost_cap_needs_every_price(
    tmp_path: Path, priced_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = _answers(tmp_path, "q1")
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--max-cost-usd", "1"]) == 2
    assert f"needs a price for {MODEL}" in capsys.readouterr().err
    assert priced_judge.model.calls == []


def test_the_cost_cap_starts_no_answer_once_reached(tmp_path: Path, priced_judge: JudgeFakes) -> None:
    answers, run = _answers(tmp_path, *(f"q{i}" for i in range(10))), tmp_path / "run"
    args = [
        "score",
        *MODEL_ARGS,
        str(answers),
        "--run-dir",
        str(run),
        "--prices",
        str(prices_file(tmp_path, PRICES)),
        "--concurrency",
        "1",
    ]
    assert cli.main([*args, "--max-cost-usd", "0.05"]) == 1  # $0.022 an answer: the third would cross it
    assert len(priced_judge.model.questions()) == 3
    priced_judge.model.calls.clear()
    assert cli.main([*args, "--resume"]) == 0
    assert len(priced_judge.model.questions()) == 7


@pytest.mark.usefixtures("no_list_prices")
def test_unknown_prices_are_unknown_never_zero(tmp_path: Path, priced_judge: JudgeFakes) -> None:
    out = tmp_path / "scores.jsonl"
    assert cli.main(["score", *MODEL_ARGS, str(_answers(tmp_path, "q1")), "-o", str(out)]) == 0
    cost = json.loads(out.read_text(encoding="utf-8"))["cost"]
    assert cost == {"models_usd": None, "web_calls_usd": None, "total_usd": None, "unpriced": [MODEL, "web_calls:exa"]}


def test_dry_run_makes_no_call_and_estimates_from_scored_answers(
    tmp_path: Path, priced_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers, run = _answers(tmp_path, "q1", "q2", "q3", "q4"), tmp_path / "run"
    prices = prices_file(tmp_path, PRICES)
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--dry-run", "--prices", str(prices)]) == 0
    assert priced_judge.model.calls == []
    assert "estimate  none yet" in capsys.readouterr().out
    base = ["score", *MODEL_ARGS, str(answers), "--run-dir", str(run), "--prices", str(prices), "--concurrency", "1"]
    assert cli.main([*base, "--max-cost-usd", "0.03"]) == 1  # two answers ran
    priced_judge.model.calls.clear()
    capsys.readouterr()
    assert cli.main([*base, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert priced_judge.model.calls == []
    assert "2 already scored, 2 to run" in out
    assert "estimate  $0.0440 for 2 answer(s)" in out


def test_dry_run_reports_invalid_lines_and_missing_keys(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    answers = _write(tmp_path, "answers.jsonl", [{"question": "q", "answer": "a"}, {"question": "q", "sources": []}])
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--dry-run"]) == 1
    out = capsys.readouterr().out
    assert "1 invalid" in out
    assert "line 2: invalid line" in out
    assert "not configured" in out


def test_run_dir_and_output_are_exclusive(tmp_path: Path, priced_judge: JudgeFakes) -> None:
    with pytest.raises(SystemExit):
        cli.main(
            ["score", *MODEL_ARGS, str(_answers(tmp_path, "q")), "-o", "x.jsonl", "--run-dir", str(tmp_path / "r")]
        )
    with pytest.raises(SystemExit):
        cli.main(["score", *MODEL_ARGS, str(_answers(tmp_path, "q")), "--resume"])


def test_a_resume_is_refused_when_a_call_setting_changed(
    tmp_path: Path, priced_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answers, run = _answers(tmp_path, "q1"), tmp_path / "run"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(run)]) == 0
    monkeypatch.setenv("VALAR_BASE_URL", "https://valar.example")  # another host for the same calls: resumable
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(run), "--resume"]) == 0
    monkeypatch.setenv("WEB_EVALS_VALAR_WINDOW", "flex")
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(run), "--resume"]) == 2
    assert "other settings (call_settings)" in capsys.readouterr().err


def test_a_failed_answer_keeps_its_evidence_cost_and_time(tmp_path: Path, priced_judge: JudgeFakes) -> None:
    priced_judge.model.replies["grade"] = {"output": {}}  # a reply scoring can't read: a bug, not a blip
    out = tmp_path / "scores.jsonl"
    assert (
        cli.main(
            [
                "score",
                *MODEL_ARGS,
                str(_answers(tmp_path, "q1")),
                "-o",
                str(out),
                "--prices",
                str(prices_file(tmp_path, PRICES)),
            ]
        )
        == 1
    )
    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["error"].startswith("failed: ValidationError") and row["failure"] == "failed"
    assert row["evidence"]["web_calls"] == 2
    # The evidence's five calls (500 input and 50 output tokens) and its 2 web calls.
    assert row["cost"]["total_usd"] == 0.021
    assert row["seconds"] is not None


# --------------------------------------------------------------------------- the scoring loop, called directly

RUN_PRICES = costs.Prices(
    models={MODEL: costs.TokenPrice(input=1e-6, output=1e-5, cache_read=1e-6, cache_write=1e-6)},
    web_calls=PRICES["web_calls"],
)


def _record(total: float | None) -> ScoreRecord:
    cost = Cost(models_usd=total, web_calls_usd=0.0, total_usd=total, unpriced=[] if total is not None else ["m"])
    return ScoreRecord(id="a", line=1, judge_version=JUDGE_VERSION, cost=cost, seconds=1.0)


def test_spend_without_a_cap_allows_everything() -> None:
    spend = loop.Spend(None)
    spend.add(_record(100.0))
    assert spend.allows(1_000)


def test_spend_counts_only_priced_answers_and_expects_running_ones_to_cost_the_mean() -> None:
    spend = loop.Spend(0.1)
    spend.add(_record(0.02))
    spend.add(_record(None))
    spend.add(_record(0.04))
    assert (spend.spent, spend.finished) == (pytest.approx(0.06), 2)
    assert spend.allows(1)  # 0.06 spent and one running at 0.03: 0.09
    assert not spend.allows(2)  # 0.12 would cross it


def test_answers_are_read_lazily_with_their_line_numbers_and_invalid_lines_say_why() -> None:
    lines = io.StringIO('{"question": "q", "answer": "a"}\n\n{"question": "q"}\n')
    items = list(read_answers(lines))
    assert [number for number, _ in items] == [1, 3]
    assert isinstance(items[0][1], AnswerRecord)
    assert isinstance(items[1][1], str) and items[1][1].startswith("invalid line")


def test_an_invalid_line_is_its_records_error_with_no_call(priced_judge: JudgeFakes) -> None:
    record = loop.score_one(Judge(model=JUDGE_MODEL), (4, "invalid line: no answer"), loop.Run())
    assert (record.line, record.id, record.error) == (4, None, "invalid line: no answer")
    assert record.failure == "invalid_line"
    assert priced_judge.model.calls == []


def _items(*questions: str) -> list[Item]:
    return [(i, AnswerRecord(id=q, question=q, answer="x")) for i, q in enumerate(questions, start=1)]


def test_the_loop_yields_records_in_input_order_priced(priced_judge: JudgeFakes) -> None:
    run, spend = loop.Run(concurrency=4, prices=RUN_PRICES), loop.Spend(None)
    records = list(loop.score_answers(Judge(model=JUDGE_MODEL), _items(*(f"q{i}" for i in range(6))), run, spend))
    assert [r.id for r in records] == [f"q{i}" for i in range(6)]
    assert all(r.cost is not None and r.cost.total_usd == 0.022 for r in records)
    assert (spend.finished, spend.stopped) == (6, 0)


def test_the_loop_reads_two_answers_ahead_per_worker(priced_judge: JudgeFakes) -> None:
    read: list[int] = []

    def counted() -> Iterator[Item]:
        for item in _items(*(f"q{i}" for i in range(20))):
            read.append(item[0])
            yield item

    records = loop.score_answers(Judge(model=JUDGE_MODEL), counted(), loop.Run(concurrency=4), loop.Spend(None))
    next(records)
    assert len(read) == 8
    records.close()


def test_the_loop_starts_no_answer_once_the_cap_is_reached(priced_judge: JudgeFakes) -> None:
    run = loop.Run(concurrency=1, prices=RUN_PRICES, max_cost_usd=0.05)
    spend = loop.Spend(run.max_cost_usd)
    records = list(loop.score_answers(Judge(model=JUDGE_MODEL), _items(*(f"q{i}" for i in range(10))), run, spend))
    assert len(records) == 3  # $0.022 an answer: the third would cross it
    assert spend.stopped == 7


def test_the_loop_stops_at_a_setup_every_answer_would_fail_on(priced_judge: JudgeFakes) -> None:
    priced_judge.model.replies["requirements"] = ProviderCallError("key refused", error_type="provider_fatal")
    with pytest.raises(JudgeNotConfigured):
        list(
            loop.score_answers(
                Judge(model=JUDGE_MODEL), _items("q1", "q2", "q3"), loop.Run(concurrency=1), loop.Spend(None)
            )
        )
    assert priced_judge.model.questions() == ["q1"]


def test_answers_that_finished_are_kept_when_the_run_stops(priced_judge: JudgeFakes) -> None:
    started = threading.Barrier(4, timeout=10)  # all four answers are running before the first one fails

    def requirements(request: dict[str, Any]) -> Any:
        started.wait()
        if question_of(request) == "q1":
            return ProviderCallError("key refused", error_type="provider_fatal")
        return None

    priced_judge.model.replies["requirements"] = requirements
    out = io.StringIO()
    with pytest.raises(JudgeNotConfigured):
        loop.score(
            Judge(model=JUDGE_MODEL), _items("q1", "q2", "q3", "q4"), loop.Run(concurrency=4), loop.StreamSink(out)
        )
    assert [json.loads(line)["id"] for line in out.getvalue().splitlines()] == ["q2", "q3", "q4"]


def test_a_run_saves_each_record_to_its_sink_and_sums_them_up(priced_judge: JudgeFakes) -> None:
    out = io.StringIO()
    result = loop.score(Judge(model=JUDGE_MODEL), _items("q1", "q2"), loop.Run(prices=RUN_PRICES), loop.StreamSink(out))
    assert [json.loads(line)["id"] for line in out.getvalue().splitlines()] == ["q1", "q2"]
    assert [r.id for r in result.records] == ["q1", "q2"] and result.skipped == 0
    assert (result.summary.answers, result.summary.cost.total_usd) == (2, 0.044)


# --------------------------------------------------------------------------- --reuse-evidence

# One answer's scoring alone: five judge calls of 100 input and 10 output tokens, no verifier call and no web call.
SCORING_ONLY = {"models_usd": 0.001, "web_calls_usd": 0.0, "total_usd": 0.001, "unpriced": []}


def _run(tmp_path: Path, answers: Path, run: Path, *more: str) -> int:
    return cli.main(
        [
            "score",
            *MODEL_ARGS,
            str(answers),
            "--run-dir",
            str(run),
            "--prices",
            str(prices_file(tmp_path, PRICES)),
            *more,
        ]
    )


def test_reused_evidence_scores_again_with_no_fact_check_and_costs_only_the_scoring(
    tmp_path: Path, priced_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers, first, again = _answers(tmp_path, "q1", "q2"), tmp_path / "first", tmp_path / "again"
    assert _run(tmp_path, answers, first) == 0
    priced_judge.model.calls.clear()
    priced_judge.web_calls.clear()
    capsys.readouterr()
    assert _run(tmp_path, answers, again, "--reuse-evidence", str(first)) == 0
    assert priced_judge.model.questions() == [] and priced_judge.web_calls == []  # no verifier call, no web call
    assert len(priced_judge.model.graded()) > 0  # the dimensions were scored again
    rows, earlier = read_rows(again / "scores.jsonl"), read_rows(first / "scores.jsonl")
    assert [r["evidence"] for r in rows] == [r["evidence"] for r in earlier]
    assert [r["judgement"]["overall"] for r in rows] == [r["judgement"]["overall"] for r in earlier]
    assert all(r["evidence_reused_from"] == str(first) for r in rows)
    assert all(r["evidence_reused_from"] is None for r in earlier)
    assert [r["cost"] for r in rows] == [SCORING_ONLY, SCORING_ONLY]
    summary = json.loads((again / "summary.json").read_text(encoding="utf-8"))
    assert summary["cost"]["total_usd"] == 0.002  # not 0.044 again
    assert summary["web_calls"] == 0  # the first run's 4 are not counted again
    manifest = json.loads((again / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["reuse_evidence"] == str(first)
    fingerprints = [
        Manifest.model_validate_json((r / "manifest.json").read_text(encoding="utf-8")).fingerprint()
        for r in (first, again)
    ]
    assert fingerprints[0] == fingerprints[1]  # not fingerprinted: a run that reuses evidence is asked the same
    err = capsys.readouterr().err
    assert f"--reuse-evidence {first}: 2 saved fact-check(s)" in err
    assert "--reuse-evidence: 2 answer(s) scored with saved evidence" in err


def test_an_empty_answer_is_scored_without_a_fact_check_and_its_evidence_reused(
    tmp_path: Path, priced_judge: JudgeFakes
) -> None:
    rows = [
        {"id": "blank", "question": "q1", "answer": "   "},
        {"id": "nulls", "question": "q2", "answer": '{"a": null}'},
    ]
    answers, first, again = _write(tmp_path, "answers.jsonl", rows), tmp_path / "first", tmp_path / "again"
    assert _run(tmp_path, answers, first) == 0
    assert priced_judge.model.questions() == [] and priced_judge.web_calls == []  # no verifier call, no web call
    scored = read_rows(first / "scores.jsonl")
    for row in scored:
        assert row["error"] is None and row["evidence"]["error"] is None
        assert row["evidence"]["report"]["skipped"] == "empty answer" and row["evidence"]["web_calls"] == 0
        assert row["judgement"]["overall"] == 7.0 and row["cost"] == SCORING_ONLY
    priced_judge.model.calls.clear()
    assert _run(tmp_path, answers, again, "--reuse-evidence", str(first)) == 0
    reused = read_rows(again / "scores.jsonl")
    assert all(r["evidence_reused_from"] == str(first) for r in reused)
    assert [r["evidence"] for r in reused] == [r["evidence"] for r in scored]
    assert [r["judgement"]["overall"] for r in reused] == [7.0, 7.0]


@pytest.mark.usefixtures("no_list_prices")
def test_an_answer_with_no_saved_evidence_or_a_failed_one_is_checked_fresh(
    tmp_path: Path, priced_judge: JudgeFakes
) -> None:
    first = tmp_path / "first"
    assert _run(tmp_path, _answers(tmp_path, "q1", "fail-once"), first) == 1  # fail-once's fact-check failed
    priced_judge.model.calls.clear()
    out = tmp_path / "again.jsonl"
    answers = _write(
        tmp_path,
        "more.jsonl",
        [{"id": q, "question": q, "answer": "x"} for q in ("q1", "fail-once", "q3")]
        + [{"id": "q1-other", "question": "q1", "answer": "another answer"}],  # another answer: another key
    )
    assert (
        cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(out), "--reuse-evidence", str(first / "scores.jsonl")])
        == 0
    )
    assert sorted(priced_judge.model.questions()) == ["fail-once", "q1", "q3"]  # q1's other answer, not q1's own
    rows = read_rows(out)
    assert [r["evidence_reused_from"] for r in rows] == [str(first / "scores.jsonl"), None, None, None]
    assert rows[0]["cost"]["total_usd"] is None  # unpriced, but no web call was made
    assert rows[0]["cost"]["web_calls_usd"] == 0.0 and rows[1]["evidence"]["web_calls"] == 2


def test_reuse_finishes_a_capped_run_on_resume_and_dry_run_estimates_only_the_scoring(
    tmp_path: Path, priced_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers, first, again = _answers(tmp_path, "q1", "q2", "q3"), tmp_path / "first", tmp_path / "again"
    assert _run(tmp_path, answers, first) == 0
    reuse = ["--reuse-evidence", str(first), "--concurrency", "1"]
    # $0.001 an answer with saved evidence: the third would cross $0.0015.
    assert _run(tmp_path, answers, again, *reuse, "--max-cost-usd", "0.0015") == 1
    assert len(read_rows(again / "scores.jsonl")) == 2
    priced_judge.model.calls.clear()
    capsys.readouterr()
    assert _run(tmp_path, answers, again, *reuse, "--resume", "--dry-run") == 0
    out = capsys.readouterr().out
    assert f"reuse     1 of 1 answer(s) scored with the evidence saved in {first}; 0 checked fresh" in out
    assert "estimate  $0.0010 for 1 answer(s)" in out and "1 with saved evidence at $0.0010 each" in out
    assert _run(tmp_path, answers, again, *reuse, "--resume") == 0
    assert priced_judge.model.questions() == [] and len(read_rows(again / "scores.jsonl")) == 3
    assert json.loads((again / "summary.json").read_text(encoding="utf-8"))["cost"]["total_usd"] == 0.003


def test_a_resume_reuses_its_own_evidence_for_an_answer_whose_scoring_failed(
    tmp_path: Path, priced_judge: JudgeFakes
) -> None:
    answers, run = _answers(tmp_path, "q1"), tmp_path / "run"
    priced_judge.model.replies["grade"] = ProviderCallError("refused", error_type="provider_rejected")
    assert _run(tmp_path, answers, run) == 1  # every dimension failed; the fact-check didn't
    priced_judge.model.replies["grade"] = None
    priced_judge.model.calls.clear()
    assert _run(tmp_path, answers, run, "--resume", "--reuse-evidence", str(run)) == 0
    assert priced_judge.model.questions() == []  # its fact-check was not run again
    [row] = read_rows(run / "scores.jsonl")
    assert row["evidence_reused_from"] == str(run) and row["judgement"]["overall"] == 7.0


def test_like_and_reuse_evidence_repeat_a_runs_scores(tmp_path: Path, priced_judge: JudgeFakes) -> None:
    answers, first, again = _answers(tmp_path, "q1", "q2"), tmp_path / "first", tmp_path / "again"
    assert _run(tmp_path, answers, first, "--evidence", "nimble") == 0
    priced_judge.model.calls.clear()
    assert _run(tmp_path, answers, again, "--like", str(first), "--reuse-evidence", str(first)) == 0
    assert priced_judge.model.questions() == []
    scores = [{k: r["judgement"][k] for k in ("overall", "dimensions")} for r in read_rows(again / "scores.jsonl")]
    assert scores == [
        {k: r["judgement"][k] for k in ("overall", "dimensions")} for r in read_rows(first / "scores.jsonl")
    ]


@pytest.mark.usefixtures("no_list_prices")
def test_an_estimate_counts_reused_answers_at_their_scoring_alone() -> None:
    usage = [
        Usage(role="verifier", model=MODEL, calls=5, input_tokens=500, output_tokens=50),
        Usage(role="judge", model=MODEL, calls=5, input_tokens=500, output_tokens=50),
    ]
    record = score_record(cost=Cost(models_usd=0.002, web_calls_usd=0.02, total_usd=0.022))
    assert record.judgement is not None
    record = record.model_copy(update={"judgement": record.judgement.model_copy(update={"usage": usage})})
    guess = costs.estimate([record], 3, reused=2, prices=RUN_PRICES)
    assert guess is not None
    assert (guess.per_answer_usd, guess.per_rescore_usd) == (0.022, pytest.approx(0.001))
    assert guess.total_usd == pytest.approx(0.022 + 2 * 0.001)
    assert costs.estimate([record], 2, reused=2, prices=costs.Prices()) is None  # the scoring isn't priced
    # --repeats 3 pays the scoring three times.
    thrice = costs.estimate([record], 3, reused=2, prices=RUN_PRICES, repeats=3)
    assert thrice is not None and thrice.per_rescore_usd == pytest.approx(0.003)


EVIDENCE_KEYS = ("NIMBLE_API_KEY", "EXA_API_KEY", "PARALLEL_API_KEY")


def test_a_run_that_reuses_evidence_for_every_answer_needs_no_evidence_key(
    tmp_path: Path, priced_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answers, first, again = _answers(tmp_path, "q1", "q2"), tmp_path / "first", tmp_path / "again"
    assert _run(tmp_path, answers, first) == 0
    for key in EVIDENCE_KEYS:
        monkeypatch.delenv(key, raising=False)
    capsys.readouterr()
    assert _run(tmp_path, answers, again, "--reuse-evidence", str(first), "--dry-run") == 0
    assert "evidence" not in capsys.readouterr().out.split("prices")[0]  # no evidence key listed, none missing
    priced_judge.web_calls.clear()
    assert _run(tmp_path, answers, again, "--resume", "--reuse-evidence", str(first)) == 0
    rows = read_rows(again / "scores.jsonl")
    assert len(rows) == 2 and all(r["evidence_reused_from"] == str(first) for r in rows)
    assert priced_judge.web_calls == []


def test_a_run_with_one_answer_to_fact_check_still_needs_its_evidence_key(
    tmp_path: Path, priced_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    first = tmp_path / "first"
    assert _run(tmp_path, _answers(tmp_path, "q1"), first) == 0
    for key in EVIDENCE_KEYS:
        monkeypatch.delenv(key, raising=False)
    priced_judge.model.calls.clear()
    capsys.readouterr()
    answers = _write(tmp_path, "more.jsonl", [{"id": q, "question": q, "answer": "x"} for q in ("q1", "q3")])
    assert _run(tmp_path, answers, tmp_path / "again", "--reuse-evidence", str(first)) != 0
    assert "_API_KEY" in capsys.readouterr().err  # q3 has no saved evidence: the key is asked for before any call
    assert priced_judge.model.calls == []


def test_a_fact_check_that_failed_after_its_web_calls_still_costs_them() -> None:
    judge = Judge(model=MODEL)
    record = AnswerRecord(id="a", question="q", answer="x")
    calls = ['web_search:{"query": "a"}', 'fetch_page:{"url": "https://a.example"}']
    evidence = saved_evidence(judge, record, None, evidence_provider="exa", unreported_tool_calls=calls)
    assert evidence.web_calls == 2
    cost = loop._cost(evidence, evidence, RUN_PRICES, reused=False)
    assert cost.web_calls_usd == 0.02 and cost.total_usd == 0.02
