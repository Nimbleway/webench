"""What a run lets you see while and after it runs: the progress line, ``events.jsonl``, ``--trace`` and
``--repeats``."""

import json
from pathlib import Path
from typing import Any

import pytest

from fakes import MODEL_ARGS, JudgeFakes, answers_file, prices_file, read_rows
from web_evals import cli
from web_evals.clients.models.base import ProviderCallError
from web_evals.observe import emit, events_to, step, traced, tracing

MODEL = MODEL_ARGS[-1]


def _answers(tmp_path: Path, *questions: str) -> Path:
    return answers_file(tmp_path, *({"id": q, "question": q, "answer": "x"} for q in questions))


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.usefixtures("no_list_prices")
def test_a_progress_line_follows_each_answer(
    tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_judge.model.replies["grade"] = {"score": 7, "text": "ok"}
    assert cli.main(["score", *MODEL_ARGS, str(_answers(tmp_path, "q1", "q2")), "-o", str(tmp_path / "s.jsonl")]) == 0
    lines = [line for line in capsys.readouterr().err.splitlines() if "] line " in line]
    assert [line.split(" line ")[0] for line in lines] == ["web-evals: [1/2]", "web-evals: [2/2]"]
    assert "overall 7.0" in lines[0] and "mean 7.00" in lines[1]
    assert all(line.endswith("cost unknown") for line in lines)  # no prices given: unknown, never $0


def test_quiet_drops_the_progress_line(
    tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    out = str(tmp_path / "s.jsonl")
    assert cli.main(["score", *MODEL_ARGS, str(_answers(tmp_path, "q1")), "-o", out, "--quiet"]) == 0
    assert "] line " not in capsys.readouterr().err


def test_the_event_log_says_what_happened_retries_included(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    blips: list[str] = []

    def once(request: dict[str, Any]) -> Any:
        if not blips:
            blips.append("x")
            return ProviderCallError("overloaded", error_type="provider_transient")
        return {"score": 7, "text": "ok"}

    fake_judge.model.replies["grade"] = once
    run = tmp_path / "run"
    assert cli.main(["score", *MODEL_ARGS, str(_answers(tmp_path, "q1", "q2")), "--run-dir", str(run)]) == 0
    events = _rows(run / "events.jsonl")
    kinds = [e["event"] for e in events]
    assert kinds[0] == "run_start" and kinds[-1] == "run_end"
    assert kinds.count("answer_start") == kinds.count("answer_end") == 2
    [retry] = [e for e in events if e["event"] == "model_retry"]
    assert (
        retry["line"] in (1, 2) and retry["step"].startswith("judge:") and retry["error_type"] == "provider_transient"
    )
    ends = [e for e in events if e["event"] == "answer_end"]
    assert [e["line"] for e in ends] == [1, 2] and all(e["overall"] == 7.0 for e in ends)
    assert all("ts" in e for e in events)


@pytest.mark.parametrize("priced", [True, False])
@pytest.mark.usefixtures("no_list_prices")
def test_the_run_end_event_logs_this_runs_spend_and_the_runs_total_or_none_when_it_is_unknown(
    tmp_path: Path, fake_judge: JudgeFakes, priced: bool
) -> None:
    fake_judge.model.replies["grade"] = {"score": 7, "text": "ok"}
    fake_judge.model.usage = {"inputTokens": 100, "outputTokens": 10}
    run = tmp_path / "run"
    args = ["score", *MODEL_ARGS, str(_answers(tmp_path, "q1")), "--run-dir", str(run)]
    if priced:
        prices = {"models": {MODEL: {"input_per_mtok": 1.0, "output_per_mtok": 10.0}}, "web_calls": {"exa": 0.0}}
        args += ["--prices", str(prices_file(tmp_path, prices))]
    assert cli.main(args) == 0
    [end] = [e for e in _rows(run / "events.jsonl") if e["event"] == "run_end"]
    total = json.loads((run / "summary.json").read_text(encoding="utf-8"))["cost"]["total_usd"]
    assert end["run_total_usd"] == total
    assert (total is not None) is priced  # unpriced: None, as the report says, never 0.0
    assert (end["spent_usd"], end["unpriced"]) == ((total, 0) if priced else (0.0, 1))


@pytest.mark.usefixtures("no_list_prices")
def test_a_resumed_runs_end_event_spends_only_its_own_answers(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    fake_judge.model.replies["grade"] = {"score": 7, "text": "ok"}
    fake_judge.model.usage = {"inputTokens": 100, "outputTokens": 10}
    prices = {"models": {MODEL: {"input_per_mtok": 1.0, "output_per_mtok": 10.0}}, "web_calls": {"exa": 0.0}}
    run, answers = tmp_path / "run", _answers(tmp_path, "q1", "q2")
    args = ["score", *MODEL_ARGS, str(answers), "--run-dir", str(run), "--prices", str(prices_file(tmp_path, prices))]
    assert cli.main(args) == 0
    max((run / "answers").iterdir()).unlink()  # as if the run stopped before its last answer was saved
    assert cli.main([*args, "--resume"]) == 0
    first, second = [e for e in _rows(run / "events.jsonl") if e["event"] == "run_end"]
    total = json.loads((run / "summary.json").read_text(encoding="utf-8"))["cost"]["total_usd"]
    assert second["run_total_usd"] == pytest.approx(total)
    assert first["spent_usd"] == pytest.approx(total)  # both answers, then the resume's one answer
    assert second["spent_usd"] == pytest.approx(total / 2)


def test_trace_keeps_every_model_and_tool_call_of_an_answer(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    run = tmp_path / "run"
    args = ["score", *MODEL_ARGS, str(_answers(tmp_path, "q1")), "--run-dir", str(run), "--trace"]
    assert cli.main(args) == 0
    entries = _rows(run / "traces" / "000001.jsonl")
    steps = {e["step"] for e in entries if e["kind"] == "model_call"}
    assert {"requirements", "completeness", "verify"} <= steps
    assert any(s.startswith("judge:") for s in steps)
    tools = [e for e in entries if e["kind"] == "tool_call"]
    assert {t["tool"] for t in tools} == {"web_search", "fetch_page"} and all(t["output"] for t in tools)
    # A tool's result is kept once, on its tool_call; the model call that read it points there.
    sent = json.dumps([e["input"] for e in entries if e["kind"] == "model_call"])
    assert all(t["output"] not in sent for t in tools) and "(see its tool_call)" in sent
    # The verifier's system prompt is kept the first time only, though every turn sends it.
    assert sum(bool(e.get("system")) for e in entries if e["step"] == "verify") == 1
    # Nothing in it is a key.
    assert "test-key" not in (run / "traces" / "000001.jsonl").read_text(encoding="utf-8")


def test_trace_needs_a_run_dir_and_repeats_one_or_more(
    tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = str(_answers(tmp_path, "q1"))
    with pytest.raises(SystemExit):
        cli.main(["score", *MODEL_ARGS, answers, "--trace"])
    assert "--trace needs --run-dir" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["score", *MODEL_ARGS, answers, "--repeats", "0"])
    assert "--repeats must be 1 or more" in capsys.readouterr().err


def test_repeats_score_the_same_evidence_again_and_report_the_spread(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    scores = iter([6, 8, 7] * 10)
    fake_judge.model.replies["grade"] = lambda request: {"score": next(scores), "text": "ok"}
    fake_judge.model.usage = {"inputTokens": 100, "outputTokens": 10}
    run = tmp_path / "run"
    prices = prices_file(tmp_path, {"models": {MODEL: {"input_per_mtok": 1.0, "output_per_mtok": 10.0}}})
    args = [
        *("score", *MODEL_ARGS, str(_answers(tmp_path, "q1")), "--run-dir", str(run), "--repeats", "3"),
        *("--prices", str(prices)),
    ]
    assert cli.main(args) == 0
    stages = [stage for stage, _ in fake_judge.model.calls]
    assert stages.count("requirements") == 1  # the evidence is gathered once
    [row] = read_rows(run / "scores.jsonl")
    assert len(row["repeats"]) == 2
    graded = [s for s in stages if s not in ("requirements", "completeness", "verify")]
    judge_calls = sum(u["calls"] for u in row["judgement"]["usage"] if u["role"] == "judge")
    assert len(graded) == 3 * judge_calls  # every repeat graded every dimension
    assert row["cost"]["models_usd"] == round(len(stages) * 0.0002, 6)  # every call, each repeat's included
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["repeats"] == 3 and summary["judge_spread"]
    assert json.loads((run / "manifest.json").read_text(encoding="utf-8"))["repeats"] == 3


def test_steps_nest_and_events_carry_their_context() -> None:
    seen: list[dict[str, Any]] = []
    with events_to(seen.append), events_to(line=4), step("repeat 2"), step("judge:coverage"), tracing() as trace:
        emit("model_retry", attempt=1)
        traced("model_call", system="s", input={})
        traced("model_call", system="s", input={})
    emit("lost")  # no sink outside the context
    assert seen == [{"event": "model_retry", "line": 4, "step": "repeat 2/judge:coverage", "attempt": 1}]
    assert [("system" in e, e["step"]) for e in trace.entries] == [
        (True, "repeat 2/judge:coverage"),
        (False, "repeat 2/judge:coverage"),
    ]
