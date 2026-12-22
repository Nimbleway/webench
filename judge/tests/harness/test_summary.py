"""The run report: the summary's aggregates, latency percentiles, and the HTML page."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fakes import MODEL_ARGS, SETTINGS, JudgeFakes, answers_file, score_record
from web_evals import JUDGE_VERSION, Dimension, Evidence, EvidenceReport, Judgement, cli
from web_evals.harness.records import Cost
from web_evals.harness.report_html import render_html
from web_evals.harness.stats import percentile
from web_evals.harness.store import write_report
from web_evals.harness.summary import Summary, summarize
from web_evals.harness.summary_models import Percentile


def test_the_summary_gives_both_means_and_the_failures() -> None:
    records = [score_record(1, 8.0), score_record(2, 6.0), score_record(3, None)]
    summary = summarize([*records, score_record(4, judgement=None, error="invalid line")])
    assert (summary.answers, summary.scored, summary.failed) == (4, 2, 2)
    assert summary.overall_mean == 7.0
    assert summary.overall_mean_failed_as_zero == 3.5


def test_report_escapes_everything_from_the_run(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    out = tmp_path / "scores.jsonl"
    answers = answers_file(tmp_path, {"id": "<script>alert(1)</script>", "question": "q", "answer": "a"})
    fake_judge.model.replies["grade"] = {"score": 7, "text": "<b>ok</b>"}
    assert cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(out)]) == 0
    assert cli.main(["report", str(out)]) == 0
    page = (tmp_path / "scores.report.html").read_text(encoding="utf-8")
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert "&lt;b&gt;ok&lt;/b&gt;" in page  # judge text too
    assert json.loads((tmp_path / "scores.summary.json").read_text(encoding="utf-8"))["scored"] == 1


def test_percentiles_say_when_the_time_budget_cut_answers_short() -> None:
    times = [(float(s), False) for s in range(1, 20)] + [(300.0, True)]
    assert percentile(times, 50) == Percentile(seconds=10.0, at_least=False)
    assert percentile(times, 95) == Percentile(seconds=19.0, at_least=False)
    assert percentile([*times, (310.0, True)], 95) == Percentile(seconds=300.0, at_least=True)
    assert percentile([], 50) is None


def test_a_report_is_written_whole_under_its_prefix(tmp_path: Path) -> None:
    summary = write_report(tmp_path, [score_record(1, 8.0)], prefix="scores.")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["scores.report.html", "scores.summary.json"]
    assert Summary.model_validate_json((tmp_path / "scores.summary.json").read_text(encoding="utf-8")) == summary
    assert "<html" in (tmp_path / "scores.report.html").read_text(encoding="utf-8")


def test_reused_evidence_does_not_mark_this_runs_time_as_cut_short() -> None:
    report = EvidenceReport(hit_time_budget=True)
    evidence = Evidence(
        judge_version=JUDGE_VERSION, key="k", report=report, gathered_at=datetime.now(UTC), settings=SETTINGS,
        seconds=300.0, usage=[],
    )  # fmt: skip
    fresh = score_record(1, evidence=evidence, seconds=310.0)
    reused = score_record(2, evidence=evidence, seconds=10.0, evidence_reused_from="runs/first")
    summary = summarize([fresh, reused])
    assert summary.hit_time_budget == 1  # only the answer whose verifier ran out of time in this run


def test_each_mean_has_its_sd_and_a_seeded_bootstrap_interval() -> None:
    records = [score_record(n, float(v)) for n, v in enumerate([4, 6, 7, 8, 9, 6, 7, 5], start=1)]
    summary = summarize(records)
    assert summary.overall_mean == 6.5
    assert summary.overall_sd == 1.6
    interval = summary.overall_ci95
    assert interval is not None and interval.low < 6.5 < interval.high
    assert interval.high - interval.low < 3.0
    assert summarize(records).overall_ci95 == interval  # the same records give the same interval
    assert summary.overall_ci95_failed_as_zero == interval  # nothing failed: the same values


def test_a_mean_of_one_answer_has_no_spread() -> None:
    summary = summarize([score_record(1, 8.0)])
    assert (summary.overall_sd, summary.overall_ci95) == (None, None)


def test_dimensions_get_their_sd_and_interval() -> None:
    def dims(score: float) -> dict[str, Dimension]:
        return {"coverage": Dimension(score=score, text="t", status="scored")}

    summary = summarize([score_record(n, s, dimensions=dims(s)) for n, s in enumerate([5.0, 7.0, 9.0], start=1)])
    coverage = summary.dimensions["coverage"]
    assert (coverage.mean, coverage.sd) == (7.0, 2.0)
    assert coverage.ci95 is not None and coverage.ci95.low >= 5.0 and coverage.ci95.high <= 9.0


def _evidence(report: dict[str, Any]) -> Evidence:
    return Evidence(
        judge_version=JUDGE_VERSION, key="k", report=EvidenceReport.model_validate(report),
        gathered_at=datetime.now(UTC), settings=SETTINGS, seconds=1.0, usage=[],
    )  # fmt: skip


def test_citation_precision_and_claim_support_are_counted_from_the_fact_check() -> None:
    report = {
        "verification": {
            "claims": [
                {"claim": "a", "verdict": "supported"},
                {"claim": "b", "verdict": "contradicted"},
                {"claim": "c", "verdict": "unverifiable"},
                {"claim": "d", "verdict": "supported"},
                "a bare claim, with no verdict",
            ],
            "citation_checks": [
                {"url": "https://a.test", "supports": True},
                {"url": "https://b.test", "supports": False},
                {"url": "https://c.test", "supports": None},
            ],
        }
    }
    parsed = EvidenceReport.model_validate(report)
    assert (parsed.citation_precision(), parsed.claim_support_rate()) == (0.5, 0.5)
    assert (EvidenceReport().citation_precision(), EvidenceReport().claim_support_rate()) == (None, None)
    metrics = summarize([score_record(1, evidence=_evidence(report)), score_record(2)]).evidence_metrics
    assert metrics is not None
    assert (metrics.citation_precision.mean, metrics.citation_precision.answers) == (0.5, 1)
    assert summarize([score_record(1)]).evidence_metrics is None


def test_repeats_give_the_judges_spread_per_dimension() -> None:
    def judged(coverage: float, accuracy: float) -> Judgement:
        dims = {
            "coverage": Dimension(score=coverage, text="t", status="scored"),
            "factual_accuracy": Dimension(score=accuracy, text="t", status="scored"),
        }
        return score_record(dimensions=dims).judgement  # type: ignore[return-value]

    first = score_record(1, dimensions=judged(6, 8).dimensions, repeats=[judged(8, 8), judged(7, 8)])
    second = score_record(2, dimensions=judged(5, 9).dimensions, repeats=[judged(5, 9), judged(5, 9)])
    summary = summarize([first, second])
    assert summary.repeats == 3
    spread = summary.judge_spread
    assert spread is not None
    assert (spread["coverage"].differed, spread["coverage"].answers, spread["coverage"].range_mean) == (1, 2, 1.0)
    assert (spread["factual_accuracy"].differed, spread["factual_accuracy"].sd_mean) == (0, 0.0)
    assert summarize([score_record(1)]).judge_spread is None


def test_the_report_shows_intervals_rates_and_spread() -> None:
    dims = {"coverage": Dimension(score=6.0, text="t", status="scored")}
    again = score_record(dimensions={"coverage": Dimension(score=8.0, text="t", status="scored")}).judgement
    records = [
        score_record(1, 6.0, dimensions=dims, repeats=[again]),
        score_record(2, 8.0, dimensions=dims, evidence=_evidence({})),
    ]
    page = render_html(records, summarize(records))
    assert "95% interval" in page and "From the fact-checks" in page and "Judge spread over 2 repeats" in page


def test_an_invalid_line_does_not_make_the_runs_cost_unknown() -> None:
    priced = Cost(models_usd=0.25, web_calls_usd=0.05, total_usd=0.3)
    records = [
        score_record(1, cost=priced),
        score_record(2, None, judgement=None, cost=None, error="invalid line: not UTF-8"),
        score_record(3, cost=priced),
    ]
    cost = summarize(records).cost
    assert (cost.models_usd, cost.web_calls_usd, cost.total_usd, cost.unpriced) == (0.5, 0.1, 0.6, [])


def test_an_unpriced_part_still_makes_the_total_unknown() -> None:
    records = [
        score_record(1, cost=Cost(models_usd=None, web_calls_usd=0.05, total_usd=None, unpriced=["valar:m"])),
        score_record(2, cost=Cost(models_usd=0.25, web_calls_usd=0.05, total_usd=0.3)),
    ]
    cost = summarize(records).cost
    assert (cost.total_usd, cost.unpriced) == (None, ["valar:m"])


def test_every_table_of_the_page_closes_itself() -> None:
    records = [score_record(1), score_record(2, None, judgement=None, error="failed: x", failure="failed")]
    page = render_html(records, summarize(records))
    assert page.count("<table>") == page.count("</table>") >= 2


def test_an_invalid_line_is_not_timed() -> None:
    timed = [score_record(1, seconds=10.0), score_record(2, seconds=30.0)]
    invalid = score_record(3, judgement=None, error="invalid line: x", failure="invalid_line", seconds=0.0)
    assert summarize([*timed, invalid]).seconds_mean == 20.0


def test_a_run_with_no_records_has_an_unknown_cost_not_zero() -> None:
    cost = summarize([]).cost
    assert (cost.models_usd, cost.web_calls_usd, cost.total_usd, cost.unpriced) == (None, None, None, [])
