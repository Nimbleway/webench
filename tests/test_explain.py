"""``webench explain`` on an input folder: the sums add up, the benchmark's own counting rules are kept, and nothing
observed is reported as a cause. The example is the skill's invented one."""

import json
import re
from pathlib import Path
from typing import Any

import jsonschema  # type: ignore[import-untyped]
import pytest
from pydantic import ValidationError

from webench import api
from webench.cli.commands import Commands
from webench.cli.settings import Explain
from webench.errors import CorruptRecord, ExplainInputMissing, InvalidExplainInput, NothingToCompare
from webench.explain.files import read_input, read_references
from webench.explain.markdown import render
from webench.explain.models import ExplainAnswer, ExplainInput, ExplainManifest, Methodology, ReferenceTotal
from webench.explain.pairs import RESOURCES, percentile
from webench.explain.report import ContrastReport, ExplainReport, explain
from webench.explain.verify import verify

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / ".agents" / "skills" / "explain-benchmark" / "examples" / "synthetic"
SCHEMA = ROOT / "docs" / "explain.schema.json"
QUESTIONS = [f"q{n}" for n in range(6)]


def call(tool: str = "search", cost: float | None = 0.01, **extra: Any) -> dict[str, Any]:
    return {"tool": tool, "method": tool, "provider": "acme", "cost_usd": cost, "latency_s": 1.0, **extra}


def answer(question: str, arm: str, quality: float | None = 80.0, **extra: Any) -> dict[str, Any]:
    calls = extra.pop("calls", [call()])
    web = sum(made["cost_usd"] or 0.0 for made in calls)
    fields = {
        "question_id": question,
        "arm": arm,
        "scores": {"quality": quality},
        "web_cost_usd": web,
        "model_cost_usd": 0.10,
        "latency_s": 10.0,
        "model_turns": 2,
        "calls": calls,
    }
    return {**fields, **extra}


def manifest(**over: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "benchmark": "Bench",
        "dataset": "six questions",
        "arms": {"old": "the old arm", "new": "the new arm"},
        "metrics": [{"name": "quality", "label": "Quality"}],
        "contrasts": [{"name": "new vs old", "later": "new", "reference": "old"}],
    }
    return {**fields, **over}


def given(answers: list[dict[str, Any]], **over: Any) -> ExplainInput:
    return ExplainInput(
        manifest=ExplainManifest.model_validate(manifest(**over)),
        answers=[ExplainAnswer.model_validate(one) for one in answers],
    )


def write(folder: Path, answers: list[dict[str, Any]], **over: Any) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps(manifest(**over)))
    (folder / "answers.jsonl").write_text("".join(json.dumps(one) + "\n" for one in answers))
    return folder


def both(new: dict[str, Any], old: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Every question answered by both arms, each with the same extra fields."""
    return [
        one
        for question in QUESTIONS
        for one in (answer(question, "new", **new), answer(question, "old", **(old or {})))
    ]


def only(report: ExplainReport) -> ContrastReport:
    assert len(report.contrasts) == 1
    return report.contrasts[0]


def change(report: ExplainReport, measure: str) -> float:
    return next(c.change.mean_diff for c in only(report).comparisons if c.measure == measure)


def test_the_example_matches_its_reference_totals_and_its_committed_report() -> None:
    report = explain(read_input(EXAMPLE))
    checked = verify(report, read_references(EXAMPLE / "reference.jsonl"))
    assert checked and all(one.matches for one in checked)
    assert report.checks and all(check.passed for check in report.checks)
    assert render(report) == (EXAMPLE / "explain.md").read_text(), (
        "the sample report is stale: run webench explain on the example and copy explain.md over it"
    )


def test_the_example_follows_the_checked_in_schema_which_is_the_one_the_models_make() -> None:
    schemas = json.loads(SCHEMA.read_text())
    models = (ExplainManifest, ExplainAnswer, ReferenceTotal)
    assert schemas == {model.__name__: model.model_json_schema() for model in models}
    jsonschema.validate(json.loads((EXAMPLE / "manifest.json").read_text()), schemas["ExplainManifest"])
    for line in (EXAMPLE / "answers.jsonl").read_text().splitlines():
        jsonschema.validate(json.loads(line), schemas["ExplainAnswer"])


def test_the_cost_change_splits_exactly_by_kind_of_call_and_by_volume_and_price() -> None:
    new = {"calls": [call(cost=0.01), call(cost=0.01), call("research", 0.10, effort="high")], "model_turns": 5}
    report = explain(given(both({**new, "model_cost_usd": 0.20}, {"calls": [call(cost=0.03)]})))
    cost = only(report).cost
    assert cost is not None and cost.web_split is not None and cost.model_split is not None
    parts = {(part.choice.what, part.choice.effort): part.change_usd for part in cost.web_parts if part.choice}
    assert parts == {("research", "high"): pytest.approx(0.10), ("search", None): pytest.approx(-0.01)}
    assert (cost.total_change_usd, cost.web_change_usd, cost.model_change_usd) == pytest.approx((0.19, 0.09, 0.10))
    assert cost.web_split.from_volume_usd == pytest.approx((3 - 1) * (0.04 + 0.03) / 2)
    assert cost.web_split.from_volume_usd + cost.web_split.from_price_usd == pytest.approx(cost.web_change_usd)
    assert cost.model_split.unit == "model turns"
    assert cost.model_split.from_volume_usd + cost.model_split.from_price_usd == pytest.approx(cost.model_change_usd)


def test_web_cost_no_call_explains_has_its_own_row_and_still_adds_up() -> None:
    report = explain(given(both({"web_cost_usd": 0.05, "calls": [call(cost=0.01)]}, {"calls": [call(cost=0.01)]})))
    cost = only(report).cost
    assert cost is not None
    assert cost.web_parts[0].choice is None
    assert cost.web_parts[0].change_usd == pytest.approx(0.04)
    assert all(check.passed for check in report.checks)


def test_pairs_with_an_unknown_cost_are_counted_and_left_out_of_the_account() -> None:
    answers = both({"model_cost_usd": 0.20})
    answers[0]["model_cost_usd"] = None
    cost = only(explain(given(answers))).cost
    assert cost is not None
    assert (cost.pairs, cost.left_out) == (5, 1)
    assert cost.model_change_usd == pytest.approx(0.10)


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        ({}, -8.0),  # one failed (0) and one unscored (left out) of six, four at 90: (4 * 10 - 80) / 5
        ({"failed_score": None}, 10.0),
        ({"unscored": "zero"}, -20.0),
    ],
)
def test_failed_and_unscored_answers_count_as_the_manifest_says(metric: dict[str, Any], expected: float) -> None:
    answers = both({"quality": 90.0})
    answers[0].update(status="failed", scores={"quality": None})
    answers[2]["scores"] = {"quality": None}
    metrics = [{"name": "quality", "label": "Quality", **metric}]
    assert change(explain(given(answers, metrics=metrics)), "quality") == pytest.approx(expected)


def test_a_metric_that_does_not_apply_to_a_question_counts_nothing_even_when_the_answer_failed() -> None:
    answers = both({"quality": 90.0})
    for one in answers[:2]:
        one.update(status="failed", scores={})
    comparison = only(explain(given(answers))).comparisons[0]
    assert comparison.questions == 5
    assert comparison.change.mean_diff == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("rule", "p50", "p90"), [("nearest_rank", 5.5, 9.0), ("floor_rank", 5.5, 9.0), ("count_rank", 6.0, 10.0)]
)
def test_percentiles_follow_the_benchmarks_own_rule(rule: Any, p50: float, p90: float) -> None:
    values = [float(n) for n in range(1, 11)]
    method = Methodology(percentiles=rule)
    assert (percentile(values, 0.5, method), percentile(values, 0.9, method)) == (p50, p90)


def test_the_gap_splits_by_what_the_later_arm_ran_and_the_shares_add_up() -> None:
    answers = both({"quality": 80.0})
    for one in answers[:4:2]:
        one.update(scores={"quality": 50.0}, calls=[call(), call("research", 0.0)])
    contrast = only(explain(given(answers)))
    assert {part.group: part.contribution for part in contrast.by_route} == {
        "research + search": pytest.approx(-10.0),
        "search": pytest.approx(0.0),
    }
    assert contrast.choices == [], "a tool used on fewer than min_pairs questions isn't compared"


def test_bottlenecks_name_the_next_switch_to_test_without_summing_lifts() -> None:
    slower = {
        "quality": 60.0,
        "latency_s": 20.0,
        "model_cost_usd": 0.20,
        "calls": [call(start_s=1.0), call("research", 0.10, start_s=3.0)],
    }
    report = explain(given(both(slower, {"quality": 80.0, "latency_s": 10.0, "calls": [call(start_s=1.0)]})))
    assert report.bottlenecks[0].part == "quality"
    assert report.bottlenecks[0].certainty == "measured difference"
    assert [lead.label for lead in report.bottlenecks] == [
        "Quality",
        "Response time",
        "Model cost",
        "Total cost",
        "Web cost",
    ]
    text = render(report)
    assert "## 6. Bottlenecks to test next" in text
    assert "lifts can overlap" in text
    assert "Run the same questions with one route or provider choice changed" in text


def test_bottlenecks_do_not_report_unclear_differences_as_losses() -> None:
    answers = []
    for n, question in enumerate(QUESTIONS):
        answers.append(answer(question, "new", quality=75.0 if n % 2 else 85.0, latency_s=9.0 if n % 2 else 11.0))
        answers.append(answer(question, "old", quality=80.0, latency_s=10.0))
    report = explain(given(answers))
    assert report.bottlenecks == []
    assert "None: no measure had a worse verdict." in render(report)


def test_a_failed_call_a_poll_or_a_page_is_not_part_of_what_an_answer_ran() -> None:
    calls = [
        call("browse", 0.0, status="error"),
        call(),
        call("status", 0.0, role="poll"),
        call("more", 0.0, role="page"),
    ]
    report = explain(given(both({"calls": calls})))
    assert [part.group for part in only(report).by_route] == ["search"]
    new = next(arm for arm in report.arms if arm.arm == "new").overhead
    assert (new.polls, new.pages, new.failed_calls, new.calls_after_a_failure) == (1.0, 1.0, 1.0, 1.0)


def test_only_a_contrast_that_varies_one_thing_under_equal_limits_is_called_controlled() -> None:
    varies = {"name": "new vs old", "later": "new", "reference": "old", "varies": "the provider"}
    limits = {"budget_usd": 0.05, "deadline_s": 60.0}
    controlled = render(explain(given(both(limits, limits), contrasts=[varies])))
    assert "Controlled: only the provider differs" in controlled
    assert "same web budget and deadline" in controlled
    two = {**varies, "also_differs": ["the prompt"]}
    assert "differ in more than one thing (the provider; the prompt)" in render(
        explain(given(both({}), contrasts=[two]))
    )
    unequal = render(explain(given(both(limits, {**limits, "deadline_s": 90.0}), contrasts=[varies])))
    assert "Not controlled: the deadline differs within pairs" in unequal


def test_each_measure_gets_its_own_verdict_and_lower_cost_is_better() -> None:
    report = explain(given(both({"model_cost_usd": 0.05, "latency_s": 20.0})))
    verdicts = {comparison.measure: comparison.verdict for comparison in only(report).comparisons}
    assert verdicts == {
        "quality": "no clear difference",
        "total_cost_usd": "better",
        "web_cost_usd": "no clear difference",
        "model_cost_usd": "better",
        "latency_s": "worse",
    }


def test_too_few_questions_get_no_verdict() -> None:
    report = explain(given(both({"model_cost_usd": 0.05})[:8]))
    assert {comparison.verdict for comparison in only(report).comparisons} == {"too few questions"}


def test_a_shift_is_the_change_of_the_difference_over_the_questions_asked_in_both_conditions() -> None:
    short = [{**one, "condition": "short"} for one in both({"quality": 60.0}, {"quality": 80.0})]
    long = [{**one, "condition": "long"} for one in both({"quality": 85.0}, {"quality": 82.0})][:-2]
    shift = {"name": "Longer", "contrast": "new vs old", "from_condition": "short", "to_condition": "long"}
    report = explain(given([*short, *long], shifts=[{**shift, "varies": "the deadline"}]))
    quality = report.shifts[0].comparisons[0]
    assert quality.questions == 5
    alone = (quality.later_alone.mean_diff, quality.reference_alone.mean_diff)
    assert quality.change.mean_diff == pytest.approx(23.0)
    assert alone == pytest.approx((25.0, 2.0))


def test_what_the_traces_do_not_say_is_listed_as_missing() -> None:
    answers = both({"calls": [call(cost=None), call(effort="high", stand_in_price=True)], "model_turns": None})
    missing = {gap.what: (gap.missing, gap.of) for gap in explain(given(answers)).gaps if gap.arm == "new"}
    assert missing["working calls with no effort level"] == (6, 12)
    assert missing["calls of unknown cost"] == (6, 12)
    assert missing["calls priced by a stand-in"] == (6, 12)
    assert missing["answers with no count of model turns"] == (6, 6)


def test_the_report_separates_observations_from_causes_and_never_claims_shap_values() -> None:
    text = render(explain(read_input(EXAMPLE)))
    assert "Observed, not caused." in text
    assert "SHAP" not in text


def test_an_input_that_does_not_fit_together_is_refused_by_name(tmp_path: Path) -> None:
    with pytest.raises(ExplainInputMissing, match=r"manifest\.json"):
        read_input(tmp_path / "nothing")
    with pytest.raises(ExplainInputMissing, match=r"answers\.jsonl"):
        read_input(write(tmp_path / "empty", []))
    with pytest.raises(InvalidExplainInput, match="other"):
        read_input(write(tmp_path / "unlisted", [answer("q1", "other")]))
    with pytest.raises(InvalidExplainInput, match="new answered q1 more than once"):
        read_input(write(tmp_path / "twice", [answer("q1", "new"), answer("q1", "new")]))
    with pytest.raises(CorruptRecord, match="efort"):
        read_input(write(tmp_path / "typo", [answer("q1", "new", calls=[call(efort="high")]), answer("q1", "old")]))
    with pytest.raises(NothingToCompare):
        explain(read_input(write(tmp_path / "apart", [answer("q1", "new"), answer("q2", "old")])))


@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"contrasts": [{"name": "x", "later": "new", "reference": "gone"}]}, "gone"),
        ({"metrics": [{"name": "q", "label": "Q"}] * 2}, "two metrics share a name"),
        (
            {
                "shifts": [
                    {"name": "s", "contrast": "gone", "from_condition": "a", "to_condition": "b", "varies": "time"}
                ]
            },
            "gone",
        ),
    ],
)
def test_a_manifest_that_names_what_it_does_not_have_is_refused(over: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ExplainManifest.model_validate(manifest(**over))


def test_the_command_exits_1_and_names_the_total_that_differs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = write(tmp_path / "input", both({"model_cost_usd": 0.20}))
    totals = tmp_path / "reference.jsonl"
    right = {"subject": "new", "measure": "model_cost_usd", "value": 0.20}
    totals.write_text(json.dumps(right) + "\n")
    commands = Commands(api, tmp_path, {})
    assert commands.explain(Explain(input=folder, verify=totals, out=tmp_path / "out")) == 0
    assert (tmp_path / "out" / "explain.md").is_file() and (tmp_path / "out" / "explain.json").is_file()

    wrong = {"subject": "new vs old", "measure": "model_cost_usd", "value": 0.10, "low": 0.0, "high": 0.10}
    absent = {"subject": "new", "measure": "no_such", "value": 1.0}
    totals.write_text("".join(json.dumps(one) + "\n" for one in (right, wrong, absent)))
    capsys.readouterr()
    assert commands.explain(Explain(input=folder, verify=totals)) == 1
    out = capsys.readouterr().out
    assert "1 of 3 reference totals match" in out
    assert "new vs old (default) model_cost_usd: expected 0.1 [0.0, 0.1]" in out
    assert "no_such: the report has no such number" in out


def test_the_command_takes_one_source_and_run_options_only_with_runs() -> None:
    with pytest.raises(ValidationError, match="either --run or --input"):
        Explain()
    with pytest.raises(ValidationError, match="either --run or --input"):
        Explain(run=[Path("a")], input=Path("b"))
    with pytest.raises(ValidationError, match="only work with --run"):
        Explain(input=Path("b"), reference="old")


def test_a_call_logged_at_0_with_an_unknown_price_is_warned_about_and_a_free_one_is_not() -> None:
    calls = [call(), call("map", 0.0, zero_cost="unknown"), call("status", 0.0, role="poll", zero_cost="free")]
    report = explain(given(both({"calls": calls})))
    assert {arm.arm: arm.unknown_price_calls for arm in report.arms} == {"new": 6, "old": 0}
    assert render(report).count("**Warning:") == 1
    assert "**Warning: new logged 6 of 18 calls at $0 though their price isn't known.**" in render(report)
    assert change(report, "web_cost_usd") == pytest.approx(0.0), "the warning changes no cost"


def test_a_working_call_at_0_that_says_neither_is_listed_as_missing_without_a_warning() -> None:
    report = explain(given(both({"calls": [call(), call("map", 0.0), call("status", 0.0, role="poll")]})))
    missing = {gap.what: (gap.missing, gap.of) for gap in report.gaps if gap.arm == "new"}
    assert missing["working calls at $0 not marked free or unknown"] == (6, 12)
    assert "**Warning:" not in render(report)


@pytest.mark.parametrize("cost", [0.01, None])
def test_only_a_cost_of_0_can_be_marked_free_or_unknown(cost: float | None) -> None:
    with pytest.raises(ValidationError, match="zero_cost"):
        ExplainAnswer.model_validate(answer("q1", "new", calls=[call(cost=cost, zero_cost="free")]))


def test_refused_calls_are_not_part_of_the_volume_of_web_calls() -> None:
    refused = call(cost=0.0, status="refused")
    cost = only(explain(given(both({"calls": [call(), call(), refused]}, {"calls": [call(), call()]})))).cost
    assert cost is not None and cost.web_split is not None
    assert (cost.web_split.later_units, cost.web_split.reference_units) == (2, 2)
    assert (cost.web_split.from_volume_usd, cost.web_split.from_price_usd) == (0, 0)


def test_what_could_not_be_compared_is_listed() -> None:
    arms = {"old": "the old arm", "new": "the new arm", "third": "another model", "absent": "never ran"}
    contrasts = [{"name": f"{arm} vs old", "later": arm, "reference": "old"} for arm in ("new", "third", "absent")]
    shift = {"name": "Longer", "contrast": "new vs old", "from_condition": "default", "to_condition": "lnog"}
    answers = [*both({}), answer("q0", "third", setup="other")]
    report = explain(given(answers, arms=arms, contrasts=contrasts, shifts=[{**shift, "varies": "the deadline"}]))
    assert [one.contrast.name for one in report.contrasts] == ["new vs old"]
    assert report.shifts == []
    assert report.not_compared == [
        "third vs old, condition default: no question was answered by both arms in one setup",
        "absent vs old, condition default: no question was answered by both arms in one setup",
        "Longer: no question was answered by both arms of new vs old under both default and lnog",
    ]
    assert all(line in render(report) for line in report.not_compared)


def test_no_table_prints_an_interval_under_the_least_number_of_questions() -> None:
    timed = {"calls": [call(start_s=1.0)]}
    few = [
        {**one, "condition": condition, "setup": setup}
        for condition in ("short", "long")
        for setup in ("a", "b")
        for one in both({**timed, "latency_s": 12.0, "quality": 70.0}, timed)[:4]
    ]
    few[0]["status"] = "failed"
    shift = {"name": "Longer", "contrast": "new vs old", "from_condition": "short", "to_condition": "long"}
    report = explain(given(few, shifts=[{**shift, "varies": "the deadline"}]))
    assert report.shifts and all(contrast.time is not None for contrast in report.contrasts)
    assert not re.search(r"\([+-][^)|]* to [+-][^)|]*\)", render(report))


def test_groups_past_the_shown_ones_are_summed_in_a_last_row() -> None:
    answers = [
        one
        for n in range(15)
        for one in (answer(f"q{n}", "new", 80.0 + n, calls=[call(f"tool{n}")]), answer(f"q{n}", "old"))
    ]
    text = render(explain(given(answers)))
    assert "| 3 smaller groups | – | – | – | +0.2 | – | – |" in text


def test_a_poll_that_cost_something_is_named_as_its_jobs_settlement() -> None:
    settled, free = ([call("research"), call("research", cost, role="poll")] for cost in (0.20, 0.0))
    text = render(explain(given(both({"calls": settled}, {"calls": free}))))
    assert "research · acme (poll: the job's settled cost)" in text
    assert "research · acme (poll) |" in text


def test_a_failed_example_says_why() -> None:
    answers = both({"quality": 90.0})
    answers[0].update(status="failed", error="server failed: acme")
    assert "failed (server failed: acme), 0.0" in render(explain(given(answers)))


def test_arms_whose_differences_were_not_recorded_say_so() -> None:
    assert "What differs between the arms wasn't recorded" in render(explain(given(both({}))))


def test_a_cut_last_line_of_an_input_file_is_refused(tmp_path: Path) -> None:
    folder = write(tmp_path / "input", both({}))
    totals = tmp_path / "reference.jsonl"
    totals.write_text('{"subject": "new", "measure": "latency_s", "value": 10.0},\n')
    with pytest.raises(CorruptRecord, match="line 1"):
        read_references(totals)
    with (folder / "answers.jsonl").open("a") as answers:
        answers.write('{"question_id": "q9"')
    with pytest.raises(CorruptRecord, match="line 13"):
        read_input(folder)


@pytest.mark.parametrize("name", [*RESOURCES, "latency_p50_s", "latency_p90_s", "web_calls"])
def test_a_metric_may_not_take_the_name_of_a_built_in_measure(name: str) -> None:
    with pytest.raises(ValidationError, match=f"its own measures called {name}"):
        ExplainManifest.model_validate(manifest(metrics=[{"name": name, "label": "Score"}]))


def test_an_error_of_several_lines_stays_in_its_table_row() -> None:
    answers = both({})
    answers[0].update(status="failed", error="HTTP 502\n<html>\n  bad gateway")
    report = render(explain(given(answers)))
    assert "failed (HTTP 502 <html> bad gateway)" in report
