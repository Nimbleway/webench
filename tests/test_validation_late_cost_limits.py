"""What the limit on cost makes of an answer that never came: it passes only if the comparison least favourable to the
candidate does, fails only if the most favourable one does, and says what was assumed."""

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import agent_response, model_turn, web_call
from tests.test_cli import VALIDATE, v3
from tests.test_validation_commands import SETTINGS, root
from tests.test_validation_final_failures import CANDIDATE, Hours, LateCandidate, Scripted, run_stage
from tests.test_validation_gate_limits import LimitsApi, cli_api
from tests.test_validation_late_cost import GPT, LATE, Costs, assumed_range, costing, late, questions, reported, sides
from tests.test_validation_limits_groups import numbers
from tests.test_validation_release import gate_file, with_gate
from tests.test_validation_report import Part
from tests.validation_fakes import FakeWorker, Workers
from webench.models import AgentConfig, ResponseStatus
from webench.validation.gate import gate
from webench.validation.limits import LimitResult, check_limits
from webench.validation.report import ValidationReport
from webench.validation.thresholds import Thresholds

__all__ = ["cli_api", "root"]

UNPRICED = "no known price for some steps"


def on_cost(made: ValidationReport, **settings: Any) -> LimitResult:
    """What a limit of 12% more finds, from 4 compared questions on."""
    limits = {"max_cost_rise": 0.12, "min_questions": 3, "min_group_questions": 4, **settings}
    (result,) = check_limits(made, Thresholds.model_validate(limits))
    return result


def naming(name: str, texts: Sequence[str]) -> list[str]:
    return [text for text in texts if name in text]


def shown_past(texts: Sequence[str]) -> list[str]:
    return naming("is past the limit", texts)


def one_model(tmp_path: Path, budget: float, base: Costs, candidate: Costs) -> ValidationReport:
    configs = sides(budget)
    parts = costing(configs[0], base), costing(configs[1], candidate)
    return reported(tmp_path, configs, questions(len(base)), *parts)


@pytest.mark.parametrize(
    ("budget", "base", "candidate", "verdict"),
    [
        pytest.param(0.50, [0.10] * 8, [LATE, *[0.30] * 7], "failed", id="three times as dear, one of its own"),
        pytest.param(0.50, [LATE, *[0.10] * 7], [0.30] * 8, "failed", id="three times as dear, one of the base's"),
        pytest.param(0.50, [LATE, *[0.10] * 7], [0.10] * 8, "passed", id="the same price, one of the base's"),
        pytest.param(0.05, [0.10] * 8, [LATE, *[0.10] * 7], "passed", id="the same price, one that can't be dearer"),
        pytest.param(0.80, [0.40] * 8, [LATE, *[0.10] * 7], "passed", id="a quarter of the price"),
        pytest.param(0.50, [0.10] * 8, [LATE, *[0.10] * 7], "not_shown", id="the same price, one that can be dearer"),
        pytest.param(1.00, [0.10] * 8, [*[LATE] * 4, *[0.10] * 4], "not_shown", id="past it only at the worst"),
    ],
)
def test_the_cost_limit_passes_by_the_unfavourable_comparison_and_fails_by_the_favourable_one(
    tmp_path: Path, budget: float, base: Costs, candidate: Costs, verdict: str
) -> None:
    result = on_cost(one_model(tmp_path, budget, base, candidate))
    assert (result.verdict, bool(result.reasons)) == (verdict, verdict != "passed")
    assert not naming(UNPRICED, result.reasons)


def test_a_failure_gives_the_numbers_of_the_favourable_comparison(tmp_path: Path) -> None:
    """The base's late answer at its budget: one answer 16, one 16 and one 2 times as dear, 8 times typically and 4.8
    times in all."""
    made = one_model(tmp_path, 0.80, (0.10, 0.10, LATE), (1.60, 1.60, 1.60))
    result = on_cost(made, min_group_questions=3)
    assert result.verdict == "failed"
    assert numbers(result.reasons[0]) >= {700.0, 380.0}


@pytest.mark.parametrize(
    ("base", "candidate", "verdict", "change", "ci95", "total", "as_free"),
    [
        pytest.param(
            (0.10, 0.10, LATE), (1.60, 1.60, 1.60), "failed", 7.0, (1.0, 15.0), 3.8, 2300.0,
            id="failed, by the favourable one: 16, 16 and 2 times as dear",
        ),
        pytest.param(
            (0.80, 0.80, 0.80), (0.10, 0.10, LATE), "passed", -0.75, (-0.875, 0.0), -0.583333, -91.7,
            id="passed, by the unfavourable one: an eighth twice, and the same",
        ),
        pytest.param(
            (0.10, 0.10, 0.10), (0.10, 0.10, LATE), "not_shown", 1.0, (0.0, 7.0), 2.333333, -33.3,
            id="not shown, by the unfavourable one: the same twice, and 8 times as dear",
        ),
    ],
)  # fmt: skip
def test_the_result_and_the_line_validate_prints_give_the_comparison_that_decided_the_limit(
    cli_api: LimitsApi,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    base: Costs,
    candidate: Costs,
    verdict: str,
    change: float,
    ci95: tuple[float, float],
    total: float,
    as_free: float,
) -> None:
    """The late answer is assumed to cost at most 0.80. ``as_free`` is the total's change, in percent, with it at
    nothing. A range over three questions ends at a single question's change."""
    limits = {"max_cost_rise": 0.12, "min_questions": 3, "min_group_questions": 3}
    cli_api.result = gate(one_model(tmp_path, 0.80, base, candidate), Thresholds.model_validate(limits))
    (result,) = cli_api.result.limits
    assert result.verdict == verdict
    assert result.change == pytest.approx(change)
    assert result.ci95 == pytest.approx(ci95)
    assert result.total == pytest.approx(total)

    v3(*VALIDATE)
    output = capsys.readouterr().out
    (line,) = [line for line in output.splitlines() if line.startswith("  cost: ")]
    assert verdict.replace("_", " ") in line
    assert numbers(line) >= {round(share * 100, 1) for share in (change, *ci95, total)}
    assert as_free not in numbers(output)


def test_too_few_compared_questions_never_fail_the_limit_with_a_late_answer_either(tmp_path: Path) -> None:
    made = one_model(tmp_path, 0.50, [0.10] * 8, [LATE, *[0.30] * 7])
    result = on_cost(made, min_group_questions=9)
    assert result.verdict == "not_shown"
    assert "too few compared questions (8" in result.reasons[0] and UNPRICED not in result.reasons[0]


def by_kind(tmp_path: Path, budget: float, base: Costs, candidate: Costs) -> ValidationReport:
    """36 research questions the candidate answers at half the price, and search questions at these costs."""
    configs = sides(budget)
    parts = [costing(config, [usd] * 36) for config, usd in zip(configs, (1.00, 0.50), strict=True)]
    parts += [costing(config, dollars, "s") for config, dollars in zip(configs, (base, candidate), strict=True)]
    return reported(tmp_path, configs, questions(36, search=len(base)), *parts)


@pytest.mark.parametrize(
    ("min_group_questions", "verdict", "failing", "noted"),
    [pytest.param(4, "failed", 1, 0, id="enough questions"), pytest.param(5, "passed", 0, 1, id="too few questions")],
)
def test_a_kind_of_question_past_the_limit_at_the_best_fails_it_or_is_noted(
    tmp_path: Path, min_group_questions: int, verdict: str, failing: int, noted: int
) -> None:
    made = by_kind(tmp_path, 0.20, [0.10] * 4, [LATE, 0.30, 0.30, 0.30])
    result = on_cost(made, min_group_questions=min_group_questions)
    assert result.verdict == verdict
    past = [shown_past(texts) for texts in (result.reasons, result.notes)]
    assert [len(texts) for texts in past] == [failing, noted]
    assert all("search" in text for texts in past for text in texts)


def test_a_model_past_the_limit_at_the_best_fails_it(tmp_path: Path) -> None:
    cheaper, dearer = sides(0.20), sides(0.20, GPT)
    parts = [
        costing(cheaper[0], [1.00] * 8),
        costing(cheaper[1], [0.20] * 8),
        costing(dearer[0], [0.10] * 8),
        costing(dearer[1], [LATE, *[0.30] * 7]),
    ]
    result = on_cost(reported(tmp_path, (*cheaper, *dearer), questions(8), *parts))
    assert result.verdict == "failed"
    assert [GPT in reason for reason in shown_past(result.reasons)] == [True]


def test_a_kind_of_question_whose_total_is_past_the_limit_at_the_best_is_noted(tmp_path: Path) -> None:
    """With the base's late answer at a dollar, three search answers cost 1.4 times the base's and one a cent on both
    sides. A draw with that one three times is still 1.39 times as dear in total, but 1.09 times typically."""
    made = by_kind(tmp_path, 0.50, (0.01, 1.00, 1.00, LATE), (0.01, 1.40, 1.40, 1.40))
    result = on_cost(made)
    assert (result.verdict, result.reasons) == ("passed", [])
    (note,) = naming("search", result.notes)
    assert "total" in note and 39.9 in numbers(note)


def test_a_kind_of_question_past_the_limit_only_at_the_worst_neither_fails_it_nor_is_noted(tmp_path: Path) -> None:
    """At two dollars each, three of the four search answers would be 20 times as dear."""
    result = on_cost(by_kind(tmp_path, 2.00, [0.10] * 4, [LATE, LATE, LATE, 0.10]))
    assert (result.verdict, result.reasons) == ("passed", [])
    assert not shown_past(result.notes)


def test_a_kind_of_question_with_nothing_to_assume_from_leaves_the_verdict_to_the_whole(tmp_path: Path) -> None:
    made = by_kind(tmp_path, 1.00, [0.10], [LATE])
    assert assumed_range(made.cost) == pytest.approx((1, 0.50, 1.00))
    result = on_cost(made, min_group_questions=2)
    assert (result.verdict, result.reasons) == ("passed", [])
    assert not shown_past(result.notes)


@pytest.mark.parametrize("side", [0, 1], ids=["base", "candidate"])
@pytest.mark.parametrize("dearer", [1, 3], ids=["the other model at the same price", "the other three times as dear"])
def test_a_model_with_no_other_answer_of_known_cost_makes_the_limit_not_shown_and_the_reason_says_so(
    tmp_path: Path, side: int, dearer: int
) -> None:
    known, silent = sides(0.50), sides(0.50, GPT)
    parts = [
        costing(known[0], [0.10] * 8),
        costing(known[1], [0.10 * dearer] * 8),
        costing(silent[side], [LATE] * 8),
        costing(silent[1 - side], [0.10] * 8),
    ]
    result = on_cost(reported(tmp_path, (*known, *silent), questions(8), *parts))
    reason = " ".join(result.reasons)
    assert result.verdict == "not_shown"
    assert re.search(r"\bother answers?\b", reason) and UNPRICED not in reason


def unpriced_call(config: AgentConfig, question: str, status: ResponseStatus) -> Part:
    return [agent_response(question, config, steps=[model_turn(0.10), web_call(cost=None)], status=status)], []


@pytest.mark.parametrize("dollars", [0.05, 0.30], ids=["half the price", "three times as dear"])
@pytest.mark.parametrize("where", ["another answer", "an earlier try of the late answer"])
def test_a_web_call_with_no_known_price_decides_beside_a_late_answer(
    tmp_path: Path, dollars: float, where: str
) -> None:
    configs = base, candidate = sides(0.06)
    unpriced = (
        unpriced_call(candidate, "q8", "ok")
        if where == "another answer"
        else unpriced_call(candidate, "q7", "our_error")
    )
    parts = costing(base, [0.10] * 8), costing(candidate, [dollars] * 6), unpriced, late(candidate, "q7")
    result = on_cost(reported(tmp_path, configs, questions(8), *parts))
    assert result.verdict == "not_shown"
    assert UNPRICED in result.reasons[0]
    assert not shown_past(result.notes)


def test_a_stored_report_from_before_assumed_costs_gives_the_same_result(tmp_path: Path) -> None:
    made = one_model(tmp_path, 0.50, [0.10] * 8, [0.30] * 8)
    stored = json.loads(made.model_dump_json())
    for part in (stored, *stored["groups"]):
        part["cost"].pop("assumed", None)
    loaded = ValidationReport.model_validate_json(json.dumps(stored))
    assert loaded == made
    assert on_cost(loaded) == on_cost(made)
    assert (on_cost(loaded).verdict, len(on_cost(loaded).reasons)) == ("failed", 3)


def test_a_stored_report_with_a_late_answer_from_before_assumed_costs_is_still_not_shown(tmp_path: Path) -> None:
    stored = json.loads(one_model(tmp_path, 0.50, [0.10] * 8, [LATE, *[0.30] * 7]).model_dump_json())
    for part in (stored, *stored["groups"]):
        part["cost"].pop("assumed", None)
        part["cost"]["unpriced_steps"] = 1
    result = on_cost(ValidationReport.model_validate_json(json.dumps(stored)))
    assert (result.verdict, len(result.reasons)) == ("not_shown", 1)


# --- what gate.json says ----------------------------------------------------------------------------------------------

GATE = "max_cost_rise = 0.12\nmin_questions = 4\nmin_group_questions = 4\nmin_answered = 0.9\nmin_judged = 0.9\n"


class PricedAndLate(LateCandidate):
    """Every answer costs what its side's do, and the candidate's to s1 never comes."""

    def __init__(self, hours: Hours, prices: Mapping[str, float]) -> None:
        super().__init__(hours, ("s1",), questions=16, after_s=1810.0)
        self.by_side = {side: {"cost": usd} for side, usd in prices.items()}
        self.candidate_usd = prices["candidate"]

    async def __call__(self, config: AgentConfig) -> FakeWorker:
        worker = await super().__call__(config)
        if config.name == CANDIDATE:
            worker.cost = self.candidate_usd
        return worker


def set_up(root: Path) -> None:
    (root / "agent_configs.toml").write_text(SETTINGS.replace("budget_usd = 0.36", "budget_usd = 0.30"))
    (root / "release.toml").write_text(with_gate(GATE))


def said(gate: dict[str, Any]) -> list[str]:
    return [*gate["failures"], *gate["notes"]]


@pytest.mark.parametrize(
    ("base", "candidate", "verdict", "half_passes", "least"),
    [
        pytest.param(0.40, 0.10, "passed", True, "$0.10", id="a quarter of the price"),
        pytest.param(0.05, 0.05, "not_shown", True, "$0.05", id="the same price"),
        pytest.param(0.05, 0.15, "failed", False, "$0.15", id="three times as dear"),
    ],
)
def test_one_late_answer_leaves_the_cost_limit_on_and_gate_json_says_once_what_was_assumed(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    base: float,
    candidate: float,
    verdict: str,
    half_passes: bool,
    least: str,
) -> None:
    """The late answer is final, so full holds the same 16 questions as half and asks nothing."""
    set_up(root)
    hours = Hours(monkeypatch)
    half = run_stage(root, PricedAndLate(hours, {"base": base, "candidate": candidate}), "half", clock=hours)
    full = run_stage(root, Scripted(), "full")
    for made, passes in ((half, half_passes), (full, verdict == "passed")):
        gate = gate_file(made)
        assert ([limit["verdict"] for limit in gate["limits"]], gate["passed"]) == ([verdict], passes)
        (sentence,) = [text for text in said(gate) if "$" in text]
        assert (sentence.count(least), sentence.count("$0.30")) == (1, 1)
        assert re.search(r"\b1 answer\b", sentence)


def test_gate_json_says_nothing_of_assumed_costs_when_every_answer_came(root: Path) -> None:
    set_up(root)
    made = run_stage(root, Workers({"base": {"cost": 0.05}, "candidate": {"cost": 0.15}}), "half")
    gate = gate_file(made)
    assert [limit["verdict"] for limit in gate["limits"]] == ["failed"]
    assert not [text for text in said(gate) if "$" in text or "assumed" in text]
