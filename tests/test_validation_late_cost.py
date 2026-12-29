"""An answer that never came has a model turn whose cost nobody knows. The report compares cost twice around it: once as
favourable to the candidate as the model's other answers allow, once as unfavourable."""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from tests.fixtures import T0, agent_config, agent_response, model_turn, prompt, web_call
from tests.test_validation_changes import present, spent
from tests.test_validation_report import Part, failed, report
from webench.hashing import agent_config_hash
from webench.models import AgentConfig, Prompt, Step
from webench.validation.changes import Change
from webench.validation.records import late_response
from webench.validation.report import ValidationReport

LATE = None
Costs = Sequence[float | None]  # of the first questions of a kind, in dollars; LATE for an answer that never came
Sides = tuple[AgentConfig, AgentConfig]  # base, candidate
SONNET, GPT = "claude-sonnet-5-5", "gpt-6.1-sol"


def sides(budget_usd: float, model: str = SONNET) -> Sides:
    return agent_config(model, "base", budget_usd=budget_usd), agent_config(model, "candidate", budget_usd=budget_usd)


def late(config: AgentConfig, question: str) -> Part:
    config_hash = agent_config_hash(config)
    return [late_response(question, config, config_hash, "no answer in time", started_at=T0, limit_s=900.0)], []


def costing(config: AgentConfig, dollars: Costs, kind: str = "q") -> Part:
    """An answer to each of ``q1``, ``q2``... that cost that much, or never came."""
    asked = {f"{kind}{number}": usd for number, usd in enumerate(dollars, 1)}
    answered, _ = spent(config, {question: usd for question, usd in asked.items() if usd is not None})
    never_came = [made for question, usd in asked.items() if usd is None for made in late(config, question)[0]]
    return [*answered, *never_came], []


def questions(research: int, search: int = 0) -> list[Prompt]:
    """``q1``, ``q2``... for research and ``s1``, ``s2``... for search."""
    return [
        *(prompt(f"q{number}") for number in range(1, research + 1)),
        *(prompt(f"s{number}", "search") for number in range(1, search + 1)),
    ]


def reported(tmp_path: Path, configs: Sequence[AgentConfig], asked: list[Prompt], *parts: Part) -> ValidationReport:
    return report(tmp_path, *parts, configs=tuple(configs), prompts=asked, stage="full", scorer_version=None)


def cost_of(made: ValidationReport, name: str) -> Change:
    """The cost change of the group with that name."""
    (found,) = [group.cost for group in made.groups if group.name == name]
    return present(found)


def assumed_range(change: Change | None) -> tuple[int, float, float]:
    """How many answers had an assumed cost, and the least and the most that was assumed."""
    found = present(change).assumed
    assert found is not None
    return found.answers, found.least_usd, found.most_usd


def comparisons(change: Change | None) -> tuple[Change, Change]:
    """The favourable comparison, then the unfavourable one."""
    found = present(change).assumed
    assert found is not None
    return found.favourable, found.unfavourable


def sums(change: Change) -> tuple[float, float]:
    """What the base's and the candidate's answers cost in all."""
    return change.base * change.pairs, change.candidate * change.pairs


def every_number(change: Change) -> list[float]:
    """The two sums, then the total change and its range, then the typical one and its range."""
    return [*sums(change), change.total.change, *change.total.ci95, change.typical.change, *change.typical.ci95]


@pytest.mark.parametrize(
    ("budget", "base", "candidate", "assumed", "favourable", "unfavourable"),
    [
        pytest.param(
            0.80, (0.10, 0.20, 0.40), (0.10, 0.40, LATE), (1, 0.10, 0.80),
            [0.70, 0.60, -0.142857, -0.75, 1.0, -0.206299, -0.75, 1.0],
            [0.70, 1.30, 0.857143, 0.0, 1.0, 0.587401, 0.0, 1.0],
            id="the candidate's, at most its budget",
        ),
        pytest.param(
            0.30, (0.10, 0.20, 0.40), (0.10, 0.40, LATE), (1, 0.10, 0.40),
            [0.70, 0.60, -0.142857, -0.75, 1.0, -0.206299, -0.75, 1.0],
            [0.70, 0.90, 0.285714, 0.0, 1.0, 0.259921, 0.0, 1.0],
            id="the candidate's, at most its dearest answer",
        ),
        pytest.param(
            0.30, (0.10, 0.40, LATE), (0.10, 0.20, 0.40), (1, 0.10, 0.40),
            [0.90, 0.70, -0.222222, -0.5, 0.0, -0.206299, -0.5, 0.0],
            [0.60, 0.70, 0.166667, -0.5, 3.0, 0.259921, -0.5, 3.0],
            id="the base's",
        ),
        pytest.param(
            0.30, (LATE, 0.20, 0.40), (0.10, 0.40, LATE), (2, 0.10, 0.40),
            [1.00, 0.60, -0.4, -0.75, 1.0, -0.5, -0.75, 1.0],
            [0.80, 0.90, 0.125, -0.5, 1.0, 0.0, -0.5, 1.0],
            id="one of each side's",
        ),
        pytest.param(
            0.30, (0.20, 0.40, LATE), (0.10, 0.40, LATE), (2, 0.10, 0.40),
            [1.00, 0.60, -0.4, -0.75, 0.0, -0.5, -0.75, 0.0],
            [0.80, 0.90, 0.125, -0.5, 1.0, 0.0, -0.5, 1.0],
            id="both sides' to one question",
        ),
    ],
)  # fmt: skip
def test_cost_is_compared_twice_around_an_answer_that_never_came(
    tmp_path: Path,
    budget: float,
    base: Costs,
    candidate: Costs,
    assumed: tuple[int, float, float],
    favourable: list[float],
    unfavourable: list[float],
) -> None:
    """One draw in 27 is one question three times, more than the 2.5% cut off each end, so every range ends at a single
    question's change."""
    configs = sides(budget)
    made = reported(tmp_path, configs, questions(3), costing(configs[0], base), costing(configs[1], candidate))
    assert assumed_range(made.cost) == pytest.approx(assumed)
    best, worst = comparisons(made.cost)
    assert every_number(best) == pytest.approx(favourable, abs=1e-6)
    assert every_number(worst) == pytest.approx(unfavourable, abs=1e-6)
    assert [(found.questions, found.pairs, found.typical_pairs) for found in (best, worst)] == [(3, 3, 3)] * 2


def test_every_answer_of_a_model_that_never_came_is_assumed_from_those_that_did(tmp_path: Path) -> None:
    configs = sides(0.40)
    parts = costing(configs[0], (0.10, 0.20, 0.10, 0.10)), costing(configs[1], (0.10, 0.20, LATE, LATE))
    made = reported(tmp_path, configs, questions(4), *parts)
    assert assumed_range(made.cost) == pytest.approx((2, 0.10, 0.40))
    favourable, unfavourable = comparisons(made.cost)
    assert (*sums(favourable), favourable.typical.change) == pytest.approx((0.50, 0.50, 0.0))
    assert (*sums(unfavourable), unfavourable.typical.change) == pytest.approx((0.50, 1.10, 1.0))


def test_the_range_is_that_models_on_that_side_and_the_report_gives_the_widest(tmp_path: Path) -> None:
    dear, cheap = sides(0.90), sides(0.04, GPT)
    made = reported(
        tmp_path,
        (*dear, *cheap),
        questions(3),
        costing(dear[0], (0.30, 0.50, LATE)),
        costing(dear[1], (0.40, 0.60, 0.50)),
        costing(cheap[0], (0.01, 0.02, 0.03)),
        costing(cheap[1], (0.02, 0.03, LATE)),
    )
    assert assumed_range(cost_of(made, SONNET)) == pytest.approx((1, 0.30, 0.90))
    assert assumed_range(cost_of(made, GPT)) == pytest.approx((1, 0.02, 0.04))
    assert assumed_range(made.cost) == pytest.approx((2, 0.02, 0.90))
    favourable, unfavourable = comparisons(made.cost)
    assert sums(favourable) == pytest.approx((1.76, 1.57))
    assert sums(unfavourable) == pytest.approx((1.16, 1.59))


def test_a_kind_of_question_takes_the_range_from_its_own_answers(tmp_path: Path) -> None:
    configs = sides(0.50)
    made = reported(
        tmp_path,
        configs,
        questions(2, search=3),
        costing(configs[0], (0.40, 0.40)),
        costing(configs[0], (0.40, 0.40, 0.40), "s"),
        costing(configs[1], (0.10, 0.20)),
        costing(configs[1], (0.40, 0.60, LATE), "s"),
    )
    assert assumed_range(made.cost) == pytest.approx((1, 0.10, 0.60))
    assert [sums(found) for found in comparisons(made.cost)] == [
        pytest.approx((2.00, 1.40)),
        pytest.approx((2.00, 1.90)),
    ]
    assert assumed_range(cost_of(made, "search")) == pytest.approx((1, 0.40, 0.60))
    assert [sums(found) for found in comparisons(cost_of(made, "search"))] == [
        pytest.approx((1.20, 1.40)),
        pytest.approx((1.20, 1.60)),
    ]
    assert cost_of(made, "research").assumed is None


@pytest.mark.parametrize("known", ["another step", "an earlier try"])
def test_what_is_known_of_an_answer_that_never_came_is_added_to_both_ends(tmp_path: Path, known: str) -> None:
    configs = base, candidate = sides(0.80)
    never_came = late(candidate, "q3")
    if known == "another step":
        steps = [web_call(cost=0.05), Step(kind="model_turn", latency_s=900.0)]
        never_came = [agent_response("q3", candidate, steps=steps, status="vendor_error")], []
    else:
        never_came[0].insert(0, agent_response("q3", candidate, steps=[model_turn(0.05)], status="our_error"))
    parts = costing(base, (0.10, 0.20, 0.40)), costing(candidate, (0.10, 0.40)), never_came
    made = reported(tmp_path, configs, questions(3), *parts)
    assert assumed_range(made.cost) == pytest.approx((1, 0.10, 0.80))
    favourable, unfavourable = comparisons(made.cost)
    assert sums(favourable) == pytest.approx((0.70, 0.65))
    assert sums(unfavourable) == pytest.approx((0.70, 1.35))


def test_the_range_counts_every_try_of_the_models_other_answers(tmp_path: Path) -> None:
    configs = base, candidate = sides(0.50)
    thrown_away: Part = (
        [
            agent_response(question, candidate, steps=[model_turn(usd)], status="our_error")
            for question, usd in (("q1", 0.05), ("q2", 0.30))
        ],
        [],
    )
    parts = costing(base, (0.10, 0.20, 0.40)), thrown_away, costing(candidate, (0.10, 0.30, LATE))
    made = reported(tmp_path, configs, questions(3), *parts)
    assert assumed_range(made.cost) == pytest.approx((1, 0.15, 0.60))
    assert [sums(found)[1] for found in comparisons(made.cost)] == pytest.approx([0.90, 1.35])


def test_an_answer_that_is_not_compared_gives_no_bound(tmp_path: Path) -> None:
    """The base's answer to q4 was lost and it was never asked q5."""
    configs = base, candidate = sides(0.80)
    parts = costing(base, (0.10, 0.20, 0.40)), costing(candidate, (0.10, 0.40, LATE, 0.01, 5.00))
    made = reported(tmp_path, configs, questions(5), *parts, failed(base, "q4", "our_error"))
    assert assumed_range(made.cost) == pytest.approx((1, 0.10, 0.80))
    assert [found.pairs for found in comparisons(made.cost)] == [3, 3]


def test_a_report_with_an_assumed_cost_reads_back_as_it_was_written(tmp_path: Path) -> None:
    configs = sides(0.80)
    parts = costing(configs[0], (0.10, 0.20, 0.40)), costing(configs[1], (0.10, 0.40, LATE))
    made = reported(tmp_path, configs, questions(3), *parts)
    assert assumed_range(made.cost)[0] == 1
    assert ValidationReport.model_validate_json(made.model_dump_json()) == made


@pytest.mark.parametrize("lost_on", [None, "base"], ids=["no late answer", "a late answer whose pair was lost"])
def test_nothing_is_assumed_without_a_late_answer_to_compare(tmp_path: Path, lost_on: str | None) -> None:
    configs = base, candidate = sides(0.80)
    parts = [costing(base, (0.10, 0.20, 0.40)), costing(candidate, (0.10, 0.40, 0.40))]
    if lost_on is not None:
        parts += [failed(base, "q4", "our_error"), late(candidate, "q4")]
    made = reported(tmp_path, configs, questions(4), *parts)
    cost = present(made.cost)
    assert every_number(cost) == pytest.approx([0.70, 0.90, 0.285714, 0.0, 1.0, 0.259921, 0.0, 1.0], abs=1e-6)
    assert (cost.pairs, cost.unpriced_steps) == (3, 0)
    stored = json.loads(made.model_dump_json())
    assert [part["cost"].get("assumed") for part in (stored, *stored["groups"])] == [None] * 3
