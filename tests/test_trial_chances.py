"""How likely each word is before anything is paid for. The earlier answers are made up, so what is true of them (how
far they spread, which side is better) is known, and the chances are held to that."""

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

from tests.trial_fakes import OPUS, SONNET, Effect, Noise, experiment, made_up, number, rule
from webench.change.rule import ChangeRule
from webench.change.verdict import judge_change
from webench.errors import NoVerdict
from webench.explain.models import ExplainAnswer, ExplainInput
from webench.trial.chances import Chances, chances

RULE = rule(swaps=200_000)
SAME = {"old": Effect(), "new": Effect()}
SPEED = {"latency_s": -0.1}


def by_gain(result: Chances, change: str) -> dict[str, float]:
    """How often ``change`` is kept, by gain."""
    return {row.gain: row.keep for row in result.words if row.change == change}


@pytest.mark.parametrize("changes", [1, 3, 6])
def test_a_change_that_changes_nothing_is_kept_as_rarely_as_the_rule_says(changes: int) -> None:
    trial = experiment({f"change-{n}": SPEED for n in range(changes)})
    result = chances(made_up(SAME), trial, RULE, questions=40, studies=1000)
    assert result.false_keep <= 0.03
    # Half of a bar of 0.3 is for the better side, whatever the number of changes that share it.
    loose = rule(alpha=0.3, floors={"quality": -0.5}, swaps=200_000)
    assert 0.07 < chances(made_up(SAME), trial, loose, questions=40, studies=500).false_keep < 0.22


@pytest.mark.parametrize(
    ("measure", "far_above", "middling", "far_below"),
    [("quality", 0.1, 0.018, 0.0005), ("latency_s", -0.5, -0.09, -0.002), ("total_cost_usd", -0.5, -0.09, -0.002)],
)
def test_a_gain_is_kept_as_often_as_it_stands_out_from_the_spread(
    measure: str, far_above: float, middling: float, far_below: float
) -> None:
    gains = {"far-above": far_above, "middling": middling, "far-below": far_below}
    trial = experiment({name: {measure: gain} for name, gain in gains.items()})
    earlier = made_up(SAME, noise=Noise(quality=0.02))
    result = chances(earlier, trial, RULE, questions=40, studies=400)
    assert result.keep_at_best("far-above") >= 0.95
    assert result.keep_at_best("far-below") <= 0.1
    for name in gains:
        kept = by_gain(result, name)
        assert kept["best"] >= kept["half"] - 0.03
        assert kept["half"] >= kept["none"] - 0.03
        assert kept["none"] <= 0.03
    middle = by_gain(result, "middling")
    assert middle["best"] > middle["half"] + 0.2
    assert middle["half"] > middle["none"] + 0.03


def test_every_change_has_a_row_for_each_gain_and_its_chance_at_best_is_read_from_them() -> None:
    trial = experiment({"strong": {"quality": 0.2}, "a-weak-one": {"quality": 0.001}})
    result = chances(made_up(SAME, questions=30), trial, RULE, questions=20, studies=200)
    assert (result.questions, result.earlier_questions, result.studies) == (20, 30, 200)
    assert [(row.change, row.gain) for row in result.words] == [
        ("strong", "best"),
        ("strong", "half"),
        ("strong", "none"),
        ("a-weak-one", "best"),
        ("a-weak-one", "half"),
        ("a-weak-one", "none"),
    ]
    for row in result.words:
        assert min(row.keep, row.drop, row.not_shown) >= 0
        assert row.keep + row.drop + row.not_shown == pytest.approx(1)
    assert result.keep_at_best("strong") == result.words[0].keep > 0.9
    assert result.keep_at_best("a-weak-one") == result.words[3].keep < 0.1
    for unknown in ("today", "another"):
        with pytest.raises(KeyError):
            result.keep_at_best(unknown)


def test_a_middling_gain_is_kept_more_often_with_more_questions() -> None:
    trial = experiment({"new": {"quality": 0.0225}})
    few, many = (
        chances(made_up(SAME), trial, RULE, questions=questions, studies=400).keep_at_best("new")
        for questions in (40, 160)
    )
    assert many > few + 0.3


def test_the_same_answers_in_any_order_give_the_same_chances_and_another_seed_other_draws() -> None:
    earlier = made_up(SAME, setups=2)
    mixed = list(earlier.answers)
    random.Random(1).shuffle(mixed)
    assert mixed != earlier.answers
    changes = {"better": {"quality": 0.02}, "faster": {"latency_s": -0.08}}

    def drawn(answers: list[ExplainAnswer], seed: int) -> Chances:
        given = earlier.model_copy(update={"answers": answers})
        return chances(given, experiment(changes, seed=seed), RULE, questions=40, studies=300)

    assert drawn(mixed, 3) == drawn(earlier.answers, 3)
    assert drawn(earlier.answers, 4).words != drawn(earlier.answers, 3).words


@pytest.mark.parametrize(
    "truly", [Effect(time=2.0), Effect(quality=0.1), Effect(cost=3.0)], ids=["twice as slow", "better", "dearer"]
)
def test_how_the_earlier_sides_differed_is_no_gain_of_a_change(truly: Effect) -> None:
    earlier, trial = made_up({"old": Effect(), "new": truly}), experiment({"new": SPEED})
    result = chances(earlier, trial, RULE, questions=40, studies=1000)
    without_gain = result.words[-1]
    assert without_gain.gain == "none"
    assert without_gain.keep <= 0.03
    assert without_gain.drop <= 0.03
    assert result.false_keep <= 0.03

    # One side stuck now and then makes the spread lopsided, which must not favour either word.
    stuck = [
        one.model_copy(update={"latency_s": 8 * (one.latency_s or 0)})
        if one.arm == "new" and number(one.question_id) % 10 == 0
        else one
        for one in earlier.answers
    ]
    speed_alone = rule("latency_s", alpha=0.3, floors={"quality": -0.5}, swaps=200_000)
    lopsided = chances(
        earlier.model_copy(update={"answers": stuck}), trial, speed_alone, questions=40, studies=1000
    ).words[-1]
    assert lopsided.keep == pytest.approx(lopsided.drop, abs=0.07)


def test_a_faster_change_is_kept_less_often_when_noisy_quality_has_a_tight_floor() -> None:
    earlier, trial = made_up(SAME, noise=Noise(quality=0.15)), experiment({"new": {"latency_s": -0.4}})
    loose, tight = (
        chances(
            earlier, trial, rule("latency_s", floors={"quality": floor}, swaps=200_000), questions=40, studies=300
        ).keep_at_best("new")
        for floor in (-0.5, -0.02)
    )
    assert loose >= 0.95
    assert tight <= 0.5


def _without_contrast(earlier: ExplainInput) -> ExplainInput:
    return earlier.model_copy(update={"manifest": earlier.manifest.model_copy(update={"contrasts": []})})


def _spoiled(**fields: Any) -> Callable[[ExplainInput], ExplainInput]:
    """The new side's answer to q1 with ``fields`` instead."""

    def spoil(earlier: ExplainInput) -> ExplainInput:
        answers = [
            one.model_copy(update=fields) if (one.question_id, one.arm) == ("q1", "new") else one
            for one in earlier.answers
        ]
        return earlier.model_copy(update={"answers": answers})

    return spoil


def _unanswered(earlier: ExplainInput) -> ExplainInput:
    kept = [one for one in earlier.answers if (one.question_id, one.arm) != ("q1", "new")]
    return earlier.model_copy(update={"answers": kept})


@pytest.mark.parametrize(
    ("spoil", "leaves"),
    [
        pytest.param(_without_contrast, 0, id="no contrast"),
        pytest.param(_unanswered, 1, id="one side didn't answer"),
        pytest.param(_spoiled(scores={"quality": None}), 1, id="no quality"),
        pytest.param(_spoiled(latency_s=None), 1, id="no time"),
        pytest.param(_spoiled(web_cost_usd=None), 1, id="no web cost"),
        pytest.param(_spoiled(model_cost_usd=None), 1, id="no model cost"),
    ],
)
def test_fewer_than_two_usable_questions_leave_nothing_to_draw_from(
    spoil: Callable[[ExplainInput], ExplainInput], leaves: int
) -> None:
    trial = experiment({"new": SPEED})
    with pytest.raises(NoVerdict):
        chances(spoil(made_up(SAME, questions=2)), trial, RULE, questions=10, studies=20)
    if leaves:
        of_three = chances(spoil(made_up(SAME, questions=3)), trial, RULE, questions=10, studies=20)
        assert of_three.earlier_questions == 2


@dataclass(frozen=True)
class Asked:
    """What was asked: a gain in one measure, how answers spread, and the models that answer in the coming trial. The
    earlier answers are two models' in any case."""

    gain: dict[str, float]
    truly: Effect
    noise: Noise
    models: tuple[str, ...]


@pytest.mark.parametrize(
    "asked",
    [
        pytest.param(
            Asked({"latency_s": -0.4}, Effect(time=0.6), Noise(quality=0.036), (SONNET,)),
            id="faster, with quality near its floor, by one of the two models",
        ),
        pytest.param(
            Asked({"quality": 0.05}, Effect(quality=0.05), Noise(quality=0.01, by_question=0.08), (SONNET, OPUS)),
            id="better, with a question's answers alike, by both models",
        ),
    ],
)
def test_the_chance_is_about_how_often_the_real_rule_says_keep(asked: Asked) -> None:
    earlier = made_up(SAME, questions=200, setups=2, noise=asked.noise)
    trial = experiment({"new": asked.gain}, models=asked.models)
    said = chances(earlier, trial, RULE, questions=40, studies=1000).keep_at_best("new")

    quick: ChangeRule = rule(swaps=12_000)
    sides = {"old": Effect(), "new": asked.truly}
    words = [
        one.word
        for seed in range(230, 260)
        for one in judge_change(made_up(sides, setups=len(asked.models), noise=asked.noise, seed=seed), quick)
    ]
    assert len(words) == 30
    assert said == pytest.approx(words.count("KEEP") / 30, abs=0.2)
