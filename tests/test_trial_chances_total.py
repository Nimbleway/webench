"""The chances of a trial where they are hard to tell: a few very long questions decide a total, a question is asked
more often than it was before, or the earlier answers are of several models. Nothing here is a real answer, so what is
true of every side is known, and the chances are held to what ``judge_change`` says of made-up trials."""

import random
from collections.abc import Sequence
from dataclasses import replace

import pytest

from tests.test_trial_typical import SAME, STEADY, scaled
from tests.trial_fakes import OPUS, SONNET, Effect, Noise, experiment, made_up, number, rule
from webench.change.rule import ChangeRule
from webench.change.verdict import judge_change
from webench.explain.models import ExplainInput
from webench.trial.chances import Chances, chances

QUESTIONS = 40
OFTEN, RARELY = -0.45, -0.02
"""A gain that no spread of 15% can hide, and one that is lost in it."""


def quick(measure: str, time_and_cost: str) -> ChangeRule:
    return rule(measure, time_and_cost=time_and_cost, swaps=4_000, floor_chance=0.1, resamples=1_000)


def truly(measure: str, gain: float) -> dict[str, Effect]:
    effect = Effect(time=1 + gain) if measure == "latency_s" else Effect(cost=1 + gain)
    return {"old": Effect(), "new": effect}


def share_kept(trials: Sequence[ExplainInput], by: ChangeRule) -> float:
    words = [one.word for trial in trials for one in judge_change(trial, by)]
    assert len(words) == len(trials) > 0
    return words.count("KEEP") / len(words)


def very_long(given: ExplainInput, long: set[int]) -> ExplainInput:
    """The questions with a number in ``long`` take, and cost, every side 50 times as much."""
    return scaled(given, lambda one: 50.0 if number(one.question_id) in long else 1.0)


@pytest.mark.parametrize(
    ("long", "measure"),
    [
        pytest.param(1, "latency_s", id="one very long question"),
        pytest.param(2, "total_cost_usd", id="two very dear ones"),
        pytest.param(3, "latency_s", id="three very long ones"),
    ],
)
def test_the_chance_by_the_total_is_about_the_real_rules_when_a_few_questions_make_up_most_of_it(
    long: int, measure: str
) -> None:
    by = quick(measure, "total")
    earlier = very_long(made_up(SAME, questions=QUESTIONS, noise=STEADY), set(range(long)))

    def expected(gain: float) -> Chances:
        return chances(earlier, experiment({"new": {measure: gain}}), by, questions=QUESTIONS)

    def really_kept(gain: float) -> float:
        """Each trial draws its questions from as many as the earlier answers, so a very long one may come twice or
        never."""
        trials = []
        for seed in range(500, 520):
            rng = random.Random(seed)
            drawn = {n for n in range(QUESTIONS) if rng.random() < long / QUESTIONS}
            answers = made_up(truly(measure, gain), questions=QUESTIONS, noise=STEADY, seed=seed)
            trials.append(very_long(answers, drawn))
        return share_kept(trials, by)

    often, rarely = really_kept(OFTEN), really_kept(RARELY)
    assert often >= 0.95
    assert rarely <= 0.2
    assert expected(OFTEN).keep_at_best("new") == pytest.approx(often, abs=0.25)
    assert expected(RARELY).keep_at_best("new") == pytest.approx(rarely, abs=0.25)
    assert expected(OFTEN).false_keep <= 0.03


WIDE = replace(STEADY, share=0.3)


def of_all_sizes(given: ExplainInput, seed: int) -> ExplainInput:
    """Some questions take, and cost, every side many times as much as others."""
    rng = random.Random(seed)
    sizes = [rng.lognormvariate(0, 1) for _ in range(QUESTIONS)]
    return scaled(given, lambda one: sizes[number(one.question_id)])


@pytest.mark.parametrize("repeats", [2, 3])
def test_asking_more_often_than_before_evens_out_what_was_chance(repeats: int) -> None:
    gain = -0.08
    by = quick("latency_s", "typical")

    def expected(*, asked: int, before: int) -> Chances:
        earlier = of_all_sizes(made_up(SAME, questions=QUESTIONS, repeats=before, noise=WIDE), seed=7)
        return chances(earlier, experiment({"new": {"latency_s": gain}}, repeats=asked), by, questions=QUESTIONS)

    trials = [
        made_up(truly("latency_s", gain), questions=QUESTIONS, repeats=repeats, noise=WIDE, seed=seed)
        for seed in range(500, 530)
    ]
    really = share_kept([of_all_sizes(trial, seed) for seed, trial in enumerate(trials)], by)

    once, again = expected(asked=1, before=1), expected(asked=repeats, before=1)
    assert 0.2 <= once.keep_at_best("new") <= 0.6
    assert again.keep_at_best("new") == pytest.approx(really, abs=0.2)
    assert again.keep_at_best("new") >= once.keep_at_best("new") + 0.15
    assert again.false_keep <= 0.03
    as_often_before = expected(asked=repeats, before=repeats)
    assert again.keep_at_best("new") == pytest.approx(as_often_before.keep_at_best("new"), abs=0.2)


def test_only_the_trials_own_assistant_and_models_tell_its_chances() -> None:
    """One model's costs hardly vary, another's vary a lot, and so do the first model's behind another assistant. Each
    of them answered 40 questions, ten of them the same as the next one's."""
    quiet, loud = Noise(quality=0.01, share=0.05), Noise(quality=0.01, share=0.6)
    before = [(f"claude-code/{SONNET}", quiet), (f"claude-code/{OPUS}", loud), (f"codex/{SONNET}", loud)]
    answers = []
    for n, (setup, noise) in enumerate(before):
        for one in made_up(SAME, questions=40, noise=noise, seed=n).answers:
            asked = f"q{number(one.question_id) + 30 * n}"
            answers.append(one.model_copy(update={"question_id": asked, "setup": setup}))
    earlier = made_up(SAME).model_copy(update={"answers": answers})

    def expected(*models: str) -> Chances:
        trial = experiment({"new": {"total_cost_usd": -0.05}}, models=models, repeats=2)
        return chances(earlier, trial, quick("total_cost_usd", "typical"), questions=40)

    first, second, both, unknown = expected(SONNET), expected(OPUS), expected(SONNET, OPUS), expected("another-model")
    assert first.keep_at_best("new") >= 0.95
    assert second.keep_at_best("new") <= 0.3
    assert [one.earlier_questions for one in (first, second, both, unknown)] == [40, 40, 70, 100]
    assert max(one.false_keep for one in (first, second, both, unknown)) <= 0.03
    # All answers are used, and not the first model's or the last one's alone.
    assert second.keep_at_best("new") < unknown.keep_at_best("new") < first.keep_at_best("new") - 0.2
