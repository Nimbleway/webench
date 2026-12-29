"""A trial by a rule that decides time and cost on the typical answer: the chances before it, and the reading after it.
Nothing here is a real answer, so what is true of every side is known."""

import random
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from tests.fixtures import agent_response, model_turn, prompts, web_call
from tests.harness_fakes import TIMEOUT_ERROR, store
from tests.trial_fakes import (
    FAILED,
    OPUS,
    SONNET,
    TIMED_OUT,
    TODAY,
    Answer,
    Answers,
    Effect,
    Noise,
    add_answer,
    experiment,
    made_up,
    number,
    one_pass,
    rule,
    side_config,
)
from webench.change.rule import ChangeRule
from webench.change.verdict import Word, judge_change
from webench.errors import NoVerdict
from webench.explain.models import ExplainAnswer, ExplainInput
from webench.trial.chances import chances
from webench.trial.experiment import Experiment
from webench.trial.reading import SlowAnswer, TrialReport, read_trial

STEADY = Noise(quality=0.01)  # so that the floor of quality is always out of question
TYPICAL, TOTAL = (rule(time_and_cost=setting, swaps=200_000) for setting in ("typical", "total"))
SAME = {"old": Effect(), "new": Effect()}


def scaled(given: ExplainInput, times: Callable[[ExplainAnswer], float]) -> ExplainInput:
    """``given`` with the time and the cost of every answer multiplied by what ``times`` says of it."""
    answers = []
    for one in given.answers:
        by = times(one)
        changed = {name: by * (getattr(one, name) or 0) for name in ("latency_s", "model_cost_usd", "web_cost_usd")}
        answers.append(one.model_copy(update=changed))
    return given.model_copy(update={"answers": answers})


def one_very_long(given: ExplainInput) -> ExplainInput:
    """The first question takes every side 50 times as long, and costs 50 times as much."""
    return scaled(given, lambda one: 50.0 if number(one.question_id) == 0 else 1.0)


@pytest.mark.parametrize("changes", [1, 3, 6])
def test_a_change_that_changes_nothing_is_rarely_kept_however_widely_times_spread(changes: int) -> None:
    rng = random.Random(3)
    sizes = [rng.lognormvariate(0, 1.5) for _ in range(40)]
    earlier = scaled(made_up(SAME, noise=replace(STEADY, share=0.4)), lambda one: sizes[number(one.question_id)])
    trial = experiment({f"change-{n}": {"latency_s": -0.35} for n in range(changes)})
    result = chances(earlier, trial, TYPICAL, questions=40, studies=1000)
    assert result.false_keep <= 0.03
    # It is rare because nothing changed and not because nothing could be seen: a true gain is.
    assert result.keep_at_best("change-0") >= 0.8


@pytest.mark.parametrize("measure", ["latency_s", "total_cost_usd"])
def test_a_gain_of_every_answer_is_nearly_always_kept_even_when_one_answer_rules_the_total(measure: str) -> None:
    trial = experiment({"new": {measure: -0.2}})

    def kept(earlier: ExplainInput, by: ChangeRule) -> list[float]:
        """How often at the best gain, at half of it and at none, and how often it is dropped at none."""
        best, half, none = chances(earlier, trial, by, questions=40, studies=1000).words
        return [best.keep, half.keep, none.keep, none.drop]

    alike = one_very_long(made_up(SAME, noise=STEADY))
    best, half, none, _ = kept(alike, TYPICAL)
    assert best >= 0.9
    # By the total too: ``judge_change`` keeps such a gain in 39 or 40 of 40 made-up trials.
    assert kept(alike, TOTAL)[0] >= 0.9
    assert best >= half >= none
    assert half > none + 0.1

    # The later side took twice as long, but for the very long answer, which rules the total.
    twice = scaled(alike, lambda one: 2.0 if one.arm == "new" and number(one.question_id) > 0 else 1.0)
    _, _, falsely_kept, falsely_dropped = kept(twice, TYPICAL)
    assert falsely_kept <= 0.03
    assert falsely_dropped <= 0.03
    twice_everywhere = made_up({"old": Effect(), "new": Effect(time=2.0, cost=2.0)}, noise=STEADY)
    assert kept(one_very_long(twice_everywhere), TYPICAL) == pytest.approx(kept(alike, TYPICAL), abs=0.02)


@dataclass(frozen=True)
class Spread:
    """How far a trial's answers spread: the share of questions that take every side 50 times as long, and the share of
    single answers that get stuck and take 100 times as long."""

    long_questions: float = 0.0
    stuck_answers: float = 0.0

    def over(self, given: ExplainInput, seed: int) -> ExplainInput:
        rng = random.Random(seed)
        long = {f"q{n}" for n in range(200) if rng.random() < self.long_questions}

        def times(one: ExplainAnswer) -> float:
            stuck = rng.random() < self.stuck_answers
            return (50.0 if one.question_id in long else 1.0) * (100.0 if stuck else 1.0)

        return scaled(given, times)


@pytest.mark.parametrize(
    ("spread", "time", "questions"),
    [
        pytest.param(Spread(long_questions=0.05), 0.92, 40, id="a few very long questions"),
        pytest.param(Spread(stuck_answers=0.02), 0.7, 100, id="stuck answers that often make the total rise"),
    ],
)
def test_the_chance_is_about_how_often_the_rule_keeps_the_typical_answers_gain(
    spread: Spread, time: float, questions: int
) -> None:
    by = rule("latency_s", time_and_cost="typical", swaps=4_000)
    earlier = spread.over(made_up(SAME, questions=200, noise=STEADY), seed=2)
    trial = experiment({"new": {"latency_s": time - 1}})
    said = chances(earlier, trial, by, questions=questions, studies=1000).keep_at_best("new")

    sides = {"old": Effect(), "new": Effect(time=time)}
    words = [
        one.word
        for seed in range(400, 430)
        for one in judge_change(spread.over(made_up(sides, questions=questions, noise=STEADY, seed=seed), seed), by)
    ]
    assert len(words) == 30
    assert said == pytest.approx(words.count("KEEP") / 30, abs=0.2)


NO_TIME = {"latency_s": 0.0}
NO_COST = {"model_cost_usd": 0.0, "web_cost_usd": 0.0}


@pytest.mark.parametrize(
    ("side", "instead", "setups", "drawn_from"),
    [
        pytest.param("new", NO_TIME, 1, 2, id="the later answer took no time"),
        pytest.param("old", NO_TIME, 1, 2, id="the first answer took no time"),
        pytest.param("new", NO_COST, 1, 2, id="the later answer cost nothing"),
        pytest.param("old", NO_COST, 1, 2, id="the first answer cost nothing"),
        pytest.param("new", NO_COST, 2, 3, id="another model's pair is left"),
        pytest.param("new", {"web_cost_usd": 0.0}, 1, 3, id="only its web calls cost nothing"),
        pytest.param("new", {"scores": {"quality": 0.0}}, 1, 3, id="its quality is 0"),
    ],
)
def test_an_earlier_pair_that_took_or_cost_nothing_is_not_drawn_from(
    side: str, instead: dict[str, object], setups: int, drawn_from: int
) -> None:
    earlier, trial = made_up(SAME, questions=3, setups=setups), experiment({"new": {"latency_s": -0.2}})
    answers = [
        one.model_copy(update=instead) if (one.question_id, one.setup, one.arm) == ("q1", "model-0", side) else one
        for one in earlier.answers
    ]
    spoiled = earlier.model_copy(update={"answers": answers})
    assert chances(spoiled, trial, TYPICAL, questions=10, studies=20).earlier_questions == drawn_from
    assert chances(spoiled, trial, TOTAL, questions=10, studies=20).earlier_questions == 3


BEST = {"quality": 0.5, "latency_s": -0.9, "total_cost_usd": -0.9}


def read_one(path: Path, trial: Experiment, answers: Answers, by: ChangeRule, *, questions: int) -> TrialReport:
    """A trial of one pass."""
    return read_trial([one_pass(path, trial, prompts(questions), answers)], trial, by)


def chosen(report: TrialReport) -> dict[str, int]:
    assert report.winner is not None
    return report.winner.chosen


@pytest.mark.parametrize("measure", ["latency_s", "total_cost_usd"])
@pytest.mark.parametrize(
    ("setting", "words", "wins"),
    [
        ("typical", ["NOT SHOWN", "KEEP"], {"all-but-one": 5}),
        # The one very long question is out of the choice once, when its own part is measured.
        ("total", ["NOT SHOWN", "NOT SHOWN"], {"only-one": 4, "all-but-one": 1}),
    ],
)
def test_the_words_and_the_winner_follow_what_the_rule_decides_time_and_cost_on(
    tmp_path: Path, measure: str, setting: str, words: list[Word], wins: dict[str, int]
) -> None:
    """One change halves the one very long answer and nothing else, the other halves every answer but that one."""
    trial = experiment({"only-one": BEST, "all-but-one": BEST}, choose_by=measure)

    def answers(side: str, model: str, question: str) -> Answer:
        long = {TODAY: 4000.0, "only-one": 2000.0, "all-but-one": 4200.0}
        others = {TODAY: 40.0, "only-one": 40.0, "all-but-one": 20.0}
        units = (long if question == "q1" else others)[side]
        return Answer(seconds=units) if measure == "latency_s" else Answer(model_usd=units / 400, calls=())

    report = read_one(tmp_path / "pass-1", trial, answers, rule(time_and_cost=setting), questions=20)
    assert [one.word for one in report.verdicts] == words
    assert chosen(report) == wins


def add_stopped(folder: Path, trial: Experiment, side: str, question: str) -> None:
    """An assistant stopped at its time limit, which never said what its model cost."""
    steps = [model_turn(None, latency_s=90.0), web_call(cost=0.01)]
    response = agent_response(question, side_config(trial, side), steps=steps, status="vendor_error")
    store(folder, response.model_copy(update={"error": TIMEOUT_ERROR}))


def add_failed_without_a_trace(folder: Path, trial: Experiment, side: str, question: str) -> None:
    add_answer(folder, side_config(trial, side), question, replace(FAILED, model_usd=0.0, calls=()))


def add_answered_for_nothing(folder: Path, trial: Experiment, side: str, question: str) -> None:
    add_answer(folder, side_config(trial, side), question, Answer(model_usd=0.0, calls=()))


def add_two_calls_without_a_price(folder: Path, trial: Experiment, side: str, question: str) -> None:
    add_answer(folder, side_config(trial, side), question, Answer(calls=(web_call(cost=None),) * 2))


Add = Callable[[Path, Experiment, str, str], None]


@pytest.mark.parametrize(
    ("setting", "add", "cost_is_known"),
    [
        pytest.param("typical", add_stopped, False, id="typical-stopped at its time limit"),
        pytest.param("typical", add_failed_without_a_trace, False, id="typical-failed without a trace"),
        pytest.param("typical", add_answered_for_nothing, False, id="typical-cost nothing"),
        pytest.param("total", add_stopped, False, id="total-stopped at its time limit"),
        pytest.param("total", add_failed_without_a_trace, False, id="total-failed without a trace"),
        pytest.param("total", add_answered_for_nothing, True, id="total-cost nothing"),
    ],
)
def test_an_answer_whose_cost_nobody_knows_leaves_cost_out_and_the_rest_decides(
    tmp_path: Path, setting: str, add: Add, cost_is_known: bool
) -> None:
    trial = experiment({"faster": BEST, "cheaper": BEST}, choose_by="total_cost_usd")

    def read(name: str, by: ChangeRule, instead: dict[tuple[str, str], Add]) -> TrialReport:
        def answers(side: str, model: str, question: str) -> Answer | None:
            if (side, question) in instead:
                return None
            return Answer(seconds=20.0 if side == "faster" else 40.0, model_usd=0.099 if side == "cheaper" else 0.10)

        folder = one_pass(tmp_path / name, trial, prompts(24), answers)
        for (side, question), add_instead in instead.items():
            add_instead(folder, trial, side, question)
        return read_trial([folder], trial, by)

    by, spoiled = rule(time_and_cost=setting, floors={"quality": -0.5}), {("faster", "q1"): add}
    report = read("one", by, spoiled)
    assert report.unpriced == ({} if cost_is_known else {"faster": 1})
    for verdict in report.verdicts:
        measures = [one.measure for one in verdict.measures]
        assert measures == ["quality", "latency_s", *(["total_cost_usd"] if cost_is_known else [])]
    assert [one.word for one in report.verdicts] == ["KEEP", "KEEP" if cost_is_known else "NOT SHOWN"]
    # By the total it counts as $0, and wins wherever it helps to choose. By the typical answer its pair is left out.
    assert chosen(report) == ({"cheaper": 5} if setting == "typical" else {"faster": 4, "cheaper": 1})

    beside = {**spoiled, (TODAY, "q2"): add, ("faster", "q3"): add_two_calls_without_a_price}
    assert read("beside", by, beside).unpriced == ({"faster": 2} if cost_is_known else {"faster": 3, TODAY: 1})

    cost_alone = rule("total_cost_usd", time_and_cost=setting, floors={"quality": -0.5})
    if cost_is_known:
        assert read("cost-alone", cost_alone, spoiled).verdicts[1].word == "KEEP"
    else:
        with pytest.raises(NoVerdict):
            read("cost-alone", cost_alone, spoiled)


def test_each_sides_three_slowest_answers_are_named_slowest_first(tmp_path: Path) -> None:
    trial = experiment({"changed": BEST}, models=(OPUS, SONNET), repeats=2)
    slow = {
        (TODAY, "q4", OPUS, 2): Answer(seconds=200.0),
        (TODAY, "q2", SONNET, 1): Answer(seconds=199.0),
        (TODAY, "q1", OPUS, 1): replace(FAILED, seconds=300.0),
        (TODAY, "q3", SONNET, 2): replace(TIMED_OUT, seconds=600.0),
        # Five equally slow ones: by question first, then by model, then by pass.
        ("changed", "q3", OPUS, 1): Answer(seconds=100.0),
        ("changed", "q2", SONNET, 1): Answer(seconds=100.0),
        ("changed", "q2", OPUS, 2): Answer(seconds=100.0),
        ("changed", "q1", SONNET, 2): Answer(seconds=100.0),
        ("changed", "q1", SONNET, 1): Answer(seconds=100.0),
    }

    def on_pass(n: int) -> Answers:
        return lambda side, model, question: slow.get((side, question, model, n), Answer(seconds=40.0))

    asked = prompts(5)
    passes = [
        one_pass(tmp_path / "pass-1", trial, asked[::-1], on_pass(1)),
        one_pass(tmp_path / "pass-2", trial, asked, on_pass(2)),
    ]
    slowest = read_trial(passes, trial, rule(floors={"quality": -0.5})).slowest
    assert list(slowest) == [TODAY, "changed"]
    assert slowest == {
        TODAY: [
            SlowAnswer(question="q3", model=SONNET, pass_number=2, seconds=600.0),
            SlowAnswer(question="q1", model=OPUS, pass_number=1, seconds=300.0),
            SlowAnswer(question="q4", model=OPUS, pass_number=2, seconds=200.0),
        ],
        "changed": [
            SlowAnswer(question="q1", model=SONNET, pass_number=1, seconds=100.0),
            SlowAnswer(question="q1", model=SONNET, pass_number=2, seconds=100.0),
            SlowAnswer(question="q2", model=OPUS, pass_number=2, seconds=100.0),
        ],
    }

    few = experiment({"changed": BEST})
    alike = one_pass(tmp_path / "few", few, prompts(2)[::-1], lambda *_: Answer(seconds=30.0))
    both = [SlowAnswer(question=question, model=SONNET, pass_number=1, seconds=30.0) for question in ("q1", "q2")]
    assert read_trial([alike], few, rule()).slowest == {TODAY: both, "changed": both}
