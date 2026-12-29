"""What a finished trial says: each change's word, its lines beside today's, and the winner on questions that didn't
choose it. Every trial here is a made-up run folder for each pass, as a harness run leaves it."""

import random
import re
from dataclasses import replace
from pathlib import Path
from statistics import mean

import pytest

from tests.fixtures import prompt, prompts, web_call
from tests.trial_fakes import (
    FAILED,
    LOST,
    OPUS,
    SONNET,
    TIMED_OUT,
    TODAY,
    Answer,
    Answers,
    add_answer,
    experiment,
    number,
    one_pass,
    rule,
    side_config,
)
from webench.change.rule import ChangeRule
from webench.errors import NoVerdict
from webench.trial.experiment import Experiment
from webench.trial.reading import Lines, SideAnswers, TrialReport, read_trial
from webench.validation.changes import Change

RULE = rule()
BEST = {"quality": 0.5, "latency_s": -0.9, "total_cost_usd": -0.9}


def read_one(
    tmp_path: Path, trial: Experiment, answers: Answers, *, by: ChangeRule = RULE, questions: int = 12
) -> TrialReport:
    """A trial of one pass."""
    return read_trial([one_pass(tmp_path / "pass-1", trial, prompts(questions), answers)], trial, by)


def present(change: Change | None) -> Change:
    assert change is not None
    return change


def figures(lines: Lines) -> list[float]:
    """Every number of ``lines``."""
    flat = [lines.quality_today, lines.quality_changed, lines.quality.n, lines.quality.mean_diff, *lines.quality.ci95]
    for share in (present(lines.cost), present(lines.time)):
        flat += [share.questions, share.pairs, share.base, share.candidate]
        flat += [share.total.change, *share.total.ci95, share.typical.change, *share.typical.ci95]
    return flat


def test_each_change_gets_its_word_against_today_in_the_files_order(tmp_path: Path) -> None:
    trial = experiment({"slower": BEST, "alike": BEST, "faster": BEST})

    def answers(side: str, model: str, question: str) -> Answer:
        n = number(question)
        times = {TODAY: 1.0, "slower": 1.5, "faster": 0.5, "alike": 1.1 if n % 2 else 0.9}
        return Answer(seconds=20.0 * (2 + n % 4) * times[side])

    report = read_one(tmp_path, trial, answers)
    assert [(one.contrast, one.word) for one in report.verdicts] == [
        ("slower vs today", "DROP"),
        ("alike vs today", "NOT SHOWN"),
        ("faster vs today", "KEEP"),
    ]
    assert [line.name for line in report.lines] == ["slower", "alike", "faster"]
    assert present(report.lines[0].time).total.change == pytest.approx(0.5)
    assert present(report.lines[2].time).total.change == pytest.approx(-0.5)


def test_answers_pair_by_question_model_and_pass(tmp_path: Path) -> None:
    trial = experiment({"better": BEST}, models=(SONNET, OPUS), repeats=2)
    gains = {(SONNET, 1): 0.1, (SONNET, 2): 0.2, (OPUS, 1): 0.0, (OPUS, 2): 0.3}

    def on_pass(n: int) -> Answers:
        def answers(side: str, model: str, question: str) -> Answer:
            level = 0.15 + 0.05 * number(question)
            return Answer(quality=level + (gains[model, n] if side == "better" else 0.0))

        return answers

    asked = prompts(10)
    passes = [
        one_pass(tmp_path / "pass-1", trial, asked, on_pass(1)),
        one_pass(tmp_path / "pass-2", trial, asked[::-1], on_pass(2)),
    ]
    report = read_trial(passes, trial, RULE)
    (verdict,), (lines,) = report.verdicts, report.lines
    assert (verdict.questions, verdict.pairs) == (10, 40)
    assert (lines.quality.n, present(lines.cost).pairs, present(lines.time).pairs) == (40, 40, 40)
    assert (present(lines.cost).questions, present(lines.time).questions) == (10, 10)
    assert report.sides == {name: SideAnswers(answers=40, failed=0, timed_out=0) for name in (TODAY, "better")}
    assert (lines.quality_today, lines.quality_changed) == pytest.approx((0.425, 0.575))
    # Every question gained the same over its four pairs, so drawing whole questions leaves no doubt.
    assert lines.quality.mean_diff == pytest.approx(0.15)
    assert lines.quality.ci95 == pytest.approx((0.15, 0.15))


def test_the_time_of_an_answer_is_its_model_turns_with_its_web_calls_inside(tmp_path: Path) -> None:
    calls = {seconds: (web_call(cost=0.01, latency_s=seconds),) * 2 for seconds in (15.0, 12.0)}

    def answers(side: str, model: str, question: str) -> Answer:
        if side == TODAY:
            return Answer(seconds=40.0, calls=calls[15.0])
        return Answer(seconds=30.0, calls=calls[12.0])

    report = read_one(tmp_path, experiment({"faster": BEST}), answers)
    time, cost = present(report.lines[0].time), present(report.lines[0].cost)
    assert (time.base, time.candidate) == pytest.approx((40.0, 30.0))
    assert (time.total.change, time.typical.change) == pytest.approx((-0.25, -0.25))
    (latency,) = [one for one in report.verdicts[0].measures if one.measure == "latency_s"]
    assert (latency.reference_mean, latency.later_mean) == pytest.approx((40.0, 30.0))
    # The calls are still paid for.
    assert (cost.base, cost.candidate) == pytest.approx((0.12, 0.12))
    (dollars,) = [one for one in report.verdicts[0].measures if one.measure == "total_cost_usd"]
    assert (dollars.reference_mean, dollars.later_mean) == pytest.approx((0.12, 0.12))


def test_failed_and_timed_out_answers_count_0_and_are_told_apart(tmp_path: Path) -> None:
    trial = experiment({"shaky": BEST}, models=(SONNET, OPUS))
    broken = {
        ("shaky", SONNET, "q1"): FAILED,
        ("shaky", OPUS, "q2"): TIMED_OUT,
        ("shaky", SONNET, "q3"): TIMED_OUT,
        (TODAY, OPUS, "q4"): FAILED,
    }

    def answers(side: str, model: str, question: str) -> Answer:
        finished = Answer(quality=0.8, seconds=20.0 if model == SONNET else 60.0)
        return broken.get((side, model, question), finished)

    report = read_one(tmp_path, trial, answers, questions=10)
    assert report.sides == {
        TODAY: SideAnswers(answers=20, failed=1, timed_out=0),
        "shaky": SideAnswers(answers=20, failed=1, timed_out=2),
    }
    (lines,) = report.lines
    assert lines.quality.n == 20
    assert (lines.quality_today, lines.quality_changed) == pytest.approx((0.76, 0.68))
    assert lines.quality.mean_diff == pytest.approx(-0.08)
    (quality,) = [one for one in report.verdicts[0].measures if one.measure == "quality"]
    assert quality.change.mean_diff == pytest.approx(-0.08)
    # Time compares the 16 pairs both finished, each with its own model's answer.
    time = present(lines.time)
    assert time.pairs == 16
    assert time.total.change == pytest.approx(0.0)


def test_a_call_of_unknown_price_leaves_cost_out_and_the_rest_decides(tmp_path: Path) -> None:
    trial = experiment({"faster": BEST, "slower": BEST})
    unknown, known = web_call(cost=None), web_call(cost=0.01)
    stand_in = web_call(cost=0.0).model_copy(update={"flagged": True})
    broken_call = web_call(cost=0.0, error="HTTP 500").model_copy(update={"flagged": True})
    listed = web_call(cost=0.01).model_copy(update={"flagged": True})
    calls = {
        ("faster", "q1"): (unknown, known, unknown),
        ("faster", "q2"): (stand_in,),
        ("faster", "q3"): (broken_call, known),
        ("faster", "q4"): (listed,),
        (TODAY, "q5"): (known, unknown),
        (TODAY, "q6"): (web_call(cost=0.0),),
    }

    def priced(side: str, model: str, question: str) -> Answer:
        seconds = {TODAY: 40.0, "faster": 20.0, "slower": 60.0}[side]
        return Answer(seconds=seconds, model_usd=0.30 if side == "faster" else 0.10)

    def answers(side: str, model: str, question: str) -> Answer:
        made = priced(side, model, question)
        return replace(made, calls=calls.get((side, question), made.calls))

    folder = one_pass(tmp_path / "unknown", trial, prompts(12), answers)
    # A lost attempt whose question was asked again isn't a final answer.
    slower = side_config(trial, "slower")
    add_answer(folder, slower, "q1", replace(LOST, calls=(unknown,)))
    add_answer(folder, slower, "q1", priced("slower", SONNET, "q1"))
    report = read_trial([folder], trial, RULE)
    assert report.unpriced == {"faster": 3, TODAY: 1}
    assert [one.word for one in report.verdicts] == ["KEEP", "DROP"]
    for verdict in report.verdicts:
        assert [one.measure for one in verdict.measures] == ["quality", "latency_s"]

    cost_alone = rule("total_cost_usd")
    with pytest.raises(NoVerdict):
        read_trial([folder], trial, cost_alone)
    all_known = read_one(tmp_path, trial, priced, by=cost_alone)
    assert (all_known.unpriced, all_known.verdicts[0].word) == ({}, "DROP")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_change_that_wins_whichever_questions_are_left_out_keeps_its_own_lines(tmp_path: Path, seed: int) -> None:
    """``deep`` gains more on research than ``quick`` on search, over both models and passes and in no first one alone.
    It leads on any four parts as long as each part holds one question of each kind; with three research questions left
    to choose by, ``quick`` would."""
    kinds = [prompt(f"q{n}", "research" if n <= 5 else "search") for n in range(1, 11)]
    trial = experiment({"quick": BEST, "deep": BEST}, models=(SONNET, OPUS), repeats=2, choose_by="quality", seed=seed)
    deep = {(SONNET, 1): 0.1, (OPUS, 1): 0.3, (SONNET, 2): 0.3, (OPUS, 2): 0.8}
    rng = random.Random(11)

    def on_pass(n: int) -> Answers:
        def answers(side: str, model: str, question: str) -> Answer:
            if (side, model, question) == ("deep", OPUS, "q7"):
                return FAILED
            research = number(question) <= 5
            gain = {TODAY: 0.0, "deep": deep[model, n] if research else 0.0, "quick": 0.0 if research else 0.33}
            quality = 0.1 + gain[side] + rng.uniform(-0.01, 0.01)
            return Answer(quality=quality, seconds=rng.uniform(20, 60), model_usd=rng.uniform(0.05, 0.15))

        return answers

    passes = [one_pass(tmp_path / f"pass-{n}", trial, kinds, on_pass(n)) for n in (1, 2)]
    report = read_trial(passes, trial, RULE)
    assert report.winner is not None
    assert report.winner.chosen == {"deep": 5}
    assert report.winner.lines.name == "winner"
    assert report.lines[1].quality.n == 40
    assert figures(report.winner.lines) == pytest.approx(figures(report.lines[1]))

    alone = experiment({"deep": BEST}, models=(SONNET, OPUS))
    assert read_one(tmp_path / "alone", alone, on_pass(1)).winner is None


def test_the_best_of_six_equal_changes_gains_nothing_on_questions_that_did_not_choose_it(tmp_path: Path) -> None:
    names = [f"equal-{n}" for n in range(6)]
    trial = experiment(dict.fromkeys(names, BEST))
    quick = rule("quality", alpha=0.4, swaps=1_500, floor_chance=0.4, resamples=250)
    rng = random.Random(5)

    def answers(side: str, model: str, question: str) -> Answer:
        return Answer(quality=0.5 if side == TODAY else min(1.0, max(0.0, rng.gauss(0.5, 0.1))))

    best, winners = [], []
    for n in range(40):
        report = read_one(tmp_path / f"trial-{n}", trial, answers, by=quick, questions=10)
        assert report.winner is not None and sum(report.winner.chosen.values()) == 5
        best.append(max(line.quality.mean_diff for line in report.lines))
        winners.append(report.winner.lines.quality.mean_diff)
    assert mean(best) > 0.03
    assert abs(mean(winners)) < 0.02


@pytest.mark.parametrize(
    ("choose_by", "measures", "wins"),
    [
        ("quality", ("latency_s", "quality", "total_cost_usd"), "better"),
        ("latency_s", ("quality", "latency_s", "total_cost_usd"), "faster"),
        ("total_cost_usd", ("quality", "latency_s", "total_cost_usd"), "cheaper"),
        (None, ("quality", "latency_s", "total_cost_usd"), "better"),
        (None, ("latency_s", "quality", "total_cost_usd"), "faster"),
    ],
)
def test_the_measure_to_choose_by_decides_which_change_wins(
    tmp_path: Path, choose_by: str | None, measures: tuple[str, ...], wins: str
) -> None:
    trial = experiment({"cheaper": BEST, "faster": BEST, "better": BEST}, choose_by=choose_by)

    def answers(side: str, model: str, question: str) -> Answer:
        return Answer(
            quality=0.7 if side == "better" else 0.5,
            seconds=20.0 if side == "faster" else 40.0,
            model_usd=0.04 if side == "cheaper" else 0.10,
        )

    report = read_one(tmp_path, trial, answers, by=rule(*measures))
    assert report.winner is not None
    assert report.winner.chosen == {wins: 5}
    (its_own,) = [line for line in report.lines if line.name == wins]
    assert figures(report.winner.lines) == pytest.approx(figures(its_own))


@pytest.mark.parametrize(
    ("measure", "named", "giant", "beyond", "within"),
    [
        # What ``bold`` gains, give or take: 0.10 of quality, half the time and 30% of the cost.
        ("quality", "quality", False, 0.05, (0.10, 0.4)),
        ("latency_s", "latency|time", False, -0.4, (-0.5, -0.8)),
        ("total_cost_usd", "cost", False, -0.1, (-0.3, -0.8)),
        # One question takes a hundred times as long and gains 5%: that is most of the total, whatever is typical.
        ("latency_s", "latency|time", True, -0.01, (-0.3,)),
    ],
)
def test_a_gain_wholly_beyond_the_best_possible_one_is_named(
    tmp_path: Path, measure: str, named: str, giant: bool, beyond: float, within: tuple[float, ...]
) -> None:
    def answers(side: str, model: str, question: str) -> Answer:
        is_giant = giant and question == "q12"
        seconds = 4000.0 if is_giant else 40.0
        if side != "bold":
            return Answer(quality=0.5, seconds=seconds)
        off = 0.02 if number(question) % 2 else -0.02
        return Answer(
            quality=0.6 + off,
            seconds=seconds * (0.95 if is_giant else 0.5 + off),
            model_usd=0.10 * (0.7 + off),
            calls=(web_call(cost=0.01 * (0.7 + off)),),
        )

    def said(best_gain: float) -> list[str]:
        gain = {measure: best_gain}
        return read_one(tmp_path / f"{best_gain}", experiment({"plain": gain, "bold": gain}), answers).too_good

    (sentence,) = said(beyond)
    assert "bold" in sentence and "plain" not in sentence
    assert re.search(named, sentence, re.IGNORECASE)
    for possible in within:
        assert said(possible) == []


ANSWERED = Answer(quality=0.7)


@pytest.mark.parametrize(
    ("spoiled", "sides", "questions"),
    [
        pytest.param(None, ("second",), ("q1", "q4", "q9"), id="one side has no answer"),
        pytest.param(None, (TODAY,), ("q1", "q4", "q9"), id="today has no answer"),
        pytest.param(LOST, ("second",), ("q1", "q4", "q9"), id="lost"),
        pytest.param(LOST, (TODAY, "first", "second"), ("q4",), id="lost on every side"),
        pytest.param(Answer(quality=None, status="pending"), (TODAY, "first", "second"), ("q4",), id="pending"),
        pytest.param(Answer(quality=None), ("first",), ("q1", "q4", "q9"), id="not judged"),
    ],
)
def test_answers_missing_lost_or_not_judged_leave_no_verdict_until_they_are_mended(
    tmp_path: Path, spoiled: Answer | None, sides: tuple[str, ...], questions: tuple[str, ...]
) -> None:
    trial = experiment({"first": BEST, "second": BEST})

    def answers(side: str, model: str, question: str) -> Answer | None:
        return spoiled if side in sides and question in questions else ANSWERED

    folder = one_pass(tmp_path / "pass-1", trial, prompts(12), answers)
    with pytest.raises(NoVerdict) as refused:
        read_trial([folder], trial, RULE)
    assert re.search(r"\b3\b", str(refused.value).replace(str(tmp_path), ""))
    for side in sides:
        for question in questions:
            add_answer(folder, side_config(trial, side), question, ANSWERED)
    assert [one.pairs for one in read_trial([folder], trial, RULE).verdicts] == [12, 12]


def test_reading_leaves_the_folders_as_they_were(tmp_path: Path) -> None:
    trial = experiment({"first": BEST, "second": BEST}, repeats=2)
    passes = [one_pass(tmp_path / f"pass-{n}", trial, prompts(12), lambda *_: ANSWERED) for n in (1, 2)]

    def held() -> dict[Path, bytes | None]:
        return {path: path.read_bytes() if path.is_file() else None for path in sorted(tmp_path.rglob("*"))}

    before = held()
    assert passes[0] / "responses.jsonl" in before
    first = read_trial(passes, trial, RULE)
    assert held() == before
    assert read_trial(passes, trial, RULE) == first
