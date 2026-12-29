"""``ask_trial``: every side gets a block of questions together, each block is judged before the next, the stop price
holds, and a trial that was stopped goes on where it was."""

import multiprocessing
import re
from collections import Counter
from collections.abc import Sequence
from itertools import product
from pathlib import Path
from typing import Any, Literal

import pytest

from tests.fixtures import SCORER
from tests.harness_fakes import fake_version
from tests.trial_asking_fakes import (
    FASTER,
    WAIT_S,
    Asker,
    Asking,
    Event,
    Reply,
    Sides,
    TrialJudge,
    ask_and_wait,
    change,
    planned,
    write_experiment,
)
from tests.trial_fakes import OPUS, SONNET
from webench.errors import LockHeld
from webench.models import Response, Verdict
from webench.rules import final_responses
from webench.store import RunFolder, read_jsonl
from webench.trial.plan import TrialPlan, plan_trial

OUT_OF_CREDIT = "the judge's credit is used up"
SLOWER = change("slower", 22)


def schedule(plan: TrialPlan) -> list[list[tuple[str, int]]]:
    """Every block of every pass, as its questions and how often they were asked by then."""
    passes = range(1, plan.experiment.repeats + 1)
    return [[(prompt.id, time) for prompt in block] for time in passes for block in plan.blocks]


def sent(events: Sequence[Event]) -> Counter[tuple[str, str, str, int]]:
    return Counter((one.side, one.model, one.question, one.time) for one in events if one.kind == "sent")


def once(
    sides: Sequence[str], models: Sequence[str], questions: Sequence[tuple[str, int]]
) -> Counter[tuple[str, str, str, int]]:
    """Each of ``questions`` sent once to every side and model."""
    return Counter((side, model, *question) for side, model, question in product(sides, models, questions))


def figures(text: str | None) -> set[float]:
    return {float(number) for number in re.findall(r"\d+\.\d+", text or "")}


def kept(plan: TrialPlan, number: int) -> dict[tuple[str, str, str], Response]:
    """The final answers in a pass's folder, by side, model and question."""
    configs = {name: config for planned in plan.sides for name, config in planned.configs.items()}
    finals = final_responses(read_jsonl(RunFolder(plan.folder / f"pass-{number}").responses, Response))
    by_config = [(configs[answer.vendor_config_hash], answer) for answer in finals.values()]
    return {(config.name, config.model, answer.prompt_id): answer for config, answer in by_config}


def test_every_side_and_model_answers_every_question_once_in_every_pass(tmp_path: Path) -> None:
    plan = planned(tmp_path, 5, at_once=2, repeats=2, models=(SONNET, OPUS))
    asker = Asker()
    asked = asker.ask(plan)

    assert (asked.blocks, asked.done, asked.unjudged, asked.stopped, asked.finished) == (6, 6, 0, None, True)
    assert asked.spent_usd == pytest.approx(6.0)  # 40 answers at $0.10, each judged for $0.05
    assert [(now.blocks, now.done, now.finished) for now in asker.progress] == [(6, n, n == 6) for n in range(1, 7)]
    questions = ["q1", "q2", "q3", "q4", "q5"]
    everybody = list(product(["today", "faster"], [SONNET, OPUS], questions))
    for number in (1, 2):
        answers = kept(plan, number)
        assert {key: answer.text for key, answer in answers.items()} == {
            (side, model, question): f"{side} {model} {question} {number}" for side, model, question in everybody
        }
        folder = RunFolder(plan.folder / f"pass-{number}")
        assert len(read_jsonl(folder.responses, Response)) == 20
        judged = [verdict.response_id for verdict in read_jsonl(folder.verdicts(SCORER), Verdict)]
        assert sorted(judged) == sorted(answer.response_id for answer in answers.values())


def test_no_question_is_sent_before_the_last_answer_of_the_block_before_it(tmp_path: Path) -> None:
    """No answer comes back before six questions are out, or 0.3 s have passed: a side that waited for another, or sent
    its questions one by one, would get an answer with fewer out."""
    plan = planned(tmp_path, 6, at_once=2, changes=[FASTER, SLOWER])
    sides = Sides(lambda asking: Reply(delay_s=0.1 if asking.side == "slower" else 0.0), together=6)
    assert Asker(sides).ask(plan).finished

    events = sides.of("sent", "answered")
    assert len(events) == 36
    for number, block in enumerate(schedule(plan)):
        part = events[12 * number : 12 * (number + 1)]
        assert [one.kind for one in part] == ["sent"] * 6 + ["answered"] * 6
        assert sent(part) == once(["today", "faster", "slower"], [SONNET], block)
        assert {one.side for one in part[-2:]} == {"slower"}


@pytest.mark.parametrize(
    ("changes", "models", "questions", "repeats"),
    [
        pytest.param([FASTER, SLOWER], [SONNET], 6, 1, id="three sides"),
        pytest.param([FASTER, SLOWER], [SONNET], 2, 3, id="three sides, a block a pass"),
        pytest.param([FASTER], [SONNET, OPUS], 8, 1, id="two sides with two models"),
    ],
)
def test_another_side_is_started_first_in_every_block(
    tmp_path: Path, changes: list[dict[str, object]], models: list[str], questions: int, repeats: int
) -> None:
    plan = planned(tmp_path, questions, at_once=2, changes=changes, models=models, repeats=repeats)
    sides = Sides()
    assert Asker(sides).ask(plan).finished
    configs = list(product(["today", *(one["name"] for one in changes)], models))
    first = [(one.side, one.model) for one in sides.of("sent")][:: 2 * len(configs)]
    assert len(first) == len(configs)
    assert Counter(first) == Counter(configs)


def test_a_block_is_judged_before_the_next_one_is_asked(tmp_path: Path) -> None:
    plan = planned(tmp_path, 6, at_once=2)
    sides = Sides(together=4)
    assert Asker(sides, TrialJudge(sides, takes_s=0.02)).ask(plan).finished
    events = sides.of("sent", "answered", "judged")
    assert len(events) == 36
    for number, block in enumerate(schedule(plan)):
        part = events[12 * number : 12 * (number + 1)]
        assert [one.kind for one in part] == ["sent"] * 4 + ["answered"] * 4 + ["judged"] * 4
        assert {(one.question, one.time) for one in part if one.kind == "judged"} == set(block)


KNOWN = Reply()
RETRIED = Reply(model_usd=0.03, web_usd=0.02, tried_usd=0.05)


@pytest.mark.parametrize(
    ("max_usd", "reply", "costs", "done", "spent"),
    [
        pytest.param(1.20, KNOWN, {}, 2, 1.20, id="exactly two blocks"),
        pytest.param(1.19, KNOWN, {}, 1, 0.60, id="a cent short of two"),
        pytest.param(0.60, KNOWN, {}, 1, 0.60, id="exactly one block"),
        pytest.param(0.59, KNOWN, {}, 0, 0.0, id="a cent short of one"),
        pytest.param(1.50, KNOWN, {"spent_before": 0.30}, 2, 1.50, id="spent before, exactly two"),
        pytest.param(1.49, KNOWN, {"spent_before": 0.30}, 1, 0.90, id="spent before, a cent short"),
        pytest.param(1.40, KNOWN, {"verdict_usd": 0.10}, 2, 1.60, id="dear verdicts, exactly two"),
        pytest.param(1.39, KNOWN, {"verdict_usd": 0.10}, 1, 0.80, id="dear verdicts, a cent short"),
        pytest.param(1.20, RETRIED, {}, 2, 1.20, id="second attempts, exactly two"),
        pytest.param(1.19, RETRIED, {}, 1, 0.60, id="second attempts, a cent short"),
    ],
)
def test_stops_before_a_block_that_may_end_above_the_stop_price(
    tmp_path: Path, max_usd: float, reply: Reply, costs: dict[str, Any], done: int, spent: float
) -> None:
    """Three blocks of four answers. One is expected to cost $0.60: $0.10 an answer, and $0.05 for judging it."""
    plan = planned(tmp_path, 6, at_once=2, max_usd=max_usd)
    asker = Asker(Sides(lambda asking: reply), **costs)
    asked = asker.ask(plan)
    assert (asked.blocks, asked.done, asked.unjudged, asked.finished) == (3, done, 0, False)
    assert sent(asker.sides.events) == once(["today", "faster"], [SONNET], sum(schedule(plan)[:done], []))
    assert len(asker.progress) == done
    assert asked.spent_usd == pytest.approx(spent)
    assert {spent, 0.60} <= figures(asked.stopped) or {round(spent + 0.60, 2), max_usd} <= figures(asked.stopped)


UNEVEN = [0.2, 0.5, 0.1, 0.1, 0.1]  # $0.20 on average, neither the last one nor the middle one


@pytest.mark.parametrize(
    ("max_usd", "usd", "done"),
    [
        pytest.param(2.70, [0.30] * 8, 5, id="dearer: after four answers the expected cost still counts"),
        pytest.param(3.50, [0.30] * 8, 5, id="dearer: after five it doesn't"),
        pytest.param(2.39, [*UNEVEN, 0.2, 0.2, 0.2], 5, id="uneven: a cent short of the mean"),
        pytest.param(2.40, [*UNEVEN, 0.2, 0.2, 0.2], 6, id="uneven: exactly the mean"),
        pytest.param(0.37, [0.02] * 8, 8, id="cheaper: to the end"),
    ],
)
def test_after_five_answers_a_config_is_expected_to_cost_what_they_did(
    tmp_path: Path, max_usd: float, usd: list[float], done: int
) -> None:
    """Blocks of one question, so two answers, that are expected to cost $0.10 each. ``usd`` is what an answer in each
    block does cost."""
    plan = planned(tmp_path, 8, at_once=1, max_usd=max_usd)
    cost = {block[0].id: price for block, price in zip(plan.blocks, usd, strict=True)}
    sides = Sides(lambda asking: Reply(model_usd=cost[asking.question], web_usd=0.0))
    asked = Asker(sides, judge_usd=0.0, verdict_usd=0.0).ask(plan)
    assert (asked.done, asked.finished) == (done, done == 8)
    assert len(sides.of("sent")) == 2 * done


@pytest.mark.parametrize(
    ("reply", "verdict_usd"),
    [
        pytest.param(Reply(model_usd=None), 0.05, id="the model's cost"),
        pytest.param(Reply(model_usd=0.01, web_usd=None), 0.05, id="a web call's fee"),
        pytest.param(KNOWN, None, id="a verdict's cost"),
    ],
)
def test_a_cost_nobody_knows_counts_as_the_expected_one(
    tmp_path: Path, reply: Reply, verdict_usd: float | None
) -> None:
    """A block of two answers is expected to cost $0.30, so three of five blocks fit."""
    plan = planned(tmp_path, 5, at_once=1, max_usd=0.90)
    sides = Sides(lambda asking: reply)
    asked = Asker(sides, verdict_usd=verdict_usd).ask(plan)
    assert (asked.done, asked.finished) == (3, False)
    assert len(sides.of("sent")) == 6


def test_a_trial_its_stop_price_ended_goes_on_after_the_price_is_raised(tmp_path: Path) -> None:
    plan = planned(tmp_path, 6, at_once=2, max_usd=1.19)
    root, asker = plan.folder.parents[2], Asker()
    first, second, third = schedule(plan)
    assert asker.ask(plan).done == 1
    assert sent(asker.sides.taken()) == once(["today", "faster"], [SONNET], first)

    raised = plan_trial(root, write_experiment(root, at_once=2, max_usd=1.79), version=fake_version)
    asked = asker.ask(raised)
    assert (asked.done, asked.finished) == (2, False)  # $0.60 of the first call and $0.60 now: a third may end at $1.80
    assert asked.spent_usd == pytest.approx(1.20)
    assert sent(asker.sides.taken()) == once(["today", "faster"], [SONNET], second)

    raised = plan_trial(root, write_experiment(root, at_once=2, max_usd=1.80), version=fake_version)
    assert asker.ask(raised).finished
    assert sent(asker.sides.taken()) == once(["today", "faster"], [SONNET], third)


def test_a_failed_answer_is_final(tmp_path: Path) -> None:
    plan = planned(tmp_path, 4, at_once=2)
    refused, late = plan.blocks[0][0].id, plan.blocks[1][1].id
    errors = {
        ("faster", refused): "error_max_turns",
        ("today", late): "timeout: stopped at its time limit after 600 seconds",
    }
    asker = Asker(Sides(lambda asking: Reply(error=errors.get((asking.side, asking.question)))))
    asked = asker.ask(plan)
    assert (asked.blocks, asked.done, asked.unjudged, asked.stopped, asked.finished) == (2, 2, 0, None, True)
    events = asker.sides.taken()
    assert sent(events) == once(["today", "faster"], [SONNET], sum(schedule(plan), []))
    assert len([one for one in events if one.kind == "judged"]) == 6
    assert {key[::2]: answer.error for key, answer in kept(plan, 1).items() if answer.status != "ok"} == errors

    assert asker.ask(plan).finished
    assert asker.sides.taken() == []


@pytest.mark.parametrize(("questions", "repeats"), [(8, 1), (4, 2)], ids=["one pass", "the second pass"])
@pytest.mark.parametrize("lost", ["ends", "silent"])
def test_a_block_with_a_lost_answer_is_asked_again_on_every_side(
    tmp_path: Path, lost: Literal["ends", "silent"], questions: int, repeats: int
) -> None:
    """The third of four blocks is cut short, after one side had its first answer."""
    plan = planned(tmp_path, questions, at_once=2, repeats=repeats, models=(SONNET, OPUS))
    first, second, cut, last = schedule(plan)
    never = Asking("faster", OPUS, *cut[1])
    sides = Sides(lambda asking: Reply(lost=lost if asking == never else None))
    asker = Asker(sides, answer_timeout_s=0.25)
    asked = asker.ask(plan)
    assert (asked.blocks, asked.done, asked.unjudged, asked.finished) == (4, 2, 0, False)
    assert asked.stopped
    everybody = ["today", "faster"], [SONNET, OPUS]
    assert sent(sides.taken()) == once(*everybody, [*first, *second, *cut])

    asked = asker.ask(plan)
    assert (asked.done, asked.unjudged, asked.stopped, asked.finished) == (4, 0, None, True)
    again = [(question, time + 1) for question, time in cut]
    assert sent(sides.taken()) == once(*everybody, [*again, *last])
    assert [now.done for now in asker.progress] == [1, 2, 3, 4]
    assert asked.spent_usd > 5.49  # 32 answers and their verdicts, and the seven answers of the block cut short
    answers = kept(plan, repeats)
    assert {
        (side, model, question): answers[side, model, question].text
        for side, model, (question, _) in product(*everybody, cut)
    } == {
        (side, model, question): f"{side} {model} {question} {time}"
        for side, model, (question, time) in product(*everybody, again)
    }


def out_of_credit(asker: Asker, plan: TrialPlan, block: int) -> TrialJudge:
    """The judge of ``asker``, that has no credit left for the answers of one block of the first pass."""
    judge = asker.judge = TrialJudge(asker.sides)
    names = [planned.side.name for planned in plan.sides]
    askings = [Asking(name, SONNET, prompt.id, 1) for name, prompt in product(names, plan.blocks[block])]
    judge.fatal = {asking.answer(): OUT_OF_CREDIT for asking in askings}
    return judge


def test_a_trial_with_nothing_left_to_ask_only_judges_what_has_no_verdict(tmp_path: Path) -> None:
    plan, asker = planned(tmp_path, 4, at_once=2), Asker()
    judge = out_of_credit(asker, plan, block=1)
    asked = asker.ask(plan)
    assert (asked.blocks, asked.done, asked.unjudged, asked.finished) == (2, 2, 4, False)
    asker.sides.taken()

    judge.fatal = {}
    asked = asker.ask(plan)
    assert (asked.done, asked.unjudged, asked.stopped, asked.finished) == (2, 0, None, True)
    events = asker.sides.taken()
    assert {one.kind for one in events} == {"judged"}
    assert Counter((one.side, one.question, one.time) for one in events) == Counter(
        (side, prompt.id, 1) for side, prompt in product(["today", "faster"], plan.blocks[1])
    )

    assert asker.ask(plan).finished
    assert asker.sides.taken() == []


def test_no_block_starts_after_the_judge_stopped(tmp_path: Path) -> None:
    plan, asker = planned(tmp_path, 6, at_once=2), Asker()
    first, second, third = schedule(plan)
    judge = out_of_credit(asker, plan, block=1)
    asked = asker.ask(plan)
    assert (asked.blocks, asked.done, asked.unjudged, asked.finished) == (3, 2, 4, False)
    assert OUT_OF_CREDIT in (asked.stopped or "")
    assert [now.done for now in asker.progress] == [1]
    events = asker.sides.taken()
    assert sent(events) == once(["today", "faster"], [SONNET], [*first, *second])
    assert len([one for one in events if one.kind == "answered"]) == 8

    judge.fatal = {}
    asked = asker.ask(plan)
    assert (asked.done, asked.unjudged, asked.stopped, asked.finished) == (3, 0, None, True)
    events = asker.sides.taken()
    assert sent(events) == once(["today", "faster"], [SONNET], third)
    assert len([one for one in events if one.kind == "judged"]) == 8


def test_two_processes_never_ask_the_same_trial(tmp_path: Path) -> None:
    """Tried while the other one has a question out, and between its two blocks."""
    plan = planned(tmp_path, 4, at_once=2)
    root = plan.folder.parents[2]
    asker = Asker()
    spawn = multiprocessing.get_context("spawn")
    gate = spawn.Barrier(2)
    other = spawn.Process(target=ask_and_wait, args=(root, root / "trials" / "speed-up.toml", gate))
    other.start()
    try:
        for _ in range(2):
            gate.wait(WAIT_S)
            with pytest.raises(LockHeld):
                asker.ask(plan)
            gate.wait(WAIT_S)
    except BaseException:
        gate.abort()
        raise
    finally:
        other.join(WAIT_S)
    assert other.exitcode == 0
    assert asker.sides.events == []

    asked = asker.ask(plan)
    assert (asked.done, asked.finished) == (2, True)
    assert asker.sides.events == []
