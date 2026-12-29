"""A trial whose model provider refuses, or whose assistant can't be started: it stops after that block, the block isn't
done, and the next call asks all of it again. A side's own failure stops nothing."""

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from tests.harness_fakes import TIMEOUT_ERROR, fake_version
from tests.test_trial_asking import kept, once, schedule, sent
from tests.trial_asking_fakes import Asker, Asking, Reply, Sides, change, numbered, planned, write_experiment
from tests.trial_command_fakes import ALL_KEYS, Start, everything_in, trial_project
from tests.trial_fakes import OPUS, SONNET, TODAY, rule
from tests.trial_run_fakes import AGAIN, Made, Paid, folder_of, headings, numbers, run_paid, words_in
from webench.agent.wire import AnswerLine
from webench.trial.plan import plan_trial

NO_CREDIT = "Credit balance is too low"

SERVED_NOBODY = [
    "is_error: Credit balance is too low",
    "is_error: CREDIT BALANCE IS TOO LOW",
    'is_error: {"type":"error","error":{"type":"billing_error","message":"Update your payment details."}}',
    "RuntimeError: HTTP 402",
    "RuntimeError: http 402 Payment Required",
    "is_error: Invalid API key · Fix external API key",
    "is_error: invalid api key",
    'is_error: {"type":"error","error":{"type":"authentication_error","message":"The header was refused."}}',
    "RuntimeError: HTTP 401",
    "is_error: API Error: 401 The header was refused.",
    "is_error: API Error: 403 This model isn't open to you.",
    "is_error: API Error: Request rejected (429) · Wait before you go on.",
    "is_error: API Error: 429 Wait before you go on.",
    "is_error: api error: 429",
    "is_error: API Error: Server is temporarily limiting requests",
    'is_error: {"type":"error","error":{"type":"rate_limit_error","message":"Wait before you go on."}}',
    "exceeded retry limit, last status: 429 Too Many Requests",
    "is_error: API Error: Repeated 529 Overloaded errors",
    'is_error: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}',
    'is_error: {"TYPE":"OVERLOADED_ERROR"}',
    "is_error: API Error: 500 Something went wrong on our side.",
    "is_error: API Error: 503 Come back later.",
    "is_error: Unable to connect to API (ECONNREFUSED)",
    "is_error: Unable to connect to API. Check your internet connection",
    "is_error: API Error: Can't reach the API server — check your internet or DNS (ENOTFOUND)",
    "stream error: Connection error.",
    "stream error: connection error",
]


@pytest.mark.parametrize("error", SERVED_NOBODY)
def test_an_answer_the_provider_refused_stops_the_trial_after_its_block(tmp_path: Path, error: str) -> None:
    """The refusal comes first, and the three other answers of the block after it."""
    plan = planned(tmp_path, 6, at_once=2)
    first, second, _ = schedule(plan)
    refused = Asking("faster", SONNET, *second[0])
    asker = Asker(Sides(lambda asking: Reply(error=error) if asking == refused else Reply(delay_s=0.02)))

    asked = asker.ask(plan)

    assert (asked.blocks, asked.done, asked.finished) == (3, 1, False)
    assert error.removeprefix("is_error: ") in (asked.stopped or "")
    events = asker.sides.taken()
    assert sent(events) == once([TODAY, "faster"], [SONNET], [*first, *second])
    assert len([one for one in events if one.kind == "answered"]) == 8
    judged = [(one.question, one.time) for one in events if one.kind == "judged"]
    assert sorted(judged) == sorted([*first, *first])


@pytest.mark.parametrize(
    "error",
    [
        "is_error: Prompt is too long",
        'is_error: API Error: 400 {"type":"error","error":{"type":"invalid_request_error","message":'
        '"prompt is too long: 204290 tokens > 200000 maximum"}}',
        'is_error: Prompt is too long · API Error: 413 {"type":"error","error":{"type":"request_too_large"}}',
        'is_error: API Error: 400 {"type":"error","error":{"type":"invalid_request_error","message":'
        '"max_tokens: 64000 > 32000"},"request_id":"req_429abc"}',
        "is_error: API Error: Claude Code is unable to respond to this request, which appears to violate our Usage "
        "Policy (https://www.anthropic.com/legal/aup).",
        "error_max_turns",
        TIMEOUT_ERROR,
        "timeout: stopped at its time limit after 500 seconds",
        "isolation: was offered WebSearch",
        "the CLI exited with exit code 1",
        "the CLI exited with exit code -9",
        "the answer is empty",
    ],
)
def test_a_sides_own_failure_is_final_and_the_trial_goes_on(tmp_path: Path, error: str) -> None:
    plan = planned(tmp_path, 4, at_once=2)
    first, _ = schedule(plan)
    failed = Asking("faster", SONNET, *first[0])
    asker = Asker(Sides(lambda asking: Reply(error=error if asking == failed else None)))

    asked = asker.ask(plan)

    assert (asked.blocks, asked.done, asked.unjudged, asked.stopped, asked.finished) == (2, 2, 0, None, True)
    events = asker.sides.taken()
    assert sent(events) == once([TODAY, "faster"], [SONNET], sum(schedule(plan), []))
    assert len([one for one in events if one.kind == "judged"]) == 7
    assert kept(plan, 1)["faster", SONNET, failed.question].error == error

    assert asker.ask(plan).finished
    assert asker.sides.taken() == []


@pytest.mark.parametrize(("questions", "repeats"), [(8, 1), (4, 2)], ids=["one pass", "the second pass"])
def test_the_whole_refused_block_is_asked_again_and_what_it_cost_still_counts(
    tmp_path: Path, questions: int, repeats: int
) -> None:
    """Four blocks of eight answers at $0.10, each judged for $0.05. In the third one five answers are refused, at
    $0.04 each, and one more fails for its side's own reasons."""
    plan = planned(tmp_path, questions, at_once=2, repeats=repeats, models=(SONNET, OPUS))
    first, second, cut, last = schedule(plan)
    everybody = [TODAY, "faster"], [SONNET, OPUS]
    refused = Reply(model_usd=0.01, error=f"is_error: {NO_CREDIT}")
    failed = {
        Asking(TODAY, OPUS, *cut[0]): refused,
        Asking("faster", SONNET, *cut[0]): refused,
        Asking("faster", OPUS, *cut[0]): refused,
        Asking(TODAY, OPUS, *cut[1]): refused,
        Asking("faster", OPUS, *cut[1]): refused,
        Asking(TODAY, SONNET, *cut[1]): Reply(error="error_max_turns"),
    }
    asker = Asker(Sides(lambda asking: failed.get(asking, Reply())))

    asked = asker.ask(plan)

    assert (asked.blocks, asked.done, asked.finished) == (4, 2, False)
    assert asked.stopped is not None
    assert NO_CREDIT in asked.stopped
    assert 5 in numbers(asked.stopped)
    assert 6 not in numbers(asked.stopped)
    assert "again" in asked.stopped
    assert asked.spent_usd == pytest.approx(2.90)  # 16 answers judged, then three answers at $0.10 and five at $0.04
    events = asker.sides.taken()
    assert sent(events) == once(*everybody, [*first, *second, *cut])
    assert len([one for one in events if one.kind == "judged"]) == 16

    asked = asker.ask(plan)

    assert (asked.done, asked.unjudged, asked.stopped, asked.finished) == (4, 0, None, True)
    assert asked.spent_usd == pytest.approx(5.30)  # and 16 more answers, judged
    again = [(question, time + 1) for question, time in cut]
    events = asker.sides.taken()
    assert sent(events) == once(*everybody, [*again, *last])
    judged = [(one.question, one.time) for one in events if one.kind == "judged"]
    assert sorted(judged) == sorted(4 * [*again, *last])
    answers = kept(plan, repeats)
    for question, time in again:
        texts = {answers[side, model, question].text for side in everybody[0] for model in everybody[1]}
        assert texts == {f"{side} {model} {question} {time}" for side in everybody[0] for model in everybody[1]}

    assert asker.ask(plan).finished
    assert asker.sides.taken() == []


# --- answers that never began ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NeverBegan(Reply):
    """The assistant's program couldn't be started, and ``error`` says why."""

    def line(self, asking: Asking) -> AnswerLine:
        assert self.error is not None
        return AnswerLine.failed(asking.question, self.error)


NO_FILES_LEFT = "OSError: [Errno 24] Too many open files: 'claude'"
EXITED = "the CLI exited with exit code 1"


@pytest.mark.parametrize(
    ("reply", "stops"),
    [
        pytest.param(NeverBegan(error=NO_FILES_LEFT), True, id="never began"),
        pytest.param(NeverBegan(error="made up: the side couldn't be set up"), True, id="never began, in other words"),
        pytest.param(NeverBegan(error=EXITED), True, id="never began, in the words of a side's own failure"),
        pytest.param(Reply(error=TIMEOUT_ERROR), False, id="timed out"),
        pytest.param(Reply(error=TIMEOUT_ERROR, model_usd=None), False, id="timed out, at a cost nobody knows"),
        pytest.param(Reply(error=EXITED), False, id="the same words after it began"),
    ],
)
def test_an_answer_that_never_began_stops_the_trial_and_one_that_began_does_not(
    tmp_path: Path, reply: Reply, stops: bool
) -> None:
    plan = planned(tmp_path, 6, at_once=2)
    first, second, third = schedule(plan)
    failed = Asking("faster", SONNET, *second[1])
    asker = Asker(Sides(lambda asking: reply if asking == failed else Reply()))
    sides = [TODAY, "faster"], [SONNET]

    asked = asker.ask(plan)

    events = asker.sides.taken()
    judged = len([one for one in events if one.kind == "judged"])
    if stops:
        assert (asked.done, asked.finished) == (1, False)
        assert (reply.error or "nothing") in (asked.stopped or "")
        assert sent(events) == once(*sides, [*first, *second])
        assert judged == 4
    else:
        assert (asked.done, asked.stopped, asked.finished) == (3, None, True)
        assert sent(events) == once(*sides, [*first, *second, *third])
        assert judged == 11

    asked = asker.ask(plan)

    assert (asked.done, asked.unjudged, asked.stopped, asked.finished) == (3, 0, None, True)
    again = [*((question, time + 1) for question, time in second), *third] if stops else []
    events = asker.sides.taken()
    assert sent(events) == once(*sides, again)
    assert len([one for one in events if one.kind == "judged"]) == 2 * len(again)


# --- the command ----------------------------------------------------------------------------------------------------

ASH = change("ash", 21, best_gain={"latency_s": -0.5})


class Refusing(Paid):
    """The assistant whose model provider refuses the questions that ``refuses`` gives words for."""

    def __init__(self, made: Callable[[Asking], Made], refuses: Callable[[Asking], str | None]) -> None:
        super().__init__(made)
        self.refuses = refuses

    def _printed(self, start: Start, asking: Asking, made: Made) -> tuple[str, ...]:
        *events, last = super()._printed(start, asking, made)
        words = self.refuses(asking)
        refused = {} if words is None else {"is_error": True, "result": words}
        return (*events, json.dumps({**json.loads(last), **refused}))


def faster(asking: Asking) -> Made:
    return Made(seconds=60.0 if asking.side == TODAY else 36.0)


def three_blocks(tmp_path: Path) -> tuple[Path, Path, list[list[str]]]:
    """A project folder, the file of its trial of twelve questions, and the questions of each block of four."""
    root = trial_project(tmp_path, numbered(12), bars=rule(swaps=12_000))
    path = write_experiment(root, changes=[ASH], at_once=4, max_usd=20.0)
    plan = plan_trial(root, path, version=fake_version)
    return root, path, [[prompt.id for prompt in block] for block in plan.blocks]


def nothing_was_read(root: Path) -> bool:
    left = {one.name for one in everything_in(root / "runs" / "try")}
    return bool(left) and not {"report.json", "change.json", "explain.md"} & left


@pytest.mark.parametrize(
    ("words", "printed"),
    [
        pytest.param(NO_CREDIT, NO_CREDIT, id="no credit"),
        pytest.param(
            f"API Error: 401 The header x-api-key: {ALL_KEYS['ANTHROPIC_API_KEY']} was refused.",
            "API Error: 401 The header x-api-key: ",
            id="the key, quoted back",
        ),
    ],
)
def test_a_paid_run_the_provider_refuses_says_so_and_the_same_command_finishes_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], words: str, printed: str
) -> None:
    """The provider refuses every question from the fourth one of the second block on."""
    root, path, (first, second, third) = three_blocks(tmp_path)

    def refuses(asking: Asking) -> str | None:
        return words if len(paid.asked) > 8 + 3 else None

    def made(asking: Asking) -> Made:
        return faster(asking) if refuses(asking) is None else Made(seconds=1.0, model_usd=0.0, ended="failed")

    paid = Refusing(made, refuses)
    ran = run_paid(paid, root, ALL_KEYS, capsys, str(path))

    assert ran.code == 2, ran.after
    assert printed in ran.after
    assert AGAIN in ran.after.lower()
    assert not words_in(ran.during + ran.after)
    assert nothing_was_read(root)
    assert sorted(one.question for one in paid.asked) == sorted(2 * [*first, *second])
    assert len(paid.judge.scored) == 8

    later = Paid(faster)
    finished = run_paid(later, root, ALL_KEYS, capsys, str(path))

    assert finished.code == 0, finished.after
    assert headings(finished.after, ["ash"])["ash"][0] == "KEEP"
    assert AGAIN not in finished.after.lower()
    assert (folder_of(root, path) / "report.json").is_file()
    assert sorted(one.question for one in later.asked) == sorted(2 * [*second, *third])
    everything = "".join([ran.before, ran.during, ran.after, finished.before, finished.during, finished.after])
    assert not [name for name, value in ALL_KEYS.items() if value in everything]


def test_a_paid_run_whose_assistant_once_could_not_be_started_is_finished_by_the_same_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, path, (first, second, third) = three_blocks(tmp_path)
    never = Asking("ash", SONNET, second[2], 1)
    breaks = OSError(24, "Too many open files", "claude")

    paid = Paid(lambda asking: replace(faster(asking), breaks=breaks if asking == never else None))
    ran = run_paid(paid, root, ALL_KEYS, capsys, str(path))

    assert ran.code == 2, ran.after
    assert "Too many open files" in ran.after
    assert AGAIN in ran.after.lower()
    assert not words_in(ran.during + ran.after)
    assert nothing_was_read(root)
    assert sorted(one.question for one in paid.asked) == sorted(2 * [*first, *second])

    paid = Paid(faster)
    ran = run_paid(paid, root, ALL_KEYS, capsys, str(path))

    assert ran.code == 0, ran.after
    assert headings(ran.after, ["ash"])["ash"][0] == "KEEP"
    assert sorted(one.question for one in paid.asked) == sorted(2 * [*second, *third])
