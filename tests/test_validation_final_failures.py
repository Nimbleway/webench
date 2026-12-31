"""What ``webench validate`` does with an answer that came back failed: one that failed because of what was answered
stands, and one that ended on the connection to the model is ours, so it is asked again."""

import asyncio
import itertools
import json
import re
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import T0, FakeClock
from tests.judge_fakes import FakeJudge, dims
from tests.test_validation_commands import plan_of, report_of, request, root, runtime_of
from tests.validation_fakes import FakeWorker, Workers, git
from webench.agent.loop import Attempt, Turn
from webench.agent.wire import AnswerLine, Job
from webench.api import validation as validation_api
from webench.cli import env
from webench.cli.__main__ import run as run_cli
from webench.models import AgentConfig, Response
from webench.ports import Clock
from webench.rules import final_responses
from webench.store import RunFolder, read_jsonl
from webench.validation.commands import ValidateOutcome, validate

__all__ = ["root"]

MODEL = "claude-sonnet-5-5"
BASE, CANDIDATE, ALONE = f"{MODEL}@base", f"{MODEL}@candidate", f"{MODEL}@alone"
PILOT = ("s1", "e1", "b1", "r1", "s2", "e2", "b2", "r2")  # in the order they are asked
HALF = tuple(f"{tool}{n}" for tool in "sebr" for n in range(1, 5))

TOO_LONG = "BadRequestError: prompt is too long: 210000 tokens > 200000 maximum"
TOO_LONG_AS_SENT = (
    "BadRequestError: Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': "
    "'prompt is too long: 210000 tokens > 200000 maximum'}}"
)
PAST_THE_CONTEXT = (
    "BadRequestError: Error code: 400 - {'error': {'message': 'Your input exceeds the context window of this model. "
    "Please adjust your input and try again.', 'type': 'invalid_request_error', 'param': 'input', 'code': "
    "'context_length_exceeded'}}"
)
CONNECTION = "APIConnectionError: Connection error."
RATE_LIMIT = (
    "RateLimitError: Error code: 429 - {'type': 'error', 'error': {'type': 'rate_limit_error', 'message': 'This "
    "request would exceed the rate limit for your organization of 400,000 input tokens per minute.'}}"
)
OVERLOADED = (
    "OverloadedError: Error code: 529 - {'type': 'error', 'error': {'type': 'overloaded_error', 'message': "
    "'Overloaded'}}"
)
NO_CREDIT = (
    "BadRequestError: Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'Your "
    "credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase "
    "credits.'}}"
)
NO_QUOTA = (
    "RateLimitError: Error code: 429 - {'error': {'message': 'You exceeded your current quota, please check your plan "
    "and billing details.', 'type': 'insufficient_quota', 'param': None, 'code': 'insufficient_quota'}}"
)
REFUSED_KEY = (
    "AuthenticationError: Error code: 401 - {'type': 'error', 'error': {'type': 'authentication_error', 'message': "
    "'invalid x-api-key'}}"
)
UNREADABLE_JOB = "not a job: Job.__init__() missing 1 required positional argument: 'budget_usd'"

Tries = Sequence[Attempt]
Scripts = Mapping[str, Mapping[str, Tries]]  # by agent config, then question


def a_try(*turns: tuple[float, float], error: str | None = None, text: str = "") -> Attempt:
    """One run of the loop whose model turns took those seconds and cost those dollars. With no ``text`` and no
    ``error`` it came back empty."""
    made = [Turn(seconds, 100, 10, dollars) for seconds, dollars in turns]
    return Attempt(text=text, error=error, turns=made, latency_s=sum(seconds for seconds, _ in turns))


def came_back(prompt_id: str, tries: Tries) -> AnswerLine:
    """The line the worker sends for a question the loop tried so."""
    *discarded, last = tries
    ok = last.error is None and bool(last.text.strip())
    return AnswerLine(
        prompt_id, ok, last.text, last.error, len(tries), last.turns, last.calls, discarded,
        latency_s=last.latency_s, latency_net_s=last.latency_s,
    )  # fmt: skip


class ScriptedWorker(FakeWorker):
    """Answers the questions of ``script`` with their tries, and any other in a second, for a cent."""

    def __init__(self, script: Mapping[str, Tries]) -> None:
        super().__init__()
        self.script = script

    def _answer(self, job: Job) -> None:
        if job.prompt_id not in self.script:
            return super()._answer(job)
        self.out -= 1
        self.lines.put_nowait(came_back(job.prompt_id, self.script[job.prompt_id]))


class Scripted(Workers):
    """A ``ScriptedWorker`` per agent config, each with its own script."""

    def __init__(self, scripts: Scripts | None = None) -> None:
        super().__init__()
        self.scripts = scripts or {}

    async def __call__(self, config: AgentConfig) -> FakeWorker:
        self.sessions[config.name] = ScriptedWorker(self.scripts.get(config.name, {}))
        return self.sessions[config.name]


class FailsForGood(Scripted):
    """Every agent config's answers to ``questions`` come back empty twice, or only those of ``side``'s."""

    def __init__(self, questions: Sequence[str] = ("s1",), side: str | None = None) -> None:
        super().__init__()
        self.questions, self.side = questions, side

    async def __call__(self, config: AgentConfig) -> FakeWorker:
        if self.side in (None, config.side):
            self.scripts = {**self.scripts, config.name: dict.fromkeys(self.questions, EMPTY_TWICE)}
        return await super().__call__(config)


def sent(workers: Workers) -> list[tuple[str, str]]:
    """Every (agent config, question) a worker was sent."""
    return sorted((name, job.prompt_id) for name, session in workers.sessions.items() for job in session.jobs)


def full_marks() -> FakeJudge:
    """A judge that gives every answer the best score there is: a quality of 1."""
    judge = FakeJudge()
    judge.judgements["An answer."] = dims(10, 10, 10, 10, 10)
    return judge


_days = itertools.count()


def run_stage(
    root: Path, workers: Workers, stage: str = "pilot", *, clock: Clock | None = None, **over: Any
) -> ValidateOutcome:
    """The stage on one model, a day after the run before it."""
    runtime = runtime_of(workers, full_marks(), clock=clock or FakeClock(T0 + timedelta(days=next(_days))))
    return validate(root, request(root, stage, **{"models": [MODEL], **over}), {}, runtime)


def final(outcome: ValidateOutcome, config: str, prompt_id: str) -> Response:
    """The response that counts for a question on an agent config."""
    finals = final_responses(read_jsonl(RunFolder(outcome.run_dir).responses, Response)).values()
    (found,) = [r for r in finals if (r.vendor_config, r.prompt_id) == (config, prompt_id)]
    return found


def stage_spend(outcome: ValidateOutcome) -> float:
    written = json.loads((outcome.run_dir / "stages" / outcome.stage / "outcome.json").read_text())
    return float(written["spend"]["answers_usd"])


def seconds_and_dollars(response: Response) -> list[tuple[float, float | None]]:
    return [(step.latency_s, step.cost_usd) for step in response.steps]


EMPTY_TWICE = (a_try((10.0, 0.01)), a_try((20.0, 0.02)))
CONNECTION_LOST = (a_try((3.0, 0.005), (4.0, 0.015), error=CONNECTION),)

STANDS = {  # the tries, then what the 16 questions of half took and cost on the candidate, this one among them
    "empty twice": (EMPTY_TWICE, 45.0, 0.18),
    "blank twice": ((a_try((10.0, 0.01), text=" \n"), a_try((20.0, 0.02), text="\n")), 45.0, 0.18),
    "too long": ((a_try((3.0, 0.02), (2.0, 0.0), error=TOO_LONG),), 20.0, 0.17),
    "too long, as anthropic says it": ((a_try((3.0, 0.02), (2.0, 0.0), error=TOO_LONG_AS_SENT),), 20.0, 0.17),
    "too long, as openai says it": ((a_try((3.0, 0.02), (2.0, 0.0), error=PAST_THE_CONTEXT),), 20.0, 0.17),
    "rate limited, then empty twice": ((a_try((5.0, 0.03), error=RATE_LIMIT), *EMPTY_TWICE), 50.0, 0.21),
    "overloaded, then too long": (
        (a_try((5.0, 0.03), error=OVERLOADED), a_try((3.0, 0.02), error=TOO_LONG)),
        23.0,
        0.20,
    ),
}


@pytest.mark.parametrize(("tries", "seconds", "dollars"), STANDS.values(), ids=STANDS)
def test_an_answer_that_failed_on_what_was_answered_stands_and_counts(
    root: Path, tries: Tries, seconds: float, dollars: float
) -> None:
    half = run_stage(root, Scripted({CANDIDATE: {"s1": tries}}), "half")
    stored = final(half, CANDIDATE, "s1")
    assert (stored.status, stored.text) == ("vendor_error", None)
    assert (half.answered, half.failed, half.lost, half.not_asked, half.unfinished) == (47, 1, 0, 0, False)

    for later in ("half", "full"):
        workers = Scripted()
        made = run_stage(root, workers, later)
        assert sent(workers) == []
        assert final(made, CANDIDATE, "s1") == stored
        assert (made.lost, made.unfinished) == (0, False)
        report = report_of(made)
        assert (report["pooled"]["n"], report["pooled"]["mean_diff"]) == pytest.approx((16, -0.0625))
        assert (report["time"]["pairs"], report["cost"]["pairs"]) == (16, 16)
        assert (report["time"]["base"] * 16, report["time"]["candidate"] * 16) == pytest.approx((16.0, seconds))
        assert (report["cost"]["base"] * 16, report["cost"]["candidate"] * 16) == pytest.approx((0.16, dollars))


def test_a_pilots_failed_answer_is_never_asked_again_on_its_agent_config_by_any_stage(root: Path) -> None:
    failing = Scripted({BASE: {"s1": EMPTY_TWICE}, CANDIDATE: {"e2": EMPTY_TWICE}, ALONE: {"r1": EMPTY_TWICE}})
    pilot = run_stage(root, failing)
    assert (pilot.answered, pilot.failed, pilot.lost) == (21, 3, 0)

    later = [("pilot", ()), ("half", sorted(set(HALF) - set(PILOT))), ("full", ()), ("pilot", ())]
    for stage, added in later:
        assert plan_of(root, request(root, stage, models=[MODEL])).answers_to_make == 3 * len(added)
        workers = Scripted()
        run_stage(root, workers, stage)
        assert sent(workers) == sorted((config, question) for config in (BASE, CANDIDATE, ALONE) for question in added)


def test_a_stages_failed_count_holds_the_final_failures_it_doesnt_ask_again(root: Path) -> None:
    """Half fails one question; half again and full ask nothing, and the question is still one of theirs."""
    counts = []
    for stage, scripts in (("half", {CANDIDATE: {"s1": EMPTY_TWICE}}), ("half", {}), ("full", {})):
        made = run_stage(root, Scripted(scripts), stage)
        written = json.loads((made.run_dir / "stages" / stage / "outcome.json").read_text())
        counts.append((written["failed"], written["lost"], written["not_asked"]))
    assert counts == [(1, 0, 0), (1, 0, 0), (1, 0, 0)]


def test_a_new_candidate_is_asked_the_question_the_one_before_it_failed(root: Path) -> None:
    run_stage(root, Scripted({CANDIDATE: {"s1": EMPTY_TWICE}}))
    git(root / "webrouter", "commit", "-q", "--allow-empty", "-m", "two")
    workers = Scripted()
    made = run_stage(root, workers)
    assert sent(workers) == sorted((CANDIDATE, question) for question in PILOT)
    assert (made.answered, made.failed, made.passed) == (8, 0, True)


OURS = {  # the tries, then the seconds and dollars of each step the answer that counts keeps
    "connection": (CONNECTION_LOST, [(3.0, 0.005), (4.0, 0.015)]),
    "request timeout": ((a_try((600.0, 0.0), error="APITimeoutError: Request timed out."),), [(600.0, 0.0)]),
    "rate limit through every try": (
        (
            a_try((1.0, 0.01), error=RATE_LIMIT),
            a_try((2.0, 0.02), error=RATE_LIMIT),
            a_try((3.0, 0.03), error=RATE_LIMIT),
        ),
        [(3.0, 0.03)],
    ),
    "overloaded through every try": (tuple(a_try((2.0, 0.02), error=OVERLOADED) for _ in range(3)), [(2.0, 0.02)]),
    "no credit": ((a_try((1.0, 0.0), error=NO_CREDIT),), [(1.0, 0.0)]),
    "no quota": (tuple(a_try((1.0, 0.0), error=NO_QUOTA) for _ in range(3)), [(1.0, 0.0)]),
    "refused key": ((a_try((1.0, 0.0), error=REFUSED_KEY),), [(1.0, 0.0)]),
    "unreadable job": ((a_try(error=UNREADABLE_JOB),), []),
    "empty, then connection": ((a_try((2.0, 0.02)), a_try((4.0, 0.04), error=CONNECTION)), [(4.0, 0.04)]),
}


@pytest.mark.parametrize(("tries", "steps"), OURS.values(), ids=OURS)
def test_an_answer_that_ended_on_the_connection_to_the_model_is_ours_and_only_it_is_asked_again(
    root: Path, tries: Tries, steps: list[tuple[float, float]]
) -> None:
    first = run_stage(root, Scripted({CANDIDATE: {"s1": tries}}))
    stored = final(first, CANDIDATE, "s1")
    assert (stored.status, stored.text, stored.error) == ("our_error", None, tries[-1].error)
    assert seconds_and_dollars(stored) == steps
    assert (first.answered, first.failed, first.lost, first.not_asked) == (23, 0, 1, 0)
    assert (first.unfinished, first.exit_code) == (True, 1)
    assert plan_of(root, request(root, models=[MODEL])).answers_to_make == 1

    workers = Scripted()
    again = run_stage(root, workers)
    assert sent(workers) == [(CANDIDATE, "s1")]
    assert final(again, CANDIDATE, "s1").status == "ok"
    assert (again.answered, again.lost, again.unfinished, again.exit_code) == (1, 0, False, 0)


def test_a_later_stage_asks_an_answer_of_ours_again_and_keeps_a_failed_one(root: Path) -> None:
    run_stage(root, Scripted({CANDIDATE: {"s1": EMPTY_TWICE, "e1": CONNECTION_LOST}}))
    workers = Scripted()
    run_stage(root, workers, "half")
    asked_of_candidate = [question for config, question in sent(workers) if config == CANDIDATE]
    assert asked_of_candidate == sorted({"e1", *HALF} - {*PILOT} | {"e1"})


@pytest.mark.parametrize("side", [BASE, CANDIDATE])
def test_an_answer_of_ours_leaves_its_question_out_for_that_model_only_and_its_spend_in_the_stage(
    root: Path, side: str
) -> None:
    """Two models on eight questions: 16 pairs, 15 without the one that ended on the connection."""
    made = run_stage(root, Scripted({side: {"s1": CONNECTION_LOST}}), models=None)
    report = report_of(made)
    assert [(model["model"], model["diff"]["n"]) for model in report["models"]] == [(MODEL, 7), ("gpt-6.1-sol", 8)]
    assert (report["pooled"]["n"], report["pooled"]["mean_diff"]) == pytest.approx((15, 0.0))
    for measure, each in (("cost", 0.01), ("time", 1.0)):
        change = report[measure]
        assert (change["pairs"], change["questions"]) == (15, 8)
        assert (change["base"], change["candidate"]) == pytest.approx((each, each))
    assert stage_spend(made) == pytest.approx(0.47 + 0.02)  # the 47 other answers' cents, and its two turns


def test_every_try_of_a_rate_limited_answer_is_in_the_stages_spend_before_and_after_it_is_asked_again(
    root: Path,
) -> None:
    tries, _ = OURS["rate limit through every try"]
    first = run_stage(root, Scripted({CANDIDATE: {"s1": tries}}))
    assert stage_spend(first) == pytest.approx(0.23 + 0.06)
    again = run_stage(root, Scripted({CANDIDATE: {"s1": (a_try((30.0, 0.05), text="An answer."),)}}))
    assert stage_spend(again) == pytest.approx(0.23 + 0.06 + 0.05)


# --- the answer time limit, 1800 s ------------------------------------------------------------------------------------


class Hours:
    """The time every clock tells: the real one, and the ``gone`` seconds a worker lets go by at once."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.gone = 0.0
        for name in ("monotonic", "perf_counter"):
            real = getattr(time, name)
            monkeypatch.setattr(time, name, lambda real=real: real() + self.gone)
        self.started = time.monotonic()
        self.day = T0 + timedelta(days=next(_days))

    def now(self) -> datetime:
        return self.day + timedelta(seconds=time.monotonic() - self.started)


class LateWorker(FakeWorker):
    """Never answers the questions of ``held``. ``before_s`` go by before its first answer, and ``after_s`` once every
    other of its ``questions`` is answered and the workers beside it are done."""

    def __init__(
        self, hours: Hours, beside: Mapping[str, FakeWorker], held: Sequence[str], *,
        questions: int = len(PILOT), before_s: float = 0.0, after_s: float = 0.0,
    ) -> None:  # fmt: skip
        super().__init__()
        self.hours, self.beside, self.held, self.questions = hours, beside, held, questions
        self.before_s, self.after_s = before_s, after_s
        self.sent_at: dict[str, float] = {}
        self.ending: asyncio.Task[None] | None = None

    async def send(self, job: Job) -> None:
        self.sent_at[job.prompt_id] = time.monotonic()
        self.ending = self.ending or asyncio.create_task(self._end())
        await super().send(job)

    def _answer(self, job: Job) -> None:
        if job.prompt_id in self.held:
            return
        self.hours.gone += self.before_s
        self.before_s = 0.0
        super()._answer(job)

    def _only_held_are_out(self) -> bool:
        others = [worker for worker in self.beside.values() if worker is not self]
        answered = len(self.jobs) == self.questions and self.out == len(self.held) and self.lines.empty()
        return answered and all(worker.closed for worker in others)

    async def _end(self) -> None:
        while not self._only_held_are_out():
            await asyncio.sleep(0.005)
        self.hours.gone += self.after_s
        await asyncio.sleep(0.3)
        if not self.closed:  # nobody stopped it in time: the test fails instead of waiting for good
            self.hours.gone += 86_400.0
            await asyncio.sleep(0.3)
            self.lines.put_nowait(None)


class LateCandidate(Workers):
    """The candidate's worker is a ``LateWorker``; the others answer everything."""

    def __init__(self, hours: Hours, held: Sequence[str], **times: float) -> None:
        super().__init__()
        self.hours, self.held, self.times = hours, held, times

    async def __call__(self, config: AgentConfig) -> FakeWorker:
        if config.name != CANDIDATE:
            return await super().__call__(config)
        self.late = LateWorker(self.hours, self.sessions, self.held, **self.times)  # type: ignore[arg-type]
        self.sessions[config.name] = self.late
        return self.late


def test_a_question_past_the_time_limit_is_failed_for_good_and_the_others_out_with_it_are_asked_again(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """s1 is out for 1810 s when r2, sent 20 s after it, is out for 1790 s."""
    hours = Hours(monkeypatch)
    workers = LateCandidate(hours, ("s1", "r2"), before_s=20.0, after_s=1790.0)
    first = run_stage(root, workers, clock=hours)
    assert 20 <= workers.late.sent_at["r2"] - workers.late.sent_at["s1"] < 25

    late, lost = final(first, CANDIDATE, "s1"), final(first, CANDIDATE, "r2")
    assert (late.status, late.text) == ("vendor_error", None) and late.steps
    assert sum(step.latency_s for step in late.steps) == pytest.approx(1800.0)
    assert {step.cost_usd for step in late.steps} == {None}
    assert lost.status == "our_error"
    assert (first.answered, first.failed, first.lost, first.not_asked) == (22, 1, 1, 0)
    assert (first.unfinished, first.exit_code) == (True, 1)

    rest = Scripted()
    again = run_stage(root, rest)
    assert sent(rest) == [(CANDIDATE, "r2")]
    assert (again.lost, again.unfinished) == (0, False)
    report = report_of(again)
    assert (report["pooled"]["n"], report["pooled"]["mean_diff"]) == pytest.approx((8, -0.125))
    assert (report["time"]["pairs"], report["time"]["candidate"] * 8) == pytest.approx((8, 1807.0))
    assert (report["cost"]["pairs"], report["cost"]["candidate"] * 8) == pytest.approx((8, 0.07))
    assert report["cost"]["unpriced_steps"] > 0


def test_two_questions_past_their_time_limit_at_once_are_both_failed_for_good(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hours = Hours(monkeypatch)
    first = run_stage(root, LateCandidate(hours, ("s1", "e1"), after_s=1810.0), clock=hours)
    for question in ("s1", "e1"):
        late = final(first, CANDIDATE, question)
        assert late.status == "vendor_error"
        assert sum(step.latency_s for step in late.steps) == pytest.approx(1800.0)
    assert (first.answered, first.failed, first.lost, first.not_asked) == (22, 2, 0, 0)
    assert not first.unfinished

    workers = Scripted()
    again = run_stage(root, workers)
    assert sent(workers) == []
    assert report_of(again)["time"]["candidate"] * 8 == pytest.approx(3606.0)


# --- what the command prints ------------------------------------------------------------------------------------------


def printed(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], workers: Workers
) -> tuple[int, str]:
    """The exit code and output of ``webench validate pilot`` on one model."""
    runtime = runtime_of(workers, full_marks(), clock=FakeClock(T0 + timedelta(days=next(_days))))
    monkeypatch.setattr(validation_api, "validation_runtime", lambda *_, **__: runtime)
    monkeypatch.setattr(env, "run_env", lambda root: {})
    args = ["validate", "pilot", "--suite", "fresh", "--candidate-checkout", "webrouter", "--models", MODEL]
    code = run_cli([*args, "--candidate-release", "0.2.0", "--baseline", "0.18.0"], root)
    return code, capsys.readouterr().out.replace(str(root), "")


def says_to_run_again(output: str) -> bool:
    return re.search(r"\bagain\b|\bre-?run\b|\bresume", output, re.IGNORECASE) is not None


def test_validate_counts_an_answer_of_ours_as_lost_and_never_says_to_run_again_for_a_failed_one(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    both = Scripted({CANDIDATE: {"s1": EMPTY_TWICE, "e1": CONNECTION_LOST}})
    code, output = printed(root, monkeypatch, capsys, both)
    assert code == 1 and "22 answered, 1 failed, 1 lost, 0 not asked" in output

    for left in ([(CANDIDATE, "e1")], []):
        workers = Scripted()
        code, output = printed(root, monkeypatch, capsys, workers)
        assert sent(workers) == left
        assert code == 1 and "gate (pilot): FAILED" in output and "87.5% answered" in output
        assert not says_to_run_again(output)
