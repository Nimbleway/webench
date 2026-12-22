"""The lines a validation and its workers exchange, as typed records. Standard library only: both sides import it.

The parent sends one ``Job`` per line on the worker's stdin. The worker answers on its own pipe: first a ``Hello``
(what it runs), then one ``AnswerLine`` per job, in any order. Each record writes its own line (``to_line``) and the
reader parses it back (``Job.parse``, ``parse_reply``), so the field names live here and nowhere else.
"""

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from webench.agent.arms import DEFAULT_ARM, check_arm
from webench.agent.loop import Answer, Attempt, Call, Limits, Turn
from webench.agent.prompt import arm_prompt


class NotAJob(Exception):
    """A line on the worker's stdin that is no job. Carries the prompt id when the line had one."""

    def __init__(self, message: str, prompt_id: str | None = None) -> None:
        super().__init__(f"not a job: {message}")
        self.prompt_id = prompt_id


class BadReply(ValueError):
    """A JSON object from a worker that is neither a hello nor an answer: the worker and its parent disagree on the
    protocol, which no retry fixes."""


def _line(record: object) -> str:
    return json.dumps(asdict(record), ensure_ascii=False)  # type: ignore[call-overload]


@dataclass(frozen=True)
class Job:
    """One question for one model on one arm, with what that model's agent config holds it to. Every field is sent:
    the agent settings file holds the limits, so the worker keeps no defaults of its own that could drift from it.
    A line from before arms has neither ``arm`` nor ``search_fee_usd``: it is the webrouter arm, with no fee."""

    prompt_id: str
    text: str
    model: str
    budget_usd: float
    price_in_per_m: float
    price_out_per_m: float
    max_calls: int
    max_turns: int
    arm: str = DEFAULT_ARM  # checked when the job is asked (``prompt``), not when its line is read
    search_fee_usd: float = 0.0

    def prompt(self) -> str:
        """The question in its arm's prompt. UnknownArm or NoNativeSearch, naming the arm and the model, when the
        model can't answer on that arm: the job's own failure, so the worker answers it with that error."""
        return arm_prompt(check_arm(self.model, self.arm)).format(q=self.text)

    def limits(self) -> Limits:
        return Limits(
            self.budget_usd,
            self.price_in_per_m,
            self.price_out_per_m,
            self.max_calls,
            self.max_turns,
            self.search_fee_usd,
        )

    def to_line(self) -> str:
        return _line(self)

    @classmethod
    def parse(cls, line: str) -> "Job":
        """The job on a line. NotAJob when it isn't a JSON object with every job field."""
        try:
            sent = json.loads(line)
        except json.JSONDecodeError as error:
            raise NotAJob(f"the line isn't JSON ({error.msg})") from error
        if not isinstance(sent, dict):
            raise NotAJob("the line isn't a JSON object")
        try:
            return cls(**sent)
        except TypeError as error:  # a field missing or unknown: the message names it
            prompt_id = sent.get("prompt_id")
            raise NotAJob(str(error), prompt_id if isinstance(prompt_id, str) else None) from error


@dataclass(frozen=True)
class Hello:
    """The worker's first line: it is ready, with the WebRouter build it found."""

    webrouter: str
    router: str

    def to_line(self) -> str:
        return json.dumps({"hello": asdict(self)})


@dataclass(frozen=True)
class AnswerLine:
    """One question's answer: its last attempt, and the attempts before it, whose spend still counts."""

    prompt_id: str
    ok: bool
    text: str = ""
    error: str | None = None
    attempts: int = 1
    turns: list[Turn] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    discarded: list[Attempt] = field(default_factory=list)
    latency_s: float = 0.0  # the last attempt's wall clock
    latency_net_s: float = 0.0  # that, less its calls' waits on our own side

    @classmethod
    def of(cls, prompt_id: str, made: Answer) -> "AnswerLine":
        return cls(
            prompt_id,
            made.ok,
            made.text,
            made.error,
            made.attempts,
            made.turns,
            made.calls,
            made.discarded,
            made.latency_s,
            made.latency_net_s,
        )

    @classmethod
    def failed(cls, prompt_id: str, error: str) -> "AnswerLine":
        """A job that got no answer at all: a failure outside the loop, with nothing spent."""
        return cls(prompt_id, ok=False, error=error)

    def to_line(self) -> str:
        return _line(self)


def _attempt(sent: dict[str, Any]) -> Attempt:
    turns = [Turn(**turn) for turn in sent.get("turns") or []]
    calls = [Call(**call) for call in sent.get("calls") or []]
    latency_s = float(sent.get("latency_s") or 0.0)
    return Attempt(text=sent.get("text") or "", error=sent.get("error"), turns=turns, calls=calls, latency_s=latency_s)


def _answer(sent: dict[str, Any]) -> AnswerLine:
    last = _attempt(sent)
    ok = sent["ok"]
    if ok and not last.text.strip():
        raise BadReply("an ok answer has no text")
    return AnswerLine(
        prompt_id=sent["prompt_id"],
        ok=bool(ok),
        text=last.text,
        error=last.error,
        attempts=max(1, sent.get("attempts") or 1),
        turns=last.turns,
        calls=last.calls,
        discarded=[_attempt(attempt) for attempt in sent.get("discarded") or []],
        latency_s=last.latency_s,
        latency_net_s=float(sent.get("latency_net_s") or 0.0),
    )


def parse_reply(line: str | bytes) -> Hello | AnswerLine | None:
    """A worker's line. None for a line that isn't a JSON object (it is skipped); BadReply for an object that is
    neither a hello nor an answer."""
    try:
        sent = json.loads(line)
    except ValueError:
        return None
    if not isinstance(sent, dict):
        return None
    try:
        return Hello(**sent["hello"]) if "hello" in sent else _answer(sent)
    except (KeyError, TypeError) as error:
        raise BadReply(
            f"a worker line that is neither a hello nor an answer: {type(error).__name__}: {error}"
        ) from error
