"""Fakes and builders for planning and asking a trial: a project folder with its experiment and rule, sides that answer
as told, a judge, and one record of what happened in which order."""

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal

from tests.fixtures import FakeClock
from tests.harness_fakes import ROOT, fake_version, make_root
from tests.judge_fakes import FakeJudge, scorer
from tests.trial_fakes import experiment, rule
from tests.validation_fakes import FakeWorker
from webench.agent.loop import Attempt, Call, Turn
from webench.agent.wire import AnswerLine, Hello, Job
from webench.change.rule import ChangeRule
from webench.models import AgentConfig, Prompt
from webench.scoring.judge_shapes import EvidenceLike, JudgeInput, Judgement
from webench.store import read_jsonl
from webench.trial.asking import AnswerCosts, Asked, Ports, ask_trial
from webench.trial.experiment import Experiment
from webench.trial.plan import TrialPlan, plan_trial
from webench.validation.run import StartWorker

GAIN = {"latency_s": -0.1}
PATIENCE_S = 0.3
WAIT_S = 10.0

# --- a project folder -----------------------------------------------------------------------------------------------


def rows(*ids: str, tool: str = "search", split: str = "test") -> list[dict[str, str]]:
    return [{"id": name, "tool": tool, "query": f"What is {name}?", "split": split} for name in ids]


def numbered(count: int) -> list[dict[str, str]]:
    """``q1..q<count>``, after a question of the pick split that no trial may ask."""
    return [*rows("picked", split="pick"), *rows(*(f"q{n}" for n in range(1, count + 1)))]


def change(name: str, minor: int, **fields: Any) -> dict[str, Any]:
    """A change on WebRouter ``0.<minor>.0``; today's version is on ``0.20.0``."""
    build = {"name": name, "webrouter": f"webrouter[all]==0.{minor}.0", "release": f"0.{minor}.0"}
    return {**build, "best_gain": GAIN, "best_gain_source": "made up", **fields}


FASTER = change("faster", 21)


def _toml(value: Any) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{key} = {_toml(item)}" for key, item in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(_toml(item) for item in value) + "]"
    return json.dumps(value)


def _write(path: Path, fields: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{key} = {_toml(value)}\n" for key, value in fields.items()))
    return path


def write_rule(path: Path, bars: ChangeRule) -> Path:
    return _write(path, bars.model_dump(mode="json"))


def write_experiment(root: Path, *, changes: Sequence[Mapping[str, Any]] = (FASTER,), **fields: Any) -> Path:
    """The experiment file of ``tests.trial_fakes.experiment``, with ``changes``."""
    plain = experiment({"faster": GAIN}, **fields).model_dump()
    asked = Experiment.model_validate({**plain, "changes": tuple(changes)})
    return _write(root / "trials" / "speed-up.toml", asked.model_dump(mode="json", exclude_none=True))


def project(tmp_path: Path, questions: Sequence[dict[str, str]], bars: ChangeRule | None = None) -> Path:
    """A project folder with the settings files, the suite ``fresh`` of ``questions``, and the rule."""
    root = make_root(tmp_path, list(questions))
    write_rule(root / "change_rule.toml", bars or rule())
    return root


def planned(tmp_path: Path, questions: int, **fields: Any) -> TrialPlan:
    root = project(tmp_path, numbered(questions))
    return plan_trial(root, write_experiment(root, **fields), version=fake_version)


# --- sides that answer as told --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Asking:
    """One question as one side and model gets it, for the ``time``-th time."""

    side: str
    model: str
    question: str
    time: int

    def answer(self) -> str:
        return f"{self.side} {self.model} {self.question} {self.time}"


@dataclass(frozen=True)
class Reply:
    """What becomes of a question. None is a cost nobody knows; ``tried_usd`` an attempt thrown away before this one."""

    model_usd: float | None = 0.07
    web_usd: float | None = 0.03
    tried_usd: float | None = None
    delay_s: float = 0.0
    error: str | None = None  # the answer failed
    lost: Literal["ends", "silent"] | None = None  # the session ends instead of answering, or says nothing

    def line(self, asking: Asking) -> AnswerLine:
        tried = [] if self.tried_usd is None else [_attempt(self.tried_usd)]
        return AnswerLine(
            asking.question,
            ok=self.error is None,
            text=asking.answer() if self.error is None else "",
            error=self.error,
            attempts=1 + len(tried),
            turns=[Turn(1.0, 100, 10, self.model_usd)],
            calls=[Call("find it", method="search", served_by="exa", router="data-driven", fee_usd=self.web_usd)],
            discarded=tried,
            latency_s=2.0,
        )


def _attempt(usd: float) -> Attempt:
    return Attempt(error="RuntimeError: HTTP 429", turns=[Turn(1.0, 100, 10, usd)])


@dataclass(frozen=True)
class Event:
    kind: Literal["started", "sent", "answered", "judged"]
    side: str
    model: str
    question: str = ""
    time: int = 0


class Sides:
    """Every side's sessions. ``reply`` says what becomes of a question. No answer comes back before ``together``
    questions are out, or, when they never are, before ``PATIENCE_S``."""

    def __init__(self, reply: Callable[[Asking], Reply] = lambda asking: Reply(), *, together: int = 1) -> None:
        self.reply = reply
        self.together = together
        self.events: list[Event] = []  # in the order they happened
        self.askings: dict[str, Asking] = {}  # by the answer's text
        self.held: list[Callable[[], object]] = []
        self.patience: asyncio.TimerHandle | None = None

    def start(self, name: str) -> StartWorker:
        async def session(config: AgentConfig) -> "TrialWorker":
            self.events.append(Event("started", name, config.model))
            return TrialWorker(self, name, config.model)

        return session

    def asked(self, name: str, model: str, question: str) -> Asking:
        before = [
            one for one in self.askings.values() if (one.side, one.model, one.question) == (name, model, question)
        ]
        asking = Asking(name, model, question, 1 + len(before))
        self.askings[asking.answer()] = asking
        self.record("sent", asking)
        return asking

    def record(self, kind: Literal["sent", "answered", "judged"], asking: Asking) -> None:
        self.events.append(Event(kind, asking.side, asking.model, asking.question, asking.time))

    def hold(self, answer: Callable[[], object]) -> None:
        self.held.append(answer)
        if len(self.held) >= self.together:
            self.let_go()
        elif self.patience is None:
            self.patience = asyncio.get_running_loop().call_later(PATIENCE_S, self.let_go)

    def let_go(self) -> None:
        if self.patience is not None:
            self.patience.cancel()
        held, self.held, self.patience = self.held, [], None
        for answer in held:
            answer()

    def of(self, *kinds: str) -> list[Event]:
        return [event for event in self.events if event.kind in kinds]

    def taken(self) -> list[Event]:
        """What happened since the last time this was asked."""
        events = self.events.copy()
        self.events.clear()
        return events


class TrialWorker(FakeWorker):
    """One side's session with one model: ``sides`` says how it answers, and keeps the record."""

    def __init__(self, sides: Sides, name: str, model: str) -> None:
        super().__init__()
        self.sides, self.name, self.model = sides, name, model
        self.ended = False

    async def send(self, job: Job) -> None:
        self.jobs.append(job)
        asking = self.sides.asked(self.name, self.model, job.prompt_id)
        reply = self.sides.reply(asking)
        later = asyncio.get_running_loop().call_later
        self.sides.hold(partial(later, reply.delay_s, self._reply, asking, reply))

    def _reply(self, asking: Asking, reply: Reply) -> None:
        if reply.lost == "ends":
            self.ended = True
            self.lines.put_nowait(None)
        if reply.lost is None and not self.ended:
            self.sides.record("answered", asking)
            self.lines.put_nowait(reply.line(asking))

    async def receive(self) -> Hello | AnswerLine | None:
        line = await super().receive()
        if line is None:
            self.lines.put_nowait(None)  # a session that ended stays ended
        return line


class TrialJudge(FakeJudge):
    """Adds each verdict to the record of ``sides``, ``takes_s`` after it was asked for."""

    def __init__(self, sides: Sides, takes_s: float = 0.0) -> None:
        super().__init__()
        self.sides, self.takes_s = sides, takes_s

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        time.sleep(self.takes_s)
        made = super().score(item, evidence)
        self.sides.record("judged", self.sides.askings[item.answer])
        return made


# --- asking ---------------------------------------------------------------------------------------------------------


@dataclass
class Asker:
    """Asks a trial with ``sides`` and ``judge``. An answer is expected to cost $0.10 and its verdict ``judge_usd``;
    ``verdict_usd`` is what a verdict does cost (None: nobody knows)."""

    sides: Sides = field(default_factory=Sides)
    judge: TrialJudge | None = None
    judge_usd: float = 0.05
    verdict_usd: float | None = 0.05
    spent_before: float = 0.0
    answer_timeout_s: float = 5.0
    on_progress: Callable[[Asked], None] = lambda asked: None
    progress: list[Asked] = field(default_factory=list)

    def ask(self, plan: TrialPlan) -> Asked:
        return ask_trial(plan, self._ports(plan), self._costs(plan))

    def _ports(self, plan: TrialPlan) -> Ports:
        return Ports(
            start={planned.side.name: self.sides.start(planned.side.name) for planned in plan.sides},
            scorer=scorer(self.judge or TrialJudge(self.sides), price=self._price),
            clock=FakeClock(),
            redact=lambda text: text,
            versions={"webench": "0.1.0"},
            suite_prompts=read_jsonl(plan.folder.parents[2] / "data_sets" / "fresh" / "questions.jsonl", Prompt),
            answer_timeout_s=self.answer_timeout_s,
            progress=self._told,
        )

    def _costs(self, plan: TrialPlan) -> AnswerCosts:
        hashes = [config_hash for planned in plan.sides for config_hash in planned.configs]
        return AnswerCosts(
            per_answer_usd=dict.fromkeys(hashes, 0.10), judge_usd=self.judge_usd, spent_before=self.spent_before
        )

    def _price(self, model: str, *tokens: int) -> float | None:
        return self.verdict_usd if model == "valar:judge" else 0.0

    def _told(self, asked: Asked) -> None:
        self.progress.append(asked)
        self.on_progress(asked)


# --- another process ------------------------------------------------------------------------------------------------


def ask_and_wait(root: Path, path: Path, gate: threading.Barrier) -> None:
    """Asks a trial of two blocks in a process of its own. It waits at ``gate``, and once more to go on, with the first
    question out, and again after the first block."""

    def wait() -> None:
        gate.wait(WAIT_S)
        gate.wait(WAIT_S)

    def reply(asking: Asking) -> Reply:
        if len(sides.of("sent")) == 1:
            wait()
        return Reply()

    sides = Sides(reply)
    try:
        plan = plan_trial(root, path, version=fake_version)
        Asker(sides, on_progress=lambda asked: wait() if asked.done == 1 else None).ask(plan)
    finally:
        gate.abort()  # nobody waits for a process that is done


PRINT_BLOCKS = """
import json, sys
from pathlib import Path
from tests.harness_fakes import fake_version
from webench.trial.plan import plan_trial
plan = plan_trial(Path(sys.argv[1]), Path(sys.argv[2]), version=fake_version)
print(json.dumps([[prompt.id for prompt in block] for block in plan.blocks]))
"""


def blocks_elsewhere(root: Path, path: Path, hash_seed: int) -> list[list[str]]:
    """The blocks another process plans. Python orders a set of words by its hash seed, another one in each process."""
    command = [sys.executable, "-c", PRINT_BLOCKS, str(root), str(path)]
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed)}
    done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=True, timeout=60)
    blocks: list[list[str]] = json.loads(done.stdout)
    return blocks
