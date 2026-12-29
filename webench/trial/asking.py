"""Asking a trial's questions: every side gets the same block of questions at the same moment, each block is judged
right after, and a block that was cut short is asked again on every side."""

import asyncio
import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from webench.harness.answer import provider_served_nobody
from webench.harness.environment import PROXY_REQUIREMENTS
from webench.models import AgentConfig, Prompt, Record, Response, Verdict
from webench.ports import Clock
from webench.rules import Unjudged, final_responses, unjudged
from webench.scoring.protocol import Scorer
from webench.spend import SpendMeter
from webench.stats import TOLERANCE
from webench.store import FileLock, RunFolder, append_jsonl, read_jsonl
from webench.trial.look import Look, first_look
from webench.trial.plan import TRIAL_FILE, TrialPlan, begin_trial
from webench.trial.spending import Spending, trial_spending
from webench.trial.together import together
from webench.validation.judging import score_owned
from webench.validation.manifest import open_validation
from webench.validation.run import StartWorker, run_validation

TRY_OWNER = "webench try"  # holds trial.json, and with it the whole trial
BLOCKS_FILE = "blocks.jsonl"


@dataclass(frozen=True)
class Ports:
    """What touches the outside. ``start`` has one entry for each side, by name: whatever answers questions as a
    ``WorkerSession`` can be a side."""

    start: Mapping[str, StartWorker]
    scorer: Scorer
    clock: Clock
    redact: Callable[[str], str]
    versions: dict[str, str]
    suite_prompts: Sequence[Prompt]
    answer_timeout_s: float  # longer than a side needs to stop an answer itself: past it, the answer is lost
    # called after each block that ended, and when an earlier call ended right before the look
    progress: Callable[["Asked"], None]


class AnswerCosts(Record):
    """What an answer is expected to cost until a config has given enough of its own."""

    per_answer_usd: dict[str, float]  # by config hash
    judge_usd: float  # judging one answer
    judge_web_usd: float = 0.0  # of ``judge_usd``, what a verdict's own cost doesn't hold
    spent_before: float = 0.0  # already spent on this trial outside its answers, such as checking the providers


class Asked(Record):
    blocks: int
    done: int
    unjudged: int
    spent_usd: float
    stopped: str | None
    # what the first questions said, until the next block ended. When the trial doesn't go on, it is ``finished``
    look: Look | None = None

    @property
    def finished(self) -> bool:
        is_over = self.done == self.blocks or (self.look is not None and not self.look.goes_on)
        return is_over and not self.unjudged


class EndedBlock(Record):
    """A line of ``blocks.jsonl``, written once every answer of the block is in and none has to be asked again: a block
    without one doesn't count."""

    schema_version: Literal[1] = 1
    pass_number: int
    questions: tuple[str, ...]


@dataclass(frozen=True)
class _Block:
    pass_number: int
    prompts: tuple[Prompt, ...]


@dataclass
class _Trial:
    """A trial while it is being asked. Its blocks are asked in the order of ``schedule``, so the first ``done`` of
    them are the ones that ended."""

    plan: TrialPlan
    ports: Ports
    costs: AnswerCosts
    passes: dict[int, RunFolder]
    configs: dict[str, AgentConfig]
    schedule: list[_Block]
    done: int
    look: Look | None = None

    def carry_out(self) -> Asked:
        stopped = self._judge_the_rest() or self._look_at_first()
        if self.look is not None:
            self.ports.progress(self._asked(None))
        while stopped is None and self.done < len(self.schedule) and (self.look is None or self.look.goes_on):
            block = self.schedule[self.done]
            stopped = (
                self._too_dear(block)
                or self._ask(block)
                or self._judge(block.pass_number, block.prompts)
                or self._look_at_first()
            )
            if stopped is None:
                self.ports.progress(self._asked(None))
        return self._asked(stopped or self._without_verdict())

    def _asked(self, stopped: str | None) -> Asked:
        return Asked(
            blocks=len(self.schedule),
            done=self.done,
            unjudged=self._unjudged_count(),
            spent_usd=self._spending().spent_usd,
            stopped=stopped,
            look=self.look,
        )

    def _look_at_first(self) -> str | None:
        """Why the look can't be taken; None when it was, and when the first set didn't just end."""
        plan, self.look = self.plan, None
        if not plan.first_blocks or self.done != plan.first_blocks * len(self.passes):
            return None
        if (why := self._without_verdict()) is not None:
            return why
        self.look = first_look(
            [folder.root for folder in self.passes.values()],
            plan.experiment,
            plan.rule,
            plan.first_questions,
            scorer_version=self.ports.scorer.scorer_version,
        )
        return None

    def _ask(self, block: _Block) -> str | None:
        """Why the block has to be asked again; None when it ended."""
        configs, first = list(self.configs.items()), self.done % len(self.configs)
        tally = asyncio.run(
            run_validation(
                self.passes[block.pass_number],
                block.prompts,
                dict(configs[first:] + configs[:first]),
                start=together(self.ports.start, len(configs)),
                meter=SpendMeter(None),
                clock=self.ports.clock,
                redact=self.ports.redact,
                window=len(block.prompts),
                answer_timeout_s=self.ports.answer_timeout_s,
                redo=lambda _: True,  # a block cut short is asked again whole, also what it has an answer to
            )
        )
        if missing := len(block.prompts) * len(configs) - tally.answered - tally.failed:
            why = tally.stopped or f"a session ended, or was silent for {self.ports.answer_timeout_s:g} s"
            return f"{missing} answers of block {self.done + 1} never came ({why}); the next run asks all of it again"
        if (unserved := self._unserved(block)) is not None:
            return f"{unserved}; the next run asks all of it again"
        ended = EndedBlock(pass_number=block.pass_number, questions=tuple(prompt.id for prompt in block.prompts))
        append_jsonl(self.plan.folder / BLOCKS_FILE, ended)
        self.done += 1
        return None

    def _unserved(self, block: _Block) -> str | None:
        """Why answers of the block don't count: the model's provider served nobody, or they never began. None when all
        of them count."""
        finals = final_responses(read_jsonl(self.passes[block.pass_number].responses, Response))
        answers = [finals[prompt.id, config_hash] for prompt in block.prompts for config_hash in self.configs]
        refused = [one.error for one in answers if one.error and one.steps and provider_served_nobody(one.error)]
        if refused:
            return (
                f"{len(refused)} answers of block {self.done + 1} failed because the model's provider refused or "
                f"couldn't be reached ({refused[0]})"
            )
        never_began = [one.error for one in answers if one.error and not one.steps]
        if never_began:
            return f"{len(never_began)} answers of block {self.done + 1} never began ({never_began[0]})"
        return None

    def _judge(self, pass_number: int, prompts: Sequence[Prompt]) -> str | None:
        """Why the judge stopped; None when it tried every answer to ``prompts`` that has no verdict."""
        folder, ports = self.passes[pass_number], self.ports
        summary = score_owned(folder, prompts, self.configs, ports.scorer, ports.clock)
        return None if summary.stopped is None else f"the judge stopped: {summary.stopped}"

    def _judge_the_rest(self) -> str | None:
        """Judges the answers that an earlier call left without a verdict."""
        for number, left in self._unjudged().items():
            if left.response_ids and (stopped := self._judge(number, self._ended(number))) is not None:
                return stopped
        return None

    def _ended(self, pass_number: int) -> list[Prompt]:
        """The questions of the pass's blocks that ended."""
        ended = self.schedule[: self.done]
        return [prompt for block in ended if block.pass_number == pass_number for prompt in block.prompts]

    def _unjudged(self) -> dict[int, Unjudged]:
        """By pass, the answers of ended blocks that worked and have no verdict."""
        version, found = self.ports.scorer.scorer_version, {}
        for number, folder in self.passes.items():
            finals = final_responses(read_jsonl(folder.responses, Response))
            ended = {prompt.id for prompt in self._ended(number)}
            worked = {one.response_id for one in finals.values() if one.status == "ok" and one.prompt_id in ended}
            found[number] = unjudged(read_jsonl(folder.verdicts(version), Verdict), finals, version, worked)
        return found

    def _unjudged_count(self) -> int:
        return sum(len(left.response_ids) for left in self._unjudged().values())

    def _without_verdict(self) -> str | None:
        """Why the answers so far can't be read; None when each has a verdict."""
        left = [one for one in self._unjudged().values() if one.response_ids]
        if not left:
            return None
        first_error = next((one.first_error for one in left if one.first_error), "the judge gave no reason")
        count = sum(len(one.response_ids) for one in left)
        return f"{count} answers have no verdict ({first_error}); the next run judges them again"

    def _spending(self) -> Spending:
        costs = self.costs
        spending = trial_spending(
            list(self.passes.values()),
            {prompt.id for prompt in self.plan.prompts},
            {config_hash: costs.per_answer_usd[config_hash] for config_hash in self.configs},
            costs.judge_usd,
            costs.judge_web_usd,
        )
        return spending.model_copy(update={"spent_usd": costs.spent_before + spending.spent_usd})

    def _too_dear(self, block: _Block) -> str | None:
        """Why the block isn't started: the trial could end above its stop price. None when it can't."""
        spending, judge_usd, max_usd = self._spending(), self.costs.judge_usd, self.plan.experiment.max_usd
        spent = spending.spent_usd + self._unjudged_count() * judge_usd
        expected = len(block.prompts) * sum(usd + judge_usd for usd in spending.per_answer_usd.values())
        if spent + expected <= max_usd + TOLERANCE:
            return None
        return (
            f"${spent:.2f} is spent and the next block may cost ${expected:.2f}, judging included: together more than "
            f"max_usd, ${max_usd:.2f}. Raise it to go on"
        )


def ask_trial(plan: TrialPlan, ports: Ports, costs: AnswerCosts) -> Asked:
    """Asks what isn't asked yet, block by block, until the end or the stop price. LockHeld while another process asks
    the same trial."""
    # Model by model, so that a block which starts with the next config starts with another side.
    by_model = zip(*(planned.configs.items() for planned in plan.sides), strict=True)
    configs = dict(itertools.chain.from_iterable(by_model))
    numbers = range(1, plan.experiment.repeats + 1)
    with FileLock(plan.folder / TRIAL_FILE, owner=TRY_OWNER, clock=ports.clock):
        begin_trial(plan)
        a_config = next(iter(configs.values()))  # all of them have the same prompt and loop
        passes = {
            number: open_validation(
                plan.folder / f"pass-{number}",
                plan.suite,
                prompts=ports.suite_prompts,
                configs=list(configs.values()),
                requirements=PROXY_REQUIREMENTS,
                versions=ports.versions,
                clock=ports.clock,
                prompt_sha256=a_config.prompt_sha256,
                loop=a_config.loop,
            )
            for number in numbers
        }
        trial = _Trial(
            plan=plan,
            ports=ports,
            costs=costs,
            passes=passes,
            configs=configs,
            schedule=[
                _Block(number, block)
                for of_set in (plan.blocks[: plan.first_blocks], plan.blocks[plan.first_blocks :])
                for number in numbers
                for block in of_set
            ],
            done=len(read_jsonl(plan.folder / BLOCKS_FILE, EndedBlock)),
        )
        return trial.carry_out()
