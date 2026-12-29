"""Builders the ``webench try`` tests share: an experiment, a rule, made-up answers of two or more sides whose spread is
known, and a trial's run folders, one for each pass."""

import itertools
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tests.fixtures import FakeClock, agent_config, agent_response, model_turn, prompt, verdict, web_call
from tests.harness_fakes import TIMEOUT_ERROR, add_verdict, store
from tests.validation_fakes import data_sets
from webench.change.rule import ChangeRule
from webench.explain.models import ExplainAnswer, ExplainInput, ExplainManifest
from webench.models import AgentConfig, HarnessSetup, Prompt, ResponseStatus, Step
from webench.trial.experiment import Experiment
from webench.validation.manifest import open_validation

TODAY = "today"
SONNET, OPUS = "claude-sonnet-5-5", "claude-opus-5-5"
MEASURES = ("quality", "latency_s", "total_cost_usd")


def experiment(changes: Mapping[str, Mapping[str, float]], **fields: Any) -> Experiment:
    """Today's version and ``changes`` (name -> best gain), each on a build of its own."""
    builds = [
        {"name": name, "webrouter": f"webrouter[all]==0.{20 + n}.0", "release": f"0.{20 + n}.0"}
        for n, name in enumerate((TODAY, *changes))
    ]
    tried = [
        {**build, "best_gain": dict(gain), "best_gain_source": "made up"}
        for build, gain in zip(builds[1:], changes.values(), strict=True)
    ]
    needed = {
        "description": "A made-up trial.",
        "suite": "fresh",
        "harness": "claude-code",
        "models": (SONNET,),
        "max_usd": 10.0,
        "earlier": (Path("runs/agent/earlier"),),
        "today": builds[0],
        "changes": tried,
    }
    return Experiment.model_validate({**needed, **fields})


def rule(*measures: str, **fields: Any) -> ChangeRule:
    """The repo's own bars, with as few swaps as nine tests (three changes, three measures) may rest on."""
    needed = {
        "description": "Made up.",
        "measures": measures or MEASURES,
        "alpha": 0.025,
        "correction": "holm",
        "floors": {"quality": -0.02},
        "floor_chance": 0.025,
        "min_questions": 2,
        "swaps": 36_000,
        "resamples": 4_000,
    }
    return ChangeRule.model_validate({**needed, **fields})


# --- answers whose spread is known -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Effect:
    """What a side truly adds to quality, and by what it truly multiplies time and cost."""

    quality: float = 0.0
    time: float = 1.0
    cost: float = 1.0


@dataclass(frozen=True)
class Noise:
    quality: float = 0.05  # the SD of one answer's quality
    share: float = 0.15  # one answer's time and cost are off by up to this share
    by_question: float = 0.0  # the SD of a side's quality on a whole question, shared by its answers to it


def made_up(
    sides: Mapping[str, Effect],
    *,
    questions: int = 40,
    setups: int = 1,
    repeats: int = 1,
    noise: Noise = Noise(),
    seed: int = 7,
) -> ExplainInput:
    """Every side's answers to every question, with a contrast of each later side against the first."""
    rng = random.Random(seed)
    answers = []
    for question in range(questions):
        hard = rng.uniform(0.5, 2.0)
        leaning = {side: rng.gauss(0, noise.by_question) for side in sides}
        for setup, repeat in itertools.product(range(setups), range(repeats)):
            for side, effect in sides.items():
                slower, dearer = (rng.uniform(1 - noise.share, 1 + noise.share) for _ in range(2))
                answers.append(
                    ExplainAnswer(
                        question_id=f"q{question}",
                        arm=side,
                        setup=f"model-{setup}",
                        repeat=repeat,
                        scores={"quality": 0.5 + effect.quality + leaning[side] + rng.gauss(0, noise.quality)},
                        model_cost_usd=0.10 * hard * effect.cost * dearer,
                        web_cost_usd=0.02 * hard * effect.cost * dearer,
                        latency_s=40 * hard * effect.time * slower,
                    )
                )
    reference, *later = sides
    manifest = {
        "benchmark": "Bench",
        "dataset": "made up",
        "arms": {side: side for side in sides},
        "metrics": [{"name": "quality", "label": "Quality"}],
        "contrasts": [{"name": f"{side} vs {reference}", "later": side, "reference": reference} for side in later],
    }
    return ExplainInput(manifest=ExplainManifest.model_validate(manifest), answers=answers)


# --- a trial's run folders -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Answer:
    """One side's answer to one question in a harness run: ``seconds`` is the whole run's time, its web calls' time
    inside it."""

    quality: float | None = 0.7  # None: never judged
    seconds: float = 40.0
    model_usd: float = 0.10
    calls: tuple[Step, ...] = (web_call(cost=0.01),)
    status: ResponseStatus = "ok"
    error: str | None = None


FAILED = Answer(quality=None, status="vendor_error")
TIMED_OUT = Answer(quality=None, status="vendor_error", error=TIMEOUT_ERROR)
LOST = Answer(quality=None, status="our_error")

Answers = Callable[[str, str, str], Answer | None]
"""What a side (its name) answers with a model to a question (its id). None: it has no answer."""


def side_config(trial: Experiment, side: str, model: str = SONNET) -> AgentConfig:
    build = next(one for one in (trial.today, *trial.changes) if one.name == side)
    setup = HarnessSetup(
        harness=trial.harness, server=build.server, cli_version="2.1.341 (Claude Code)", settings_sha256="a" * 64
    )
    return agent_config(
        model=model, side=None, name=side, harness=setup, webrouter=build.webrouter, release=build.release
    )


def add_answer(folder: Path, config: AgentConfig, question: str, made: Answer) -> None:
    steps = [model_turn(made.model_usd, latency_s=made.seconds), *made.calls]
    response = agent_response(question, config, steps=steps, status=made.status)
    if made.error is not None:
        response = response.model_copy(update={"error": made.error})
    store(folder, response)
    if made.quality is not None:
        add_verdict(folder, verdict(response, coverage=10 * made.quality))


def one_pass(path: Path, trial: Experiment, questions: Sequence[Prompt], answers: Answers) -> Path:
    """The run folder of one pass. Its configs stand in the reverse of the experiment file's order, and its suite has a
    question that was never asked."""
    sides = [trial.today.name, *(change.name for change in trial.changes)]
    configs = [side_config(trial, side, model) for side in reversed(sides) for model in trial.models]
    _, suite = data_sets(path.parent / f"{path.name}-data")
    open_validation(
        path,
        suite,
        prompts=[*questions, prompt("in-the-suite-and-not-asked")],
        configs=configs,
        requirements=[],
        versions={"webench": "0.1.0"},
        clock=FakeClock(),
    )
    for question, config in itertools.product(questions, configs):
        made = answers(config.name, config.model, question.id)
        if made is not None:
            add_answer(path, config, question.id, made)
    return path


def number(question: str) -> int:
    """4 for ``q4``."""
    return int(question.removeprefix("q"))
