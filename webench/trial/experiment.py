"""The experiment file: what is tried against today's version, on which questions, for how much money and by which
rule. Written and committed before anything is asked."""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, Self

from packaging.version import VERSION_PATTERN
from pydantic import AfterValidator, Field, field_validator, model_validator

from webench.errors import InvalidExperiment
from webench.harness.settings import DEFAULT_SETUP
from webench.models import Harness, Record, Server
from webench.toml_files import load_toml_model

Measure = Literal["quality", "latency_s", "total_cost_usd"]
"""What a trial reports, and what its rule may ask about."""
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]*")
_PINNED = re.compile(rf"[^@]+==(?:{VERSION_PATTERN})|.+@[0-9a-f]{{40}}", re.VERBOSE | re.IGNORECASE)


def _is_possible(measure: Measure, gain: float) -> bool:
    return 0 < gain <= 1 if measure == "quality" else -1 < gain < 0


def _only_possible(gains: dict[Measure, float]) -> dict[Measure, float]:
    if not gains:
        raise ValueError("name a gain in at least one measure")
    if wrong := [measure for measure, gain in gains.items() if not _is_possible(measure, gain)]:
        raise ValueError(
            f"{', '.join(wrong)}: a gain in quality is above 0 and at most 1, and one in time or cost is a share below "
            "0 and above -1"
        )
    return gains


Gains = Annotated[dict[Measure, float], AfterValidator(_only_possible)]
"""By measure. Quality in its own unit (0.03 is 3 points of 100); time and cost as a share of today's total (-0.1 is 10%
less)."""


def _refuse_twice(kind: str, names: Sequence[str]) -> None:
    if len(set(names)) != len(names):
        raise ValueError(f"{kind} names one twice")


class Side(Record):
    """A name, and how to start what stands behind it. ``server`` is any server a harness run can start."""

    name: str
    server: Server = "webrouter-mcp"
    webrouter: str  # the build that runs the server and prices its calls, pinned to a version or a full commit
    release: str
    server_setup: str = DEFAULT_SETUP
    must_serve: tuple[str, ...] = ()  # tools the agent has to be given; a changed side needs all of today's too
    drops: tuple[str, ...] = ()  # of today's tools, those this side leaves out on purpose

    @field_validator("name")
    @classmethod
    def _names_a_folder_and_an_arm(cls, name: str) -> str:
        if not _NAME.fullmatch(name):
            raise ValueError(f"{name!r} has to be small letters, digits, '.', '_' or '-', a letter or digit first")
        return name

    @field_validator("webrouter")
    @classmethod
    def _is_the_same_code_when_resumed(cls, build: str) -> str:
        if not _PINNED.fullmatch(build):
            raise ValueError(f"{build!r} may become other code: end it in ==<version> or @<a commit's 40 hex digits>")
        return build


class Change(Side):
    best_gain: Gains  # the most the change could win
    best_gain_source: str = Field(min_length=1)  # where that figure comes from


class Stop(Record):
    """Ends a trial after its first questions when no change gained enough on them."""

    after: int = Field(ge=1)  # the first questions of the suite, in its files' order: asked before all others
    unless: Gains  # one change has to gain this much in one of them


class Experiment(Record):
    description: str
    suite: str
    ids: tuple[str, ...] = ()  # the questions; none named: the test split's first ``limit``
    limit: int = Field(default=0, ge=0)  # 0: all of them
    harness: Harness
    models: tuple[str, ...] = Field(min_length=1)
    repeats: int = Field(default=1, ge=1)  # how often each side is asked each question
    at_once: int = Field(default=2, ge=1)  # questions under way at the same time, each on every side
    max_usd: float = Field(gt=0, allow_inf_nan=False)  # no block of questions starts that may end above it
    # the judge's own web calls for one answer. 0 once a verdict's cost holds them, or they'd count twice
    judge_web_usd: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    stop: Stop | None = None
    rule: Path = Path("change_rule.toml")
    choose_by: Measure | None = None  # with several changes, what makes one the winner; None: the rule's first measure
    # run folders with two sides on like questions: how much answers cost and differ
    earlier: tuple[Path, ...] = Field(min_length=1)
    min_keep_chance: float = Field(default=0.5, ge=0, le=1)  # below it, even at the best gain, the trial isn't worth it
    seed: int = 0
    today: Side
    changes: tuple[Change, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _can_be_carried_out(self) -> Self:
        _refuse_twice("ids", self.ids)
        _refuse_twice("models", self.models)
        _refuse_twice("today and changes", [self.today.name, *(change.name for change in self.changes)])
        if self.ids and self.limit:
            raise ValueError("ids and limit both choose the questions: give one")
        if self.today.drops:
            raise ValueError("today.drops: today's version has nothing to leave out")
        return self


def load_experiment(path: Path) -> Experiment:
    """The experiment in ``path``. InvalidExperiment when it can't be read or could never be carried out."""
    return load_toml_model(path, Experiment, lambda reason: InvalidExperiment(f"{path}: {reason}"))
