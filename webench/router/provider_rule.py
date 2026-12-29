"""The bars a provider has to pass to replace today's choice, in a TOML file written before its answers are read.

Points are 0-100, the scale the router's own table is ranked on.
"""

import math
from pathlib import Path
from typing import Any, Self

from pydantic import Field, model_validator

from webench.errors import InvalidProviderRule
from webench.models import Record, Vertical
from webench.router.modes import providers_of
from webench.stats import TOLERANCE
from webench.toml_files import load_toml_model

MIN_BEYOND = 20
"""Redraws a lead has to rest on beyond its bar. With fewer, another seed would often give another word."""


class WholeAnswer(Record):
    """What an assistant's average answer is made of, from its own saved answers: a call is only a part of one."""

    share_using: float = Field(gt=0, le=1)  # of all answers, those that call this tool at all
    calls: float = Field(gt=0)  # of this tool per answer, over all answers
    cost_usd: float = Field(gt=0)
    seconds: float = Field(gt=0)


class WorthATest(Record):
    """The smallest gains on a whole answer that a paid test of the size you can afford would show."""

    points: float = Field(gt=0)
    cost_pct: float = Field(gt=0)
    time_pct: float = Field(gt=0)


class ToolBars(Record):
    first_look: int = Field(ge=2)  # questions after which a rival that is behind can be dropped
    verdict: int = Field(ge=2)  # the questions planned: below them there is no verdict, only a first look
    time_limits_s: tuple[float, ...] = ()  # the limits callers set, for the whole line
    answer: WholeAnswer

    @model_validator(mode="after")
    def _looks_first(self) -> Self:
        if self.first_look > self.verdict:
            raise ValueError("first_look can't be above verdict")
        return self


class FinalTest(Record):
    """The last test of one provider, on questions from sources named before the run."""

    deciding: tuple[str, ...]  # only questions from these sources decide
    beside: tuple[str, ...] = ()  # shown, and never deciding
    questions: int = Field(gt=0)  # the deciding questions planned
    second_judge: str  # the scorer version of a judge by another maker
    lead_average: float = Field(gt=0.5, lt=1)  # the share of redraws in which both judges' average has to be above 0
    lead_each: float = Field(gt=0.5, lt=1)  # the same for each judge alone

    @model_validator(mode="after")
    def _keeps_sources_apart(self) -> Self:
        if len({*self.deciding}) < 2:
            raise ValueError("deciding has to name at least two different sources")
        if both := {*self.deciding} & {*self.beside}:
            raise ValueError(f"{', '.join(sorted(both))} can't be in both deciding and beside")
        return self


class ProviderRule(Record):
    description: str
    lead: float = Field(gt=0.5, lt=1)  # the share of redraws a single rival has to lead in; more with each other rival
    # The rivals the run is going to have, named before it: more are refused, and fewer don't lower the bar. Without it
    # the first comparison fixes them.
    rivals: int | None = Field(default=None, gt=0)
    may_lose_points_per_call: float = Field(ge=0)  # a loss that has to be ruled out before cheaper or faster counts
    may_add_pct: float = Field(ge=0)  # cost or time a better rival may add to a whole answer
    least_pct: float = Field(gt=0)  # two equal settings always differ a little: less than this is no difference
    max_failed_share: float = Field(ge=0, le=0.25)
    min_complete_share: float = Field(gt=0.5, le=1)  # so that some questions have an answer from both sides
    without_key: tuple[str, ...] = ()  # providers your callers hold no key for: the router can't pick them
    resamples: int = Field(default=20_000, gt=0)
    worth_a_test: WorthATest
    search: ToolBars | None = None
    research: ToolBars | None = None
    final: FinalTest | None = None

    @model_validator(mode="after")
    def _can_be_followed(self) -> Self:
        if self.resamples < (needed := self._resamples_needed(rivals=self.rivals or 1)):
            raise ValueError(f"resamples has to be at least {needed:,}")
        if unknown := {*self.without_key} - {*providers_of("search"), *providers_of("research")}:
            raise ValueError(f"without_key names {', '.join(sorted(unknown))}, no search or research provider")
        return self

    def _resamples_needed(self, *, rivals: int) -> int:
        return math.ceil(MIN_BEYOND / (1 - self.lead) * rivals - TOLERANCE)

    def lead_needed(self, rivals: int) -> float:
        """The share of redraws each of ``rivals`` has to lead in. Of several equal ones, one leads by luck more often
        than a single one would: the chance ``lead`` leaves for that is shared out between them, or between as many as
        the rule names."""
        if self.rivals is not None and rivals > self.rivals:
            raise InvalidProviderRule(f"the rule names {self.rivals} rivals, not {rivals}: ask no more than it names")
        rivals = self.rivals or rivals
        if self.resamples < (needed := self._resamples_needed(rivals=rivals)):
            raise InvalidProviderRule(f"with {rivals} rivals, resamples has to be at least {needed:,}")
        return 1 - (1 - self.lead) / rivals

    def bars(self, tool: Vertical) -> ToolBars:
        if (bars := self.search if tool == "search" else self.research) is None:
            raise InvalidProviderRule(f"the rule has no [{tool}] section")
        return bars

    def word_bars(self, tool: Vertical) -> dict[str, Any]:
        """What a rival's word depends on; the rest can change once answers were compared."""
        shared = self.model_dump(exclude={"description", "without_key", "search", "research", "final"})
        return shared | self.bars(tool).model_dump(exclude={"time_limits_s"})


def load_provider_rule(path: Path) -> ProviderRule:
    return load_toml_model(path, ProviderRule, lambda reason: InvalidProviderRule(f"{path}: {reason}"))
