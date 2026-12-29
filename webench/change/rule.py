"""The rule a change has to pass, in a TOML file written before anybody looks at its answers."""

import math
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from webench.errors import InvalidChangeRule
from webench.explain.pairs import RESOURCES
from webench.models import Record
from webench.stats import Correction
from webench.toml_files import load_toml_model

MIN_BEYOND = 100
"""Random draws a chance at its bar has to rest on. With fewer, another seed would often give another word."""


class ChangeRule(Record):
    """Keep a change when one of ``measures`` is surely better, none is surely worse and every floor holds."""

    description: str
    contrasts: tuple[str, ...] = ()  # the input's contrasts that get a verdict; none named: all of them
    measures: tuple[str, ...] = Field(min_length=1)  # tested for better and worse; any other never decides
    # what a time or cost is tested on: the sum of all differences, or the typical answer's ratio, which a few very long
    # answers can't hide. By the typical answer, better also needs a total that didn't rise
    time_and_cost: Literal["total", "typical"] = "total"
    alpha: float = Field(gt=0, lt=1)  # the chance of naming a difference anywhere when there is none
    correction: Correction  # how alpha is shared by every measure of every contrast
    # a metric and the most it may lose, in its own unit: -0.02
    floors: dict[str, Annotated[float, Field(le=0, allow_inf_nan=False)]] = Field(min_length=1)
    floor_chance: float = Field(gt=0, lt=0.5)  # how likely a loss beyond a floor may still be, in each contrast
    min_questions: int = Field(ge=2)
    swaps: int = Field(default=200_000, gt=0)
    resamples: int = Field(default=20_000, gt=0)

    @model_validator(mode="after")
    def _can_be_followed(self) -> Self:
        for kind, names in (("contrasts", self.contrasts), ("measures", self.measures)):
            if len(set(names)) != len(names):
                raise ValueError(f"{kind} names one twice")
        if self.resamples * self.floor_chance < MIN_BEYOND:
            raise ValueError(f"resamples has to be at least {math.ceil(MIN_BEYOND / self.floor_chance):,}")
        return self

    def on_typical(self, measure: str) -> bool:
        """Whether ``measure`` is a time or cost that the typical answer decides."""
        return self.time_and_cost == "typical" and measure in RESOURCES

    def too_few_swaps(self, tests: int) -> str | None:
        """What is wrong with ``swaps`` when ``tests`` comparisons share the bar; None when they are enough."""
        if self.swaps * self.alpha / tests >= MIN_BEYOND:
            return None
        needed = math.ceil(MIN_BEYOND * tests / self.alpha)
        return f"swaps has to be at least {needed:,} for {tests} comparisons at {self.alpha:g}"


def load_rule(path: Path) -> ChangeRule:
    return load_toml_model(path, ChangeRule, lambda reason: InvalidChangeRule(f"{path}: {reason}"))
