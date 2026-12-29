"""The rule a change has to pass, in a TOML file written before anybody looks at its answers."""

from pathlib import Path
from typing import Self

from pydantic import Field, model_validator

from webench.errors import InvalidChangeRule
from webench.models import Record
from webench.stats import Correction
from webench.toml_files import load_toml_model


class ChangeRule(Record):
    """Keep a change when one of ``measures`` is surely better, none is surely worse and every floor holds."""

    description: str
    contrasts: tuple[str, ...] = ()  # the input's contrasts that get a verdict; none named: all of them
    measures: tuple[str, ...] = Field(min_length=1)  # tested for better and worse; any other never decides
    alpha: float = Field(gt=0, lt=1)  # the chance of naming a difference anywhere when there is none
    correction: Correction  # how alpha is shared by every measure of every contrast
    floors: dict[str, float] = Field(min_length=1)  # a metric and the most it may lose, in its own unit: -0.02
    floor_chance: float = Field(gt=0, lt=0.5)  # how likely a loss beyond a floor may still be
    min_questions: int = Field(ge=2)
    swaps: int = Field(default=200_000, ge=10_000)
    resamples: int = Field(default=20_000, ge=2_000)

    @model_validator(mode="after")
    def _names_are_told_once(self) -> Self:
        for kind, names in (("contrasts", self.contrasts), ("measures", self.measures)):
            if len(set(names)) != len(names):
                raise ValueError(f"{kind} names one twice")
        if any(floor > 0 for floor in self.floors.values()):
            raise ValueError("a floor is what may be lost, so 0 or below")
        return self


def load_rule(path: Path) -> ChangeRule:
    return load_toml_model(path, ChangeRule, lambda reason: InvalidChangeRule(f"{path}: {reason}"))
