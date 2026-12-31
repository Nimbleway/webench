"""Calibrate: compare judge versions on answers whose errors are known, and choose one by a rule saved before the first
verdict. The config names a reference version, the candidates, the answers and the rule; the answers are rows of a JSONL
file (``Case``) or copies planted in a run's good answers (``Planting``)."""

from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import Field, model_validator

from webench.models import Record
from webench.scoring.checks.planted_errors import DEFAULT_KINDS, DEFAULT_SIZE, Kind

CHECK = "calibrate"
VersionName = Annotated[str, Field(min_length=1)]


class Case(Record):
    """One answer and what is known about it. ``error`` names the kind of error planted in a copy of ``original``, which
    must lower ``dimension``; ``label`` says whether a real answer is right."""

    id: str
    question: str
    answer: str
    citations: list[str] = Field(default_factory=list)
    output_schema: dict[str, Any] | None = None
    vendor: str = ""  # who wrote it: never the one that fact-checks it
    label: Literal["right", "wrong"] | None = None
    error: str | None = None
    original: str | None = None
    dimension: str | None = None


class Planting(Record):
    """Copies planted in ``run``'s good answers, as ``planted-errors`` makes them, each beside an unchanged copy."""

    run: Path
    size: int = Field(default=DEFAULT_SIZE, gt=0)
    kinds: tuple[Kind, ...] = DEFAULT_KINDS


class Rule(Record):
    """A candidate is chosen only when it is clearly better on ``target``, not clearly worse on any other line, and on
    each line in ``max_loss`` shown to lose less than that many points."""

    target: str
    max_loss: dict[str, Annotated[float, Field(gt=0, allow_inf_nan=False)]] = Field(default_factory=dict)
    max_missing: float = Field(default=0.0, ge=0, lt=1)  # the share of a version's answers that may lack a score
    max_tries: int = Field(default=3, ge=1)  # how often a version may fail at one answer before it is left alone

    @model_validator(mode="after")
    def _max_loss_is_for_other_lines(self) -> Self:
        if self.target in self.max_loss:
            raise ValueError(f"max_loss names the target, {self.target}, which must be better to be chosen at all")
        return self


class CalibrationConfig(Record):
    name: str
    reference: VersionName
    candidates: tuple[VersionName, ...] = Field(min_length=1)
    cases: Path | None = None
    planted: Planting | None = None
    seed: int = 0
    usd_per_answer: float | None = Field(default=None, gt=0, allow_inf_nan=False)  # the dry run's estimate
    rule: Rule

    @property
    def versions(self) -> tuple[str, ...]:
        return (self.reference, *self.candidates)

    @model_validator(mode="after")
    def _one_source_of_answers(self) -> Self:
        if (self.cases is None) == (self.planted is None):
            raise ValueError("give either cases (a JSONL file) or [planted] (a run to plant errors in)")
        return self

    @model_validator(mode="after")
    def _versions_named_once(self) -> Self:
        if len(set(self.versions)) < len(self.versions):
            raise ValueError("the reference and the candidates must all be different versions")
        return self
