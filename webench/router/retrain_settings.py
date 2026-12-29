"""What ``webench router retrain providers`` compares, in a TOML file written before the run."""

from pathlib import Path

from pydantic import Field, field_validator

from webench.errors import InvalidRetrainSettings
from webench.models import Record, Vertical
from webench.toml_files import load_toml_model


class RetrainSettings(Record):
    tool: Vertical
    suite: str  # a suite or dataset; its test questions of ``tool`` are asked
    rivals: tuple[str, ...] = Field(min_length=1)  # vendor configs; today's choice comes from the table
    rule: Path  # beside this file
    version: str  # the new table's
    judge_usd_per_answer: float = Field(gt=0, allow_inf_nan=False)
    score_spread: float = Field(gt=0, allow_inf_nan=False)
    """How much one question's points differ between two providers (standard deviation). Only the dry run's odds use
    it."""
    may_differ: tuple[str, ...] = ()  # request fields that may differ between the run and a user's call
    previous: Path | None = None  # today's method table, beside this file; the installed one when unset
    exclude_evidence: tuple[str, ...] = ()  # evidence vendors that check no answer, beside those the run asks

    @field_validator("rivals")
    @classmethod
    def _each_once(cls, rivals: tuple[str, ...]) -> tuple[str, ...]:
        if twice := sorted({name for name in rivals if rivals.count(name) > 1}):
            raise ValueError(f"{', '.join(twice)} is named twice")
        return rivals


def load_retrain_settings(path: Path) -> RetrainSettings:
    settings = load_toml_model(path, RetrainSettings, lambda reason: InvalidRetrainSettings(f"{path}: {reason}"))
    beside = {name: path.parent / file for name in ("rule", "previous") if (file := getattr(settings, name))}
    return settings.model_copy(update=beside)
