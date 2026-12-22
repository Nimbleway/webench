"""What a run must reach to pass `webench check`: release.toml's ``[check]`` table, a stage's overrides, then flags."""

from pydantic import Field

from webench.errors import UnknownCheckStage
from webench.models import Record


class CheckThresholds(Record):
    """The values one check used; check.json records them. The two shares gate (exit 1 below them); the effort
    settings only decide the effort verdict."""

    min_answered_share: float = Field(default=0.95, ge=0, le=1)
    """Each vendor config's ok answers over its settled calls (``pending`` aside)."""
    min_judged_share: float = Field(default=0.95, ge=0, le=1)
    """Each vendor config's scored answers over its ok answers (a vendor_error has nothing to judge)."""
    min_effort_pairs: int = Field(default=30, ge=1)
    """Under this many shared scored questions, a higher tier against the lowest is "too early"."""
    effort_alpha: float = Field(default=0.05, gt=0, lt=1)
    """A higher tier "passes" when it gains on average and the sign test's p is under this."""


class CheckOverrides(Record):
    """A stage's (or the flags') changes to the thresholds: only what's set."""

    min_answered_share: float | None = Field(default=None, ge=0, le=1)
    min_judged_share: float | None = Field(default=None, ge=0, le=1)
    min_effort_pairs: int | None = Field(default=None, ge=1)
    effort_alpha: float | None = Field(default=None, gt=0, lt=1)

    def apply(self, thresholds: CheckThresholds) -> CheckThresholds:
        return thresholds.model_copy(update=self.model_dump(exclude_none=True))


class CheckRelease(CheckThresholds):
    """release.toml's ``[check]``: the default thresholds, and ``[check.stages.<name>]`` overrides per stage."""

    stages: dict[str, CheckOverrides] = {}

    def for_stage(self, stage: str | None) -> CheckThresholds:
        """The thresholds of ``stage`` (the defaults for None); UnknownCheckStage for a stage with no table."""
        base = CheckThresholds.model_validate(self.model_dump(exclude={"stages"}))
        if stage is None:
            return base
        if stage not in self.stages:
            raise UnknownCheckStage(stage, sorted(self.stages))
        return self.stages[stage].apply(base)
