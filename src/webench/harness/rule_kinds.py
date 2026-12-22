"""The rule kinds a rule set in ``harness_rules.toml`` may hold, one model each, the ``Rule`` union that reads
them by their ``kind``, and the ``RuleSet`` that holds them."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from webench.models import Record, Server


class AnsweredShare(Record):
    kind: Literal["answered_share"]
    min: float


class JudgedShare(Record):
    kind: Literal["judged_share"]
    min: float


class NoIsolationBreaks(Record):
    kind: Literal["no_isolation_breaks"]


class NoNimbleEvidence(Record):
    kind: Literal["no_nimble_evidence"]


class BudgetKept(Record):
    kind: Literal["budget_kept"]
    server: Server  # the arm's server this applies to
    slack: float  # web spend may reach slack x the budget
    min_share: float  # of the run's answers


class AllAsked(Record):
    kind: Literal["all_asked"]  # each run asked every question any run asked


class FlaggedShare(Record):
    kind: Literal["flagged_share"]
    max: float  # of the run's web cost, priced by flagged stand-ins; below 1, no flagged call may be priced $0


class StoppedShare(Record):
    kind: Literal["stopped_share"]
    max: float  # of the run's answers, stopped at their time limit


class OnlyVendor(Record):
    kind: Literal["only_vendor"]
    vendor: str  # every web call a vendor served was served by this one


class TimeBudgetTold(Record):
    kind: Literal["time_budget_told"]


class MaxSpendUsd(Record):
    kind: Literal["max_spend_usd"]
    max: float  # models + web + judge + provider checks over every attempt, verdict and check in every run
    judge_estimate_usd: float  # per judged answer whose verdict cost isn't known


class PairedQuality(Record):
    kind: Literal["paired_quality"]
    min_mean: float | None = None
    min_ci_lower: float | None = None
    min_ci_upper: float | None = None
    min_pairs: int = Field(default=2, ge=1)
    resamples: int = Field(default=2000, ge=1)
    unjudged_as_zero: bool = False  # an answer with no score counts 0 instead of being left out
    pooled: bool = False  # one result over every pair's prompts

    @model_validator(mode="after")
    def _has_a_bound(self) -> Self:
        if self.min_mean is None and self.min_ci_lower is None and self.min_ci_upper is None:
            raise ValueError("a paired_quality rule needs min_mean, min_ci_lower or min_ci_upper")
        return self


class ShareRises(Record):
    kind: Literal["share_rises"]
    methods: list[str]  # an answer counts when one of its web calls ran one of these
    verticals: list[str]  # over the questions written for these tools
    min_points: float  # percentage points, later run over the first
    pooled: bool = False


class StoppedVsFirst(Record):
    kind: Literal["stopped_vs_first"]
    max_points: float  # percentage points of answers stopped at their time limit, later run over the first
    pooled: bool = False


class P50Ratio(Record):
    kind: Literal["p50_ratio"]
    max: float  # later run's median latency over all answers, divided by the first's
    pooled: bool = False


Rule = Annotated[
    AnsweredShare
    | JudgedShare
    | NoIsolationBreaks
    | NoNimbleEvidence
    | BudgetKept
    | AllAsked
    | FlaggedShare
    | StoppedShare
    | OnlyVendor
    | TimeBudgetTold
    | MaxSpendUsd
    | PairedQuality
    | ShareRises
    | StoppedVsFirst
    | P50Ratio,
    Field(discriminator="kind"),
]
PairedRule = PairedQuality | ShareRises | StoppedVsFirst | P50Ratio


class RuleSet(Record):
    name: str
    description: str
    rules: list[Rule]
    pairs: bool = False  # runs are read as (first, later) pairs, one per setup, instead of the first and each later
