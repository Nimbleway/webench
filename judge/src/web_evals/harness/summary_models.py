"""The shapes of a run's aggregates (``summary.json``): ``Summary`` and its parts, filled by
``summary.summarize``."""

from __future__ import annotations

import json

from pydantic import Field

from web_evals.harness.records import Cost
from web_evals.strict import Strict


class Percentile(Strict):
    seconds: float
    at_least: bool = Field(
        description="An answer the time budget cut short sits at or below it: that answer would have taken longer, "
        "so the true value can be higher."
    )


class Interval(Strict):
    """A 95% bootstrap interval of a mean."""

    low: float
    high: float


class DimensionSummary(Strict):
    mean: float | None = Field(description="The mean of its scores; None if none scored.")
    sd: float | None = Field(default=None, description="The standard deviation of its scores; None below two.")
    ci95: Interval | None = Field(default=None, description="The mean's 95% bootstrap interval; None below two.")
    scored: int
    not_applicable: int
    error: int


class Metric(Strict):
    """A rate counted from each answer's fact-check (no model call), averaged over the answers that have one."""

    mean: float | None
    sd: float | None = None
    ci95: Interval | None = None
    answers: int = Field(description="Answers it could be counted for.")


class EvidenceMetrics(Strict):
    citation_precision: Metric = Field(
        description="Of an answer's own citations the verifier could judge, the share that support their claim."
    )
    claim_support_rate: Metric = Field(
        description="Of an answer's claims with a verdict, the share the evidence supports (contradicted and "
        "unverifiable ones are not)."
    )


class JudgeSpread(Strict):
    """How much one dimension's score moved between repeats of the judge on the same evidence (``--repeats``)."""

    sd_mean: float | None = Field(description="Each answer's standard deviation over its repeats, averaged.")
    range_mean: float | None = Field(description="Each answer's highest minus lowest score, averaged.")
    differed: int = Field(description="Answers whose repeats did not all give the same score.")
    answers: int = Field(description="Answers scored in every repeat.")


class Summary(Strict):
    """A run's aggregates (``summary.json``)."""

    answers: int
    scored: int = Field(description="Answers with an overall.")
    failed: int = Field(description="Answers without one: a fact-check or dimension failed, or the line was invalid.")
    overall_mean: float | None = Field(description="The mean overall of the answers that have one.")
    overall_sd: float | None = Field(default=None, description="Their standard deviation; None below two.")
    overall_ci95: Interval | None = Field(default=None, description="overall_mean's 95% bootstrap interval.")
    overall_mean_failed_as_zero: float | None = Field(description="The same, with every failed answer as 0.")
    overall_ci95_failed_as_zero: Interval | None = Field(
        default=None, description="overall_mean_failed_as_zero's 95% bootstrap interval."
    )
    dimensions: dict[str, DimensionSummary]
    evidence_metrics: EvidenceMetrics | None = Field(
        default=None, description="Rates counted from the fact-checks; None for records without any."
    )
    repeats: int = Field(default=1, description="Judge calls per answer on the same evidence (--repeats).")
    judge_spread: dict[str, JudgeSpread] | None = Field(
        default=None, description="Per dimension, how much repeats of the judge moved its score; None at one repeat."
    )
    cost: Cost = Field(description="Every answer's cost together; a part is None if any answer's is.")
    web_calls: int = Field(description="Web calls this run's fact-checks made; reused evidence's are not counted.")
    seconds_mean: float | None
    seconds_p50: Percentile | None
    seconds_p95: Percentile | None
    hit_time_budget: int = Field(description="Answers whose verifier ran out of time and wrote its report early.")
    judge_versions: list[str]

    def to_json(self) -> str:
        """As ``summary.json`` holds it."""
        return json.dumps(self.model_dump(mode="json"), indent=2)
