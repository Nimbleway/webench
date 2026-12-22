"""A run's aggregates (``summarize``, a ``Summary``) and a self-contained HTML page of them and every answer
(``render_html``), written beside the scores by ``store.write_report``.

Both read score records (``ScoreRecord``), so they work on a run directory or on any scores JSONL.

An answer without an overall (its fact-check or a dimension failed, or its line was invalid) is reported two ways,
since neither alone is honest: ``overall_mean`` leaves it out (the mean of what scored), ``overall_mean_failed_as_zero``
counts it as 0 (a floor: what the run delivered). ``failed`` says how many there were.

Every mean comes with its spread: the standard deviation of what it averages and a 95% bootstrap interval
(``BOOTSTRAP_RESAMPLES`` resamples of the answers, seeded, so the same records give the same interval). The interval
says how far the mean could move with other questions of the same kind; it does not say the judge is right, and it
leaves out the judge's own noise from one call to the next (``--repeats`` measures that: ``judge_spread``).
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from functools import cache

from web_evals.harness.records import Cost, ScoreRecord
from web_evals.harness.stats import bootstrap_ci95, mean, metric, percentile, sd, sum_known
from web_evals.harness.summary_models import (
    DimensionSummary,
    EvidenceMetrics,
    JudgeSpread,
    Summary,
)
from web_evals.scoring.judge_version import JUDGE_VERSION, load_version

__all__ = ["Summary", "dimensions_of", "summarize"]


@cache
def _version_dimensions(version: str) -> tuple[str, ...]:
    """The dimensions of a shipped judge version; none for a version this package doesn't ship."""
    try:
        return load_version(version).dimensions
    except ValueError:
        return ()


def dimensions_of(records: Sequence[ScoreRecord]) -> tuple[str, ...]:
    """The dimensions the records were scored on, in order: each judgement's own, else its judge version's (an answer
    that failed before scoring); with neither, the default version's."""
    names: dict[str, None] = {}
    for r in records:
        dims = tuple(r.judgement.dimensions) if r.judgement else ()
        names.update(dict.fromkeys(dims or _version_dimensions(r.judge_version)))
    return tuple(names) or _version_dimensions(JUDGE_VERSION)


def summarize(records: Sequence[ScoreRecord]) -> Summary:
    """The run's aggregates: answers, failures, the two overall means, each dimension's mean and status counts,
    cost, web calls and time."""
    overalls = [r.judgement.overall if r.judgement else None for r in records]
    scored = [o for o in overalls if o is not None]
    names = dimensions_of(records)
    timed = _timed(records)
    as_zero = [o if o is not None else 0.0 for o in overalls]
    repeats = max((1 + len(r.repeats) for r in records), default=1)
    return Summary(
        answers=len(records),
        scored=len(scored),
        failed=len(records) - len(scored),
        overall_mean=mean(scored),
        overall_sd=sd(scored),
        overall_ci95=bootstrap_ci95(scored),
        overall_mean_failed_as_zero=mean(as_zero),
        overall_ci95_failed_as_zero=bootstrap_ci95(as_zero),
        dimensions={name: _dimension(records, name) for name in names},
        evidence_metrics=_evidence_metrics(records),
        repeats=repeats,
        judge_spread=_judge_spread(records, names) if repeats > 1 else None,
        cost=_cost(records),
        web_calls=sum(r.evidence.web_calls for r in records if r.evidence and not r.evidence_reused_from),
        seconds_mean=mean([t for t, _ in timed]),
        seconds_p50=percentile(timed, 50),
        seconds_p95=percentile(timed, 95),
        hit_time_budget=sum(cut for _, cut in timed),
        judge_versions=sorted({r.judge_version for r in records if r.judge_version}),
    )


def _dimension(records: Sequence[ScoreRecord], name: str) -> DimensionSummary:
    """One dimension's mean, spread and status counts over the records."""
    entries = [d for r in records if r.judgement and (d := r.judgement.dimensions.get(name))]
    statuses = [e.status for e in entries]
    values = [e.score for e in entries if e.status == "scored" and e.score is not None]
    m = metric(values)
    return DimensionSummary(
        mean=m.mean,
        sd=m.sd,
        ci95=m.ci95,
        scored=statuses.count("scored"),
        not_applicable=statuses.count("not_applicable"),
        error=statuses.count("error"),
    )


def _cost(records: Sequence[ScoreRecord]) -> Cost:
    """The run's cost. A record without a cost made no call it could price (an invalid line, or an answer that failed
    before its evidence): it adds nothing, as in ``loop.Spend``, rather than making the run's cost unknown."""
    if not records:
        return Cost(models_usd=None, web_calls_usd=None, total_usd=None, unpriced=[])
    costs = [r.cost for r in records if r.cost is not None]
    return Cost(
        models_usd=sum_known(c.models_usd for c in costs),
        web_calls_usd=sum_known(c.web_calls_usd for c in costs),
        total_usd=sum_known(c.total_usd for c in costs),
        unpriced=sorted({u for c in costs for u in c.unpriced}),
    )


def _timed(records: Sequence[ScoreRecord]) -> list[tuple[float, bool]]:
    """Each answer that ran: its seconds, and whether its fact-check (gathered by this run) hit the time budget."""
    return [
        (
            r.seconds,
            bool(not r.evidence_reused_from and r.evidence and r.evidence.report and r.evidence.report.hit_time_budget),
        )
        for r in records
        if r.seconds is not None and r.failure != "invalid_line"
    ]


def _evidence_metrics(records: Sequence[ScoreRecord]) -> EvidenceMetrics | None:
    reports = [r.evidence.report for r in records if r.evidence and r.evidence.report]
    if not reports:
        return None
    precision = [v for report in reports if (v := report.citation_precision()) is not None]
    support = [v for report in reports if (v := report.claim_support_rate()) is not None]
    return EvidenceMetrics(citation_precision=metric(precision), claim_support_rate=metric(support))


def _judge_spread(records: Sequence[ScoreRecord], names: Sequence[str]) -> dict[str, JudgeSpread]:
    """Per dimension, over the answers scored in every repeat, how far the repeats' scores were apart."""
    spread: dict[str, JudgeSpread] = {}
    for name in names:
        runs: list[list[float]] = []
        for r in records:
            judgements = [j for j in (r.judgement, *r.repeats) if j is not None]
            if len(judgements) < 2:
                continue
            found = [d.score for j in judgements if (d := j.dimensions.get(name)) and d.status == "scored"]
            if len(found) == len(judgements) and all(v is not None for v in found):
                runs.append([float(v) for v in found if v is not None])
        spread[name] = JudgeSpread(
            sd_mean=mean([statistics.pstdev(v) for v in runs]),
            range_mean=mean([max(v) - min(v) for v in runs]),
            differed=sum(len(set(v)) > 1 for v in runs),
            answers=len(runs),
        )
    return spread
