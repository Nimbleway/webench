"""The paired report ``webench check --rules`` prints over harness runs, with the numbers of the earlier harness's
report and breakdown on the 0-1 quality scale: per run its counts, quality, cost per 1K tasks, latency, failures,
judge dimensions, web call shares and time budget bands; per later run against the first of its pair its cost and
latency change, its quality difference and label, the gap by question tool and win/tie/loss counts."""

import math
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from itertools import groupby
from typing import Literal

from webench import stats
from webench.harness.answer import REFUSED
from webench.harness.arms import NIMBLE
from webench.harness.run import HarnessRun, RunPair, distinct, flagged_share, paired_qualities, qualities, stopped_share
from webench.models import Record
from webench.stats import TOLERANCE, PairedDiff

DIMENSIONS = ("factual_accuracy", "coverage", "result_quality", "sources_cited", "hallucination")
TIME_BANDS = (
    ("0-25s", 0.0, 25.0),
    ("25-50s", 25.0, 50.0),
    ("50-100s", 50.0, 100.0),
    ("100s and over", 100.0, math.inf),
)  # the earlier harness's breakdown, by time budget in seconds
WIN_MARGIN = 0.05  # a question's quality difference that counts as a win or a loss
MIN_LABEL_PAIRS = 5  # fewer paired questions get no better/worse/tie label
Label = Literal["better", "worse", "tie", "n/a"]


class TimeBand(Record):
    """A run's answers whose time budget falls in one band (the band holds its lower bound)."""

    band: str
    answers: int
    stopped_share: float  # of those answers, stopped at their time limit
    quality: float | None  # mean headline quality over those that have one


class RunSummary(Record):
    """One run's headline numbers."""

    run: str  # its folder's name
    config: str
    asked: int
    answered: int  # ok answers
    judged: int
    quality: float | None  # mean headline quality over the answers it has
    quality_unjudged_zero: float | None  # ... over every answer, an unjudged one counting 0
    cost_usd: float | None  # mean model + web cost per answer, over answers with a known model cost
    unknown_cost: int  # answers whose model cost isn't known
    web_per_1k_usd: float | None
    model_per_1k_usd: float | None  # over answers with a known model cost
    refusals: int  # web calls refused for the web budget
    flagged_share: float  # of the web cost, priced by flagged stand-ins
    latency_p50_s: float | None  # over ok answers
    latency_p50_all_s: float | None  # over every answer
    failed: dict[str, str]  # by prompt: why its answer isn't ok
    web_calls_per_task: float | None
    dims: dict[str, float]  # mean per judge dimension (0-1) over answers with a quality, a failed one 0
    method_shares: dict[str, float]  # of the web calls a vendor served
    provider_shares: dict[str, float]
    nimble_share: float
    time_bands: list[TimeBand]  # empty unless the run was told its time budgets


class MethodCost(Record):
    """Web calls of one method in one run."""

    run: str  # its folder's name
    config: str
    method: str
    calls: int
    mean_latency_s: float
    mean_cost_usd: float


class VerticalGap(Record):
    """Questions written for one tool, scored in both runs."""

    n: int
    first: float  # mean quality
    later: float
    delta: float  # later - first
    share_of_gap: float | None  # of the summed difference over every tool; None when that sum is 0


class VsFirst(Record):
    """A later run against the first of its pair."""

    cost_change: str  # total cost per 1K tasks (over answers with a known model cost), as a % change, or "n/a"
    p50_change: str  # median latency over every answer
    quality: PairedDiff  # later - first, an unjudged answer counting 0 (the earlier research harness's rule)
    label: Label  # better, worse or tie from quality's interval; n/a under MIN_LABEL_PAIRS pairs
    by_vertical: dict[str, VerticalGap]
    win: int  # questions scored in both runs whose quality rose by WIN_MARGIN or more
    tie: int
    loss: int


class HarnessReport(Record):
    """Runs are named by their folder's name, since runs of one config with different builds share a config name.
    Quality against the first is given two ways: ``quality_vs_first`` over the questions scored in both runs (an
    unjudged answer left out), and ``vs_first[...].quality`` over every question both asked (an unjudged answer
    counting 0, the earlier research harness's rule)."""

    runs: list[RunSummary]  # each run folder once
    firsts: dict[str, str]  # by later run: the first run it is compared with
    quality_vs_first: dict[str, PairedDiff]  # by later run: later - first, unjudged answers left out
    cost_vs_first: dict[str, PairedDiff]
    vs_first: dict[str, VsFirst]  # by later run
    methods: list[MethodCost]


def _mean(values: Iterable[float]) -> float | None:
    listed = list(values)
    return statistics.fmean(listed) if listed else None


def _median(values: Iterable[float]) -> float | None:
    listed = list(values)
    return statistics.median(listed) if listed else None


def _per_1k(values: Iterable[float]) -> float | None:
    mean = _mean(values)
    return None if mean is None else 1000 * mean


def _shares(values: Sequence[str]) -> dict[str, float]:
    return {value: count / len(values) for value, count in Counter(values).most_common()}


def _costs(run: HarnessRun) -> dict[str, float]:
    return {
        prompt_id: a.web_cost_usd + a.model_cost_usd
        for prompt_id, a in run.answers.items()
        if a.model_cost_usd is not None
    }


def _dims(run: HarnessRun) -> dict[str, float]:
    counted = [a for a in run.answers.values() if a.quality is not None]
    scores = [run.dims.get(a.prompt_id, {}) if a.status == "ok" else {} for a in counted]
    if not scores:
        return {}
    return {name: statistics.fmean(score.get(name, 0.0) / 10 for score in scores) for name in DIMENSIONS}


def _time_bands(run: HarnessRun) -> list[TimeBand]:
    budgeted = [a for prompt_id, a in run.answers.items() if prompt_id in run.time_budgets]
    bands: list[TimeBand] = []
    for band, low, high in TIME_BANDS:
        inside = [a for a in budgeted if low <= run.time_budgets[a.prompt_id] < high]
        if inside:
            bands.append(
                TimeBand(
                    band=band,
                    answers=len(inside),
                    stopped_share=stopped_share(inside),
                    quality=_mean(a.quality for a in inside if a.quality is not None),
                )
            )
    return bands


def _summary(run: HarnessRun) -> RunSummary:
    answers = list(run.answers.values())
    served = [call for call in run.calls if call.served_by is not None]
    providers = _shares([call.served_by for call in served if call.served_by is not None])
    return RunSummary(
        run=run.folder.name,
        config=run.config.name,
        asked=len(answers),
        answered=sum(a.status == "ok" for a in answers),
        judged=sum(a.judged for a in answers),
        quality=_mean(qualities(run).values()),
        quality_unjudged_zero=_mean(paired_qualities(run, unjudged_as_zero=True).values()),
        cost_usd=_mean(_costs(run).values()),
        unknown_cost=sum(a.model_cost_usd is None for a in answers),
        web_per_1k_usd=_per_1k(a.web_cost_usd for a in answers),
        model_per_1k_usd=_per_1k(a.model_cost_usd for a in answers if a.model_cost_usd is not None),
        refusals=sum(call.error == REFUSED for call in run.calls),
        flagged_share=flagged_share(run),
        latency_p50_s=_median(a.latency_s for a in answers if a.status == "ok"),
        latency_p50_all_s=_median(a.latency_s for a in answers),
        failed={a.prompt_id: a.error or a.status for a in answers if a.status != "ok"},
        web_calls_per_task=len(run.calls) / len(answers) if answers else None,
        dims=_dims(run),
        method_shares=_shares([call.method for call in served if call.method is not None]),
        provider_shares=providers,
        nimble_share=providers.get(NIMBLE, 0.0),
        time_bands=_time_bands(run),
    )


def _paired_diffs(pairs: Sequence[RunPair], values: Callable[[HarnessRun], dict[str, float]]) -> dict[str, PairedDiff]:
    return {
        pair.later.folder.name: stats.paired_bootstrap(values(pair.later), values(pair.first))
        for pair in pairs
        if values(pair.later).keys() & values(pair.first).keys()
    }


def _change(before: float | None, after: float | None) -> str:
    """The earlier harness's percent change: n/a when there is no first value to change from."""
    return "n/a" if not before or after is None else f"{100 * (after - before) / before:+.0f}%"


def _label(quality: PairedDiff) -> Label:
    low, high = quality.ci95
    if quality.n < MIN_LABEL_PAIRS:
        return "n/a"
    if low > 0:
        return "better"
    return "worse" if high < 0 else "tie"


def _by_vertical(first: HarnessRun, before: dict[str, float], after: dict[str, float]) -> dict[str, VerticalGap]:
    shared = sorted(before.keys() & after.keys())
    total = sum(after[p] - before[p] for p in shared)
    gaps: dict[str, VerticalGap] = {}
    for vertical in sorted({first.answers[p].vertical for p in shared}):
        ids = [p for p in shared if first.answers[p].vertical == vertical]
        deltas = [after[p] - before[p] for p in ids]
        gaps[vertical] = VerticalGap(
            n=len(ids),
            first=statistics.fmean(before[p] for p in ids),
            later=statistics.fmean(after[p] for p in ids),
            delta=statistics.fmean(deltas),
            share_of_gap=sum(deltas) / total if total else None,
        )
    return gaps


def _vs_first(pair: RunPair) -> VsFirst:
    first, later = pair.first, pair.later
    before_summary, after_summary = _summary(first), _summary(later)
    quality = stats.paired_bootstrap(paired_qualities(later, True), paired_qualities(first, True))
    before, after = qualities(first), qualities(later)
    deltas = [after[p] - before[p] for p in before.keys() & after.keys()]
    win = sum(delta >= WIN_MARGIN - TOLERANCE for delta in deltas)
    loss = sum(delta <= -WIN_MARGIN + TOLERANCE for delta in deltas)
    return VsFirst(
        # the percent change of cost per 1K tasks is that of cost per answer, both over answers of known model cost
        cost_change=_change(before_summary.cost_usd, after_summary.cost_usd),
        p50_change=_change(before_summary.latency_p50_all_s, after_summary.latency_p50_all_s),
        quality=quality,
        label=_label(quality),
        by_vertical=_by_vertical(first, before, after),
        win=win,
        tie=len(deltas) - win - loss,
        loss=loss,
    )


def _method_costs(run: HarnessRun) -> list[MethodCost]:
    named = [call for call in run.calls if call.method is not None]
    by_method = groupby(sorted(named, key=lambda call: call.method or ""), key=lambda call: call.method or "")
    costs: list[MethodCost] = []
    for method, grouped in by_method:
        calls = list(grouped)
        costs.append(
            MethodCost(
                run=run.folder.name,
                config=run.config.name,
                method=method,
                calls=len(calls),
                mean_latency_s=statistics.fmean(call.latency_s for call in calls),
                mean_cost_usd=statistics.fmean(call.cost_usd or 0.0 for call in calls),
            )
        )
    return costs


def paired_report(runs: Sequence[HarnessRun], pairs: Sequence[RunPair]) -> HarnessReport:
    """Each run folder's numbers, each pair's later run against its first (``pairs.run_pairs``; skipping a pair whose
    later run asked no question its first did), and cost per call by method."""
    folders = distinct(runs)
    return HarnessReport(
        runs=[_summary(run) for run in folders],
        firsts={pair.later.folder.name: pair.first.folder.name for pair in pairs},
        quality_vs_first=_paired_diffs(pairs, qualities),
        cost_vs_first=_paired_diffs(pairs, _costs),
        vs_first={
            pair.later.folder.name: _vs_first(pair)
            for pair in pairs
            if pair.later.answers.keys() & pair.first.answers.keys()
        },
        methods=[cost for run in folders for cost in _method_costs(run)],
    )
