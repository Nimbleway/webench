"""The explanation of a benchmark: what each arm ran and spent, each contrast's result on every measure, an exact
account of its cost change, how its quality gap lines up with what the later arm did, and matched examples."""

import math
from collections.abc import Sequence
from typing import Literal

from webench.errors import NothingToCompare
from webench.explain.accounting import CostAccount, cost_account
from webench.explain.associations import GapPart, UsedOrNot, adds_up, route, scored, split_gap, used_or_not
from webench.explain.comparisons import Comparison, comparisons
from webench.explain.gaps import Gap, gaps, not_recorded
from webench.explain.models import Contrast, ExplainAnswer, ExplainInput, ExplainManifest
from webench.explain.pairs import RESOURCES, Measure, Pair, conditions, metric_measures, paired
from webench.explain.repeats import RerunNoise, rerun_noise
from webench.explain.robustness import Finished, WithoutSetup, finished, without_each_setup
from webench.explain.shifts import ShiftReport, shift_report
from webench.explain.time_account import TimeAccount, time_account
from webench.explain.usage import ArmSummary, Choice, choice, summaries
from webench.models import Record
from webench.stats import PairedDiff

EXAMPLES = 5  # matched examples each way


class ExampleSide(Record):
    status: str
    error: str | None  # why it failed, when the input says
    score: float | None
    total_cost_usd: float | None
    latency_s: float | None
    route: list[tuple[Choice, int]]  # each kind of call and how many, in the order first made
    trace: str | None


class Example(Record):
    question_id: str
    question_type: str | None
    setup: str
    repeat: int
    change: float  # on the headline metric
    later: ExampleSide
    reference: ExampleSide


class ContrastReport(Record):
    contrast: Contrast
    condition: str
    pairs: int
    unpaired: int  # answers of either arm with no partner, left out of every difference
    held_equal: list[str]  # limits recorded and the same within every pair
    unequal: list[str]  # limits that differ within a pair, so the contrast doesn't isolate what it varies
    comparisons: list[Comparison]
    without_setup: list[WithoutSetup]  # empty with fewer than two setups
    finished: Finished
    rerun_noise: RerunNoise | None  # None when no question was asked twice
    cost: CostAccount | None
    time: TimeAccount | None  # None when no call says when it started
    by_route: list[GapPart]
    by_question_type: list[GapPart]
    by_setup: list[GapPart]
    choices: list[UsedOrNot]
    gains: list[Example]
    losses: list[Example]


class SelfCheck(Record):
    """A split and the difference its parts must add up to."""

    what: str
    passed: bool


class Bottleneck(Record):
    """A measured loss to test next."""

    contrast: str
    condition: str
    part: str
    metric: str
    label: str
    change: PairedDiff
    questions: int
    next_test: str
    certainty: Literal["measured difference"]
    order: int


class ExplainReport(Record):
    schema_version: Literal[1] = 1
    manifest: ExplainManifest
    arms: list[ArmSummary]
    contrasts: list[ContrastReport]
    shifts: list[ShiftReport]
    bottlenecks: list[Bottleneck]
    not_compared: list[str]  # contrasts and shifts of the manifest with no question to compare, and why
    gaps: list[Gap]
    not_recorded: list[str]  # what no call of the input says
    checks: list[SelfCheck]


def _side(answer: ExplainAnswer, quality: Measure) -> ExampleSide:
    counts: dict[Choice, int] = {}
    for call in answer.calls:
        counts[choice(call)] = counts.get(choice(call), 0) + 1
    return ExampleSide(
        status=answer.status,
        error=answer.error,
        score=quality(answer),
        total_cost_usd=RESOURCES["total_cost_usd"](answer),
        latency_s=answer.latency_s,
        route=list(counts.items()),
        trace=answer.trace,
    )


def _examples(pairs: Sequence[Pair], quality: Measure) -> list[Example]:
    """Every pair whose score differs, the largest gain first."""
    examples = [
        Example(
            question_id=pair.question_id,
            question_type=pair.later.question_type,
            setup=pair.later.setup,
            repeat=pair.later.repeat,
            change=(quality(pair.later) or 0.0) - (quality(pair.reference) or 0.0),
            later=_side(pair.later, quality),
            reference=_side(pair.reference, quality),
        )
        for pair in pairs
    ]
    return sorted((e for e in examples if e.change), key=lambda e: (-e.change, e.question_id, e.setup, e.repeat))


def _limits(pairs: Sequence[Pair], *, equal: bool) -> list[str]:
    """The limits (web budget, deadline) some answer has that are, or aren't, the same within every pair."""
    limits = {
        "web budget": [(pair.later.budget_usd, pair.reference.budget_usd) for pair in pairs],
        "deadline": [(pair.later.deadline_s, pair.reference.deadline_s) for pair in pairs],
    }
    return [
        name
        for name, sides in limits.items()
        if any(side != (None, None) for side in sides) and all(a == b for a, b in sides) == equal
    ]


def _contrast(contrast: Contrast, condition: str, given: ExplainInput) -> ContrastReport | None:
    """None when no question was answered by both arms under ``condition``."""
    manifest, method = given.manifest, given.manifest.methodology
    pairs = paired(given.answers, contrast.later, contrast.reference, condition)
    if not pairs:
        return None
    asked = sum(a.condition == condition and a.arm in (contrast.later, contrast.reference) for a in given.answers)
    quality = metric_measures(manifest)[manifest.metrics[0].name]
    judged = scored(pairs, quality)
    examples = _examples(judged, quality)
    measured = comparisons(pairs, manifest)
    return ContrastReport(
        contrast=contrast,
        condition=condition,
        pairs=len(pairs),
        unpaired=asked - 2 * len(pairs),
        held_equal=_limits(pairs, equal=True),
        unequal=_limits(pairs, equal=False),
        comparisons=measured,
        without_setup=without_each_setup(pairs, measured, manifest),
        finished=finished(pairs, manifest),
        rerun_noise=rerun_noise(pairs, quality, method),
        cost=cost_account(pairs),
        time=time_account(pairs, method),
        by_route=split_gap(judged, quality, method, lambda pair: route(pair.later)),
        by_question_type=split_gap(judged, quality, method, lambda pair: pair.later.question_type or "not recorded"),
        by_setup=split_gap(judged, quality, method, lambda pair: pair.later.setup),
        choices=used_or_not(judged, quality, method),
        gains=[example for example in examples if example.change > 0][:EXAMPLES],
        losses=[example for example in reversed(examples) if example.change < 0][:EXAMPLES],
    )


def _self_checks(reports: Sequence[ContrastReport], headline: str) -> list[SelfCheck]:
    checks: list[SelfCheck] = []
    for report in reports:
        where = f"{report.contrast.name} ({report.condition})"
        if (cost := report.cost) is not None:
            parts = math.fsum(part.change_usd for part in cost.web_parts)
            checks.append(
                SelfCheck(
                    what=f"{where}: web cost by kind of call adds up to the web cost change",
                    passed=math.isclose(parts, cost.web_change_usd, abs_tol=1e-6),
                )
            )
        if (time := report.time) is not None:
            seconds = math.fsum(part.change.mean_diff for part in time.parts)
            checks.append(
                SelfCheck(
                    what=f"{where}: time by kind of work adds up to the time change",
                    passed=math.isclose(seconds, time.change_s, abs_tol=1e-6),
                )
            )
        gap = next((c.change for c in report.comparisons if c.measure == headline), None)
        if gap is not None:
            splits = {"route": report.by_route, "question type": report.by_question_type, "setup": report.by_setup}
            checks += [
                SelfCheck(what=f"{where}: the gap by {name} adds up to the gap", passed=adds_up(parts_of, gap))
                for name, parts_of in splits.items()
            ]
    return checks


def _bottleneck_order(measure: str, headline: str) -> int:
    if measure == headline:
        return 0
    if measure.endswith("_s"):
        return 1
    if measure.endswith("_usd"):
        return 2
    return 3


def _next_test(measure: str, headline: str) -> str:
    if measure == headline:
        return "Run the same questions with one route or provider choice changed."
    if measure.endswith("_s"):
        return "Use the time split to pick the largest delay, then replay that change."
    if measure.endswith("_usd"):
        return "Use the cost split to pick the largest cost driver, then replay that change."
    return "Rerun with only this metric's likely driver changed."


def _bottlenecks(reports: Sequence[ContrastReport], headline: str) -> list[Bottleneck]:
    leads: list[Bottleneck] = []
    for report in reports:
        for comparison in report.comparisons:
            if comparison.verdict != "worse":
                continue
            order = _bottleneck_order(comparison.measure, headline)
            leads.append(
                Bottleneck(
                    contrast=report.contrast.name,
                    condition=report.condition,
                    part=comparison.label.lower(),
                    metric=comparison.measure,
                    label=comparison.label,
                    change=comparison.change,
                    questions=comparison.questions,
                    next_test=_next_test(comparison.measure, headline),
                    certainty="measured difference",
                    order=order,
                )
            )
    return sorted(leads, key=lambda lead: (lead.order, lead.contrast, lead.condition, lead.part))


def _contrast_not_compared(contrast: Contrast, given: ExplainInput, compared: Sequence[str]) -> list[str]:
    """A line for each condition an arm answered under and the contrast has no pair in; ``compared`` has the others."""
    asked = conditions(a for a in given.answers if a.arm in (contrast.later, contrast.reference))
    if not asked:
        return [f"{contrast.name}: neither arm has an answer"]
    return [
        f"{contrast.name}, condition {condition}: no question was answered by both arms in one setup"
        for condition in asked
        if condition not in compared
    ]


def _not_compared(given: ExplainInput, reports: Sequence[ContrastReport], shifts: Sequence[ShiftReport]) -> list[str]:
    lines = [
        line
        for contrast in given.manifest.contrasts
        for line in _contrast_not_compared(
            contrast, given, [report.condition for report in reports if report.contrast == contrast]
        )
    ]
    shifted = [report.shift for report in shifts]
    return lines + [
        f"{shift.name}: no question was answered by both arms of {shift.contrast} under both {shift.from_condition} "
        f"and {shift.to_condition}"
        for shift in given.manifest.shifts
        if shift not in shifted
    ]


def explain(given: ExplainInput) -> ExplainReport:
    """NothingToCompare when no contrast has a question both its arms answered."""
    asked = conditions(given.answers)
    reports = [
        report
        for contrast in given.manifest.contrasts
        for condition in asked
        if (report := _contrast(contrast, condition, given)) is not None
    ]
    if not reports:
        raise NothingToCompare(
            "no question was answered by both arms of any contrast, in one setup and condition: check the arm, setup, "
            "condition and question ids"
        )
    shifts = [shifted for shift in given.manifest.shifts if (shifted := shift_report(shift, given)) is not None]
    return ExplainReport(
        manifest=given.manifest,
        arms=summaries(given.answers, given.manifest),
        contrasts=reports,
        shifts=shifts,
        bottlenecks=_bottlenecks(reports, given.manifest.metrics[0].name),
        not_compared=_not_compared(given, reports, shifts),
        gaps=gaps(given.answers, given.manifest),
        not_recorded=not_recorded(given.answers),
        checks=_self_checks(reports, given.manifest.metrics[0].name),
    )
