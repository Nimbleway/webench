"""Whether a candidate is shown to stay within the release limits: how much quality it may lose, and how much more its
answers may cost and take, against base.

Each limit is passed, failed or not shown. A difference that isn't shown is no evidence that there is none, so a small
or noisy run ends as not shown, never as passed. Few questions can all go one way by chance, so the whole comparison,
a model or a kind of question fails a limit only on ``min_group_questions`` compared questions or more. For cost and
time, a model or a kind of question also needs that many pairs of answers its typical answer averages.

Cost and time are held to the limit by the typical answer and by the total. Either fails it once its whole range is past
it. To pass, the typical answer's whole range has to be within it, and for cost the measured total too. A few very slow
answers can decide the total time, so its measured value alone never keeps time from passing: a note gives it. They
decide the total of one model or kind of question more easily still, so it is only ever noted."""

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Literal

from webench.models import Record
from webench.stats import TOLERANCE, PairedDiff
from webench.validation.changes import Change, Share
from webench.validation.report import ValidationReport
from webench.validation.thresholds import Thresholds

Measure = Literal["quality", "cost", "time"]
LimitVerdict = Literal["passed", "failed", "not_shown"]
UNITS: Mapping[Measure, str] = MappingProxyType({"quality": " points", "cost": "%", "time": "%"})
"""What a hundredth of each measure's scale is called."""


def decimal(value: float, places: int) -> str:
    """``value`` to ``places`` decimals, or to six digits when rounding changes it: 1.1 is "1.10", 1.104 "1.104"."""
    rounded = f"{value:.{places}f}"
    return rounded if math.isclose(float(rounded), value, rel_tol=1e-9, abs_tol=1e-12) else f"{value:g}"


def meets(value: float, limit: float) -> bool:
    """Whether ``value`` is its ``limit`` but for float noise: a mean of 0.75 - 0.80 is a hair under -0.05."""
    return math.isclose(value, limit, rel_tol=1e-9, abs_tol=1e-9)


def measured(value: float, places: int, limit: float) -> str:
    """``value`` to ``places`` decimals, or to as many digits as show which side of ``limit`` it is on."""
    for text in (f"{value:.{places}f}", f"{value:g}"):
        if not meets(float(text), limit) and (float(text) > limit) == (value > limit):
            return text
    return repr(value)


class LimitResult(Record):
    """One limit. ``change`` and ``ci95`` are candidate against base over every model: a quality difference (-0.01 is
    one point worse), or the typical answer's change in cost or time as a share (0.1 is 10% more)."""

    measure: Measure
    verdict: LimitVerdict
    limit: float
    change: float | None  # None when there was nothing to compare
    ci95: tuple[float, float] | None
    total: float | None = None  # the measured change of the summed cost or time
    reasons: list[str] = []  # why it isn't passed, naming a model or kind of question that is shown past the limit
    # what is past the limit but not counted: a group on too few questions or pairs, a group's total, the total time
    notes: list[str] = []


class _GroupFindings(Record):
    """What is past a limit among the groups: ``past`` fails it, ``notes`` don't."""

    past: list[str]
    notes: list[str]


def _number(measure: Measure, limit: float, value: float) -> str:
    """``value`` in points or percent, precise enough to show which side of the limit it is on."""
    bound = -limit if measure == "quality" else limit
    if abs(value - bound) <= TOLERANCE:
        return decimal(bound * 100, 1)
    return measured(value * 100, 1, bound * 100)


def _with_range(measure: Measure, limit: float, change: float, ci95: tuple[float, float]) -> str:
    mean, low, high = (_number(measure, limit, value) for value in (change, *ci95))
    return f"{mean}{UNITS[measure]} (95% interval {low} to {high}{UNITS[measure]})"


def _allowed(measure: Measure, limit: float) -> str:
    return f"at most {decimal(limit * 100, 1)}{UNITS[measure]} {'worse' if measure == 'quality' else 'more'}"


def _changes(measure: Measure, limit: float, compared: PairedDiff | Change, *, with_total: bool) -> str:
    """Every number the limit is held against, each with its range."""
    if isinstance(compared, PairedDiff):
        return f"changed by {_with_range(measure, limit, compared.mean_diff, compared.ci95)}"
    typical = f"typical answer changed by {_with_range(measure, limit, compared.typical.change, compared.typical.ci95)}"
    if not with_total:
        return typical
    return f"{typical}, total by {_with_range(measure, limit, compared.total.change, compared.total.ci95)}"


def described(result: LimitResult) -> str:
    """What was measured, beside the limit."""
    allowed = f"limit: {_allowed(result.measure, result.limit)}"
    if result.change is None or result.ci95 is None:
        return f"nothing to compare, {allowed}"
    changed = f"changed by {_with_range(result.measure, result.limit, result.change, result.ci95)}"
    if result.total is not None:
        total = _number(result.measure, result.limit, result.total)
        changed = f"typical answer {changed}, total by {total}{UNITS[result.measure]}"
    return f"{changed}, {allowed}"


def _is_past(compared: PairedDiff | Change, limit: float, *, with_total: bool) -> bool:
    """Whether the candidate is shown to be worse by more than ``limit``: a whole range is."""
    if isinstance(compared, PairedDiff):
        return compared.ci95[1] < -limit - TOLERANCE
    if with_total and compared.total.ci95[0] > limit + TOLERANCE:
        return True
    return compared.typical.ci95[0] > limit + TOLERANCE


def _is_within(measure: Measure, compared: PairedDiff | Change, limit: float) -> bool:
    """Whether the candidate is shown to be worse by no more than ``limit``. A total swings with a few answers, so its
    range may reach past the limit. For cost its measured change may not; for time that may too."""
    if isinstance(compared, PairedDiff):
        return compared.ci95[0] >= -limit - TOLERANCE
    if measure != "time" and compared.total.change > limit + TOLERANCE:
        return False
    return compared.typical.ci95[1] <= limit + TOLERANCE


def _too_few(questions: int | None, min_group_questions: int) -> str | None:
    """Why that many compared questions can't fail a limit; None when they can."""
    if questions is None:
        return "how many questions were compared isn't recorded"
    if questions < min_group_questions:
        return f"too few compared questions ({questions}, min_group_questions is {min_group_questions})"
    return None


def _check_groups(
    measure: Measure, limit: float, groups: Sequence[tuple[str, PairedDiff | Change]], min_group_questions: int
) -> _GroupFindings:
    """Each named group held to ``limit`` by its typical answer; its total, which a few answers decide, is noted."""
    allowed = _allowed(measure, limit)
    past: list[str] = []
    notes: list[str] = []
    for name, compared in groups:
        few = _too_few(compared.questions, min_group_questions)
        if _is_past(compared, limit, with_total=False):
            changed = _changes(measure, limit, compared, with_total=False)
            found = f"{measure} for {name} is past the limit ({allowed}): {changed}"
            uncounted = few
            if few is None and isinstance(compared, Change) and compared.typical_pairs < min_group_questions:
                uncounted = (
                    f"too few pairs of answers with a {measure} on both sides ({compared.typical_pairs}, "
                    f"min_group_questions is {min_group_questions})"
                )
            if uncounted is None:
                past.append(found)
                continue
            notes.append(f"{found}; not counted: {uncounted}")
        if few is None and isinstance(compared, Change) and compared.total.ci95[0] > limit + TOLERANCE:
            changed = _with_range(measure, limit, compared.total.change, compared.total.ci95)
            notes.append(
                f"{measure} in total for {name} is past the limit ({allowed}): changed by {changed}; not counted: a "
                "few answers can decide one group's total"
            )
    return _GroupFindings(past=past, notes=notes)


def _check(
    measure: Measure,
    limit: float,
    whole: PairedDiff | Change | None,
    groups: Sequence[tuple[str, PairedDiff | Change]],
    *,
    min_group_questions: int,
    few: str | None,
    unusable: str | None = None,
) -> LimitResult:
    """``whole`` and each named group held to ``limit``. ``few`` says why the stage can't show the limit to be kept,
    ``unusable`` why ``whole`` can't show anything. A pass with the measured total past the limit has a note on it."""
    allowed = _allowed(measure, limit)
    unshown = f"{measure} is not shown to be within the limit ({allowed})"
    if whole is None:
        reason = f"{unshown}: {few or 'nothing to compare'}"
        return LimitResult(measure=measure, verdict="not_shown", limit=limit, change=None, ci95=None, reasons=[reason])
    changes = _changes(measure, limit, whole, with_total=True)
    found = _check_groups(measure, limit, groups, min_group_questions)
    past, notes = found.past, found.notes
    uncounted = None
    if _is_past(whole, limit, with_total=True):
        uncounted = _too_few(whole.questions, min_group_questions)
        if uncounted is None:
            past = [f"{measure} is past the limit ({allowed}): {changes}", *past]
    doubts = [why for why in (unusable, few, uncounted) if why]
    verdict: LimitVerdict = "passed"
    reasons: list[str] = []
    if past and not unusable:
        verdict, reasons = "failed", past
    elif doubts or not _is_within(measure, whole, limit):
        verdict, reasons = "not_shown", [f"{unshown}: {'; '.join([*doubts, changes])}"]
    if isinstance(whole, PairedDiff):
        typical, total = Share(change=whole.mean_diff, ci95=whole.ci95), None
    else:
        typical, total = whole.typical, whole.total.change
        if verdict == "passed" and total > limit + TOLERANCE:
            changed = _with_range(measure, limit, total, whole.total.ci95)
            notes.append(
                f"{measure} in total is past the limit ({allowed}) as measured: changed by {changed}; not counted: its "
                "range isn't wholly past the limit"
            )
    return LimitResult(
        measure=measure,
        verdict=verdict,
        limit=limit,
        change=typical.change,
        ci95=typical.ci95,
        total=total,
        reasons=reasons,
        notes=notes,
    )


def check_limits(report: ValidationReport, thresholds: Thresholds) -> list[LimitResult]:
    """A result for each limit the release file sets, in the order quality, cost, time; none for one it doesn't set."""
    least = thresholds.min_group_questions
    few = None
    if report.questions < thresholds.min_questions:
        few = f"too few questions ({report.questions}, min_questions is {thresholds.min_questions})"
    results = []
    if thresholds.max_quality_loss is not None:
        qualities = [
            (group.name, group.quality)
            for group in report.groups
            if group.quality is not None and group.quality.questions is not None
        ]
        results.append(
            _check("quality", thresholds.max_quality_loss, report.pooled, qualities, min_group_questions=least, few=few)
        )
    if thresholds.max_cost_rise is not None:
        costs = [(group.name, group.cost) for group in report.groups if group.cost and not group.cost.unpriced_steps]
        unpriced = report.cost.unpriced_steps if report.cost is not None else 0
        unusable = f"no known price for some steps ({unpriced})" if unpriced else None
        results.append(
            _check(
                "cost",
                thresholds.max_cost_rise,
                report.cost,
                costs,
                min_group_questions=least,
                few=few,
                unusable=unusable,
            )
        )
    if thresholds.max_time_rise is not None:
        times = [(group.name, group.time) for group in report.groups if group.time is not None]
        results.append(_check("time", thresholds.max_time_rise, report.time, times, min_group_questions=least, few=few))
    return results
