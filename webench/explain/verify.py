"""Checking a report against the numbers the benchmark's own report gave."""

import math
from collections.abc import Sequence

from webench.explain.models import ReferenceTotal
from webench.explain.report import ExplainReport
from webench.models import Record
from webench.stats import PairedDiff


class Verified(Record):
    reference: ReferenceTotal
    found: float | None  # None: the report has no such number
    found_low: float | None = None
    found_high: float | None = None
    matches: bool


class _Found(Record):
    value: float
    low: float | None = None
    high: float | None = None


def _of(change: PairedDiff) -> _Found:
    return _Found(value=change.mean_diff, low=change.ci95[0], high=change.ci95[1])


def _numbers(report: ExplainReport) -> dict[tuple[str, str, str], _Found]:
    """Every number a reference may name, by subject, condition and measure. A shift's condition is
    ``<from> -> <to>``."""
    arms = {
        (arm.arm, arm.condition, measure): _Found(value=value)
        for arm in report.arms
        for measure, value in arm.totals.items()
    }
    contrasts = {
        (one.contrast.name, one.condition, comparison.measure): _of(comparison.change)
        for one in report.contrasts
        for comparison in one.comparisons
    }
    shifts = {
        (one.shift.name, f"{one.shift.from_condition} -> {one.shift.to_condition}", comparison.measure): _of(
            comparison.change
        )
        for one in report.shifts
        for comparison in one.comparisons
    }
    return {**arms, **contrasts, **shifts}


def _close(expected: float | None, found: float | None, tolerance: float) -> bool:
    if expected is None:
        return True
    return found is not None and math.isclose(expected, found, rel_tol=0.0, abs_tol=tolerance)


def verify(report: ExplainReport, references: Sequence[ReferenceTotal]) -> list[Verified]:
    """Each reference total beside the report's own number. One the report doesn't have doesn't match."""
    numbers = _numbers(report)
    checked: list[Verified] = []
    for reference in references:
        found = numbers.get((reference.subject, reference.condition, reference.measure))
        checked.append(
            Verified(
                reference=reference,
                found=None if found is None else found.value,
                found_low=None if found is None else found.low,
                found_high=None if found is None else found.high,
                matches=found is not None
                and _close(reference.value, found.value, reference.tolerance)
                and _close(reference.low, found.low, reference.tolerance)
                and _close(reference.high, found.high, reference.tolerance),
            )
        )
    return checked
