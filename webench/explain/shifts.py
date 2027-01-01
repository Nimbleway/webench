"""How a contrast changes between two conditions, such as a short and a long deadline: a difference of differences over
the questions asked in both."""

from collections.abc import Sequence

from webench.explain.models import ExplainInput, Methodology, Shift
from webench.explain.pairs import RESOURCES, Measure, Pair, labels, mean_change, metric_measures, paired
from webench.models import Record
from webench.stats import PairedDiff


class ShiftComparison(Record):
    measure: str
    label: str
    questions: int
    change: PairedDiff  # the contrast's difference under to_condition, less under from_condition
    later_alone: PairedDiff  # the later arm: to_condition less from_condition
    reference_alone: PairedDiff


class ShiftReport(Record):
    shift: Shift
    comparisons: list[ShiftComparison]


class _Case(Record):
    """One question in one setup and repeat: what each arm counts on one measure under each condition."""

    question_id: str
    later_before: float
    later_after: float
    reference_before: float
    reference_after: float

    @property
    def later_change(self) -> float:
        return self.later_after - self.later_before

    @property
    def reference_change(self) -> float:
        return self.reference_after - self.reference_before


def _by_key(pairs: Sequence[Pair]) -> dict[tuple[str, str, int], Pair]:
    return {(pair.later.setup, pair.question_id, pair.later.repeat): pair for pair in pairs}


def _case(before: Pair, after: Pair, measure: Measure) -> _Case | None:
    """None when an arm doesn't have the measure under a condition."""
    later_before, later_after = measure(before.later), measure(after.later)
    reference_before, reference_after = measure(before.reference), measure(after.reference)
    if later_before is None or later_after is None or reference_before is None or reference_after is None:
        return None
    return _Case(
        question_id=before.question_id,
        later_before=later_before,
        later_after=later_after,
        reference_before=reference_before,
        reference_after=reference_after,
    )


def _compare(name: str, label: str, cases: Sequence[_Case], method: Methodology) -> ShiftComparison | None:
    """None when no case has the measure."""
    later_alone = mean_change([(case.question_id, case.later_change) for case in cases], method)
    reference_alone = mean_change([(case.question_id, case.reference_change) for case in cases], method)
    change = mean_change([(c.question_id, c.later_change - c.reference_change) for c in cases], method)
    if change is None or later_alone is None or reference_alone is None:
        return None
    return ShiftComparison(
        measure=name,
        label=label,
        questions=len({case.question_id for case in cases}),
        change=change,
        later_alone=later_alone,
        reference_alone=reference_alone,
    )


def shift_report(shift: Shift, given: ExplainInput) -> ShiftReport | None:
    """None when no question was answered by both arms under both conditions."""
    manifest = given.manifest
    contrast = next(c for c in manifest.contrasts if c.name == shift.contrast)
    before = _by_key(paired(given.answers, contrast.later, contrast.reference, shift.from_condition))
    after = _by_key(paired(given.answers, contrast.later, contrast.reference, shift.to_condition))
    both = [(before[key], after[key]) for key in before if key in after]
    measures = {**metric_measures(manifest), **RESOURCES}
    compared = [
        _compare(
            name,
            measured.label,
            [case for old, new in both if (case := _case(old, new, measures[name])) is not None],
            manifest.methodology,
        )
        for name, measured in labels(manifest).items()
    ]
    comparisons = [one for one in compared if one is not None]
    return ShiftReport(shift=shift, comparisons=comparisons) if comparisons else None
