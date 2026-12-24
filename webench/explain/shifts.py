"""How a contrast changes between two conditions, such as a short and a long deadline: a difference of differences over
the questions asked in both."""

from collections.abc import Sequence

from webench import stats
from webench.explain.models import ExplainInput, Methodology, Shift
from webench.explain.pairs import RESOURCES, Pair, labels, metric_measures, paired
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


def _by_key(pairs: Sequence[Pair]) -> dict[tuple[str, str, int], Pair]:
    return {(pair.later.setup, pair.question_id, pair.later.repeat): pair for pair in pairs}


def _change(question_values: Sequence[tuple[str, float]], method: Methodology) -> PairedDiff:
    groups: dict[str, list[float]] = {}
    for question, value in question_values:
        groups.setdefault(question, []).append(value)
    return stats.clustered_bootstrap(groups, seed=method.seed, resamples=method.resamples)


def shift_report(shift: Shift, given: ExplainInput) -> ShiftReport:
    manifest, method = given.manifest, given.manifest.methodology
    contrast = next(c for c in manifest.contrasts if c.name == shift.contrast)
    before = _by_key(paired(given.answers, contrast.later, contrast.reference, shift.from_condition))
    after = _by_key(paired(given.answers, contrast.later, contrast.reference, shift.to_condition))
    measures = {**metric_measures(manifest), **RESOURCES}
    comparisons: list[ShiftComparison] = []
    for name, measured in labels(manifest).items():
        rows: list[tuple[str, float, float, float, float]] = []
        for key in before.keys() & after.keys():
            values = [
                measures[name](answer)
                for answer in (after[key].later, after[key].reference, before[key].later, before[key].reference)
            ]
            present = [value for value in values if value is not None]
            if len(present) == len(values):
                rows.append((key[1], present[0], present[1], present[2], present[3]))
        if rows:
            comparisons.append(
                ShiftComparison(
                    measure=name,
                    label=measured.label,
                    questions=len({row[0] for row in rows}),
                    change=_change([(q, (a - b) - (c - d)) for q, a, b, c, d in rows], method),
                    later_alone=_change([(q, a - c) for q, a, _, c, _ in rows], method),
                    reference_alone=_change([(q, b - d) for q, _, b, _, d in rows], method),
                )
            )
    return ShiftReport(shift=shift, comparisons=comparisons)
