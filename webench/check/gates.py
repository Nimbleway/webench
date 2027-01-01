"""The gates: one function per rule, in a table, so `validate` and `lift` can gate their own configs the same way.

A gate reads per-config health and the thresholds, and names every config that fails it with its numbers. It compares
the exact share of the counts, not the rounded one the report shows: 2 of 3 is under a bar of 0.666667.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType

from webench.check.health import ConfigHealth, config_labels
from webench.check.quality import MARGIN_MIN_QUESTIONS, ToolQuality
from webench.check.thresholds import CheckThresholds
from webench.models import Record


class GateResult(Record):
    name: str
    passed: bool
    failures: list[str]


Gate = Callable[[Sequence[ConfigHealth], CheckThresholds], GateResult]


NO_CALL = "no call to check: no config has a prompt among those selected"


def _pcts(share: float, bar: float) -> tuple[str, str]:
    """A failing share and its bar as percentages, with as many decimals (one at least) as tell them apart."""
    shown = (f"{100 * share:.1f}%", f"{100 * bar:.1f}%")
    for digits in range(2, 13):
        if shown[0] != shown[1]:
            break
        shown = (f"{100 * share:.{digits}f}%", f"{100 * bar:.{digits}f}%")
    return shown


def _under(label: str, what: str, part: int, whole: int, bar: float) -> str:
    share, shown_bar = _pcts(part / whole, bar)
    return f"{label}: {what} {share} ({part} of {whole}), under {shown_bar}"


def answered_share(health: Sequence[ConfigHealth], thresholds: CheckThresholds) -> GateResult:
    """Every config answered at least ``min_answered_share`` of its settled calls. One with calls to make and none
    settled fails; one with no prompt of its own among those checked (another split's tier) has nothing to fail,
    but when no config has one (a split with no prompt) nothing was checked, and that fails."""
    bar = thresholds.min_answered_share
    if not any(row.owed for row in health):
        return GateResult(name="answered_share", passed=False, failures=[NO_CALL])
    labels = config_labels(health)
    unsettled = [
        f"{labels[row.vendor_config_hash]}: no settled call yet" for row in health if not row.settled and row.owed
    ]
    under = [
        _under(labels[row.vendor_config_hash], "answered", row.answered, row.settled, bar)
        for row in health
        if row.settled and row.answered / row.settled < bar
    ]
    return GateResult(name="answered_share", passed=not (unsettled or under), failures=unsettled + under)


def judged_share(health: Sequence[ConfigHealth], thresholds: CheckThresholds) -> GateResult:
    """Every config with answers had at least ``min_judged_share`` of them scored. A config with no answer is the
    answered gate's failure, not this one's."""
    labels = config_labels(health)
    bar = thresholds.min_judged_share
    failures = [
        _under(labels[row.vendor_config_hash], "judged", row.judged, row.answered, bar)
        for row in health
        if row.answered and row.judged / row.answered < bar
    ]
    return GateResult(name="judged_share", passed=not failures, failures=failures)


GATES: Mapping[str, Gate] = MappingProxyType({"answered_share": answered_share, "judged_share": judged_share})


def run_gates(
    health: Sequence[ConfigHealth], thresholds: CheckThresholds, gates: Mapping[str, Gate] = GATES
) -> list[GateResult]:
    """Every gate of ``gates``, in order."""
    return [gate(health, thresholds) for gate in gates.values()]


def _margin_failure(quality: ToolQuality, bar: float) -> str | None:
    gap = quality.gap_margin
    if gap is None:
        return f"{quality.tool}: no two vendors scored on the same two questions"
    if gap.questions < MARGIN_MIN_QUESTIONS:
        return (
            f"{quality.tool}: {gap.questions} questions with two vendors scored are too few to tell how far a gap may "
            f"be off; ask {MARGIN_MIN_QUESTIONS} or more"
        )
    if gap.margin == 0:
        return (
            f"{quality.tool}: two vendors are equally far apart on every question, so their gap's range can't be told"
        )
    if gap.margin <= bar:
        return None
    needed = math.ceil(gap.questions * (gap.margin / bar) ** 2)
    return (
        f"{quality.tool}: a gap between two vendors may be off by {100 * gap.margin:.1f} points on {gap.questions} "
        f"questions, over {100 * bar:.1f}; about {needed} questions like these would do"
    )


def _saturated_failure(quality: ToolQuality, bar: float) -> str | None:
    counts = quality.saturation
    if not counts.checked:
        return f"{quality.tool}: no question with two vendors scored"
    if counts.saturated / counts.checked <= bar:
        return None
    share, shown_bar = _pcts(counts.saturated / counts.checked, bar)
    return (
        f"{quality.tool}: {share} of the questions ({counts.saturated} of {counts.checked}) are answered fully by "
        f"nearly every vendor's lowest tier, over {shown_bar}: they need harder ones"
    )


def question_gates(quality: Sequence[ToolQuality], thresholds: CheckThresholds) -> list[GateResult]:
    """Can the questions rank vendors: enough of them, and with room to differ. Neither gate reads who leads. Only
    the limits that are set."""
    limits = (
        ("gap_margin", thresholds.max_gap_margin, _margin_failure),
        ("saturated_share", thresholds.max_saturated_share, _saturated_failure),
    )
    gates = []
    for name, bar, failure_of in limits:
        if bar is not None:
            failures = [failure for tool in quality if (failure := failure_of(tool, bar)) is not None]
            gates.append(GateResult(name=name, passed=not failures, failures=failures))
    return gates
