"""The gates: one function per rule, in a table, so `validate` and `lift` can gate their own configs the same way.

A gate reads per-config health and the thresholds, and names every config that fails it with its numbers. It compares
the exact share of the counts, not the rounded one the report shows: 2 of 3 is under a bar of 0.666667.
"""

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType

from webench.check.health import ConfigHealth, config_labels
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
