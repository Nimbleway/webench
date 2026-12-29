"""What ``webench try`` prints: the word first, then what it rests on."""

from webench.api.change import ChangeReport
from webench.change.verdict import ContrastVerdict, FloorVerdict, MeasureVerdict
from webench.stats import PairedDiff

SECONDS, DOLLARS, METRIC = "{:,.1f} s", "${:,.4f}", "{:.3f}"
UNITS = {"latency_s": SECONDS, "total_cost_usd": DOLLARS, "web_cost_usd": DOLLARS, "model_cost_usd": DOLLARS}
DECIDED_ON = {
    "total": "total: the sum of all answers",
    "typical": "typical answer: how many times as long, or as dear, each answer became, averaged. Better also needs a "
    "total that didn't rise",
}


def _typical_change(one: MeasureVerdict, typical: PairedDiff) -> str:
    low, high = typical.ci95
    change = f"a change of {typical.mean_diff:+.1%} ({low:+.1%} to {high:+.1%})"
    if one.shown == "not shown":
        rose = ", but the total rose, so nothing is shown" if one.total_rose else ""
        return f"{change} for the typical answer{rose}"
    better, worse = ("faster", "slower") if one.measure == "latency_s" else ("cheaper", "dearer")
    return f"the typical answer is {better if one.shown == 'better' else worse}, {change}"


def _measure(one: MeasureVerdict, pairs: int) -> str:
    unit = UNITS.get(one.measure, METRIC)
    has_total = one.measure in UNITS and one.reference_mean
    digits = 0 if one.typical is None else 1  # a total that rose a little and holds a gain back isn't +0%
    total = f" ({one.later_mean / one.reference_mean - 1:+.{digits}%} in total)" if has_total else ""
    means = f"{unit.format(one.reference_mean)} -> {unit.format(one.later_mean)} an answer{total}"
    shown = f"  {one.label}: {one.shown}, p {one.p:.4f}"
    if one.typical is not None:
        return f"{shown}: {_typical_change(one, one.typical)}. {means}"
    low, high = one.change.ci95
    some = f", {one.change.n} pairs have one" if one.change.n != pairs else ""
    return f"{shown}. {means}, a change of {one.change.mean_diff:+.4g} ({low:+.4g} to {high:+.4g}){some}"


def _floor(one: FloorVerdict, allowed: float) -> str:
    said = "holds" if one.holds else "surely fell and isn't shown to hold" if one.worse else "isn't shown to hold"
    chance = f"chance of losing more {one.chance_below:.2%}, allowed {allowed:.2%}"
    return f"  {one.label} may lose {abs(one.floor):g}: {said}, a change of {one.change:+.4g}, {chance}"


def _highest(measures: list[MeasureVerdict]) -> str:
    """The slowest and dearest answer of each side, as a multiple of its average."""
    return ", ".join(
        f"{one.label} {one.reference_highest / one.reference_mean:.1f} -> {one.later_highest / one.later_mean:.1f}"
        for one in measures
        if one.measure in UNITS and one.reference_mean and one.later_mean
    )


def _medians(measures: list[MeasureVerdict]) -> str:
    medians = [(one, UNITS.get(one.measure, METRIC)) for one in measures]
    return ", ".join(
        f"{one.label} {unit.format(one.reference_median)} -> {unit.format(one.later_median)}" for one, unit in medians
    )


def _print_verdict(one: ContrastVerdict, floor_chance: float) -> None:
    print(f"{one.word}: {one.contrast} ({one.questions} questions, {one.pairs} pairs of answers)")
    if one.also_differs:
        print(f"  NOT ONE CHANGE: the two differ in {', '.join(one.also_differs)}. The word is about all of them")
    for measure in one.measures:
        print(_measure(measure, one.pairs))
    for floor in one.floors:
        print(_floor(floor, floor_chance))
    if one.close:
        print(f"  CLOSE to its bar, where chance alone could have put it on the other side: {', '.join(one.close)}")
    if one.word == "NOT SHOWN":
        print("  That isn't proof that nothing changed")
    for arm, counts in one.unfinished.items():
        if counts:
            ended = ", ".join(f"{n} {status}" for status, n in counts.items())
            print(f"  {arm} didn't finish every answer: {ended}. They count, with their time and cost until then")
    for arm, counts in one.doubtful_prices.items():
        if counts:
            priced = ", ".join(f"{n} calls {how}" for how, n in counts.items())
            print(f"  CHECK THE PRICES of {arm}: {priced}. The cost counts them at that")
    print(f"  the median answer, which decides nothing: {_medians(one.measures)}")
    if highest := _highest(one.measures):
        print(
            f"  the highest, as a multiple of the average: {highest}. Rare ones on one side alone can mislead the test"
        )


def print_change(report: ChangeReport) -> None:
    for one in report.verdicts:
        _print_verdict(one, report.rule.floor_chance)
    for left in report.exclusions:
        print(f"left out before: {left.count} {left.what}, {left.reason}")
    if UNITS.keys() & set(report.rule.measures):
        print(f"time and cost were decided on the {DECIDED_ON[report.rule.time_and_cost]}")
    tests = len(report.verdicts) * len(report.rule.measures)
    print(
        f"each p is corrected for {tests} comparisons ({report.rule.correction}) and has to be below "
        f"{report.rule.alpha:g}; ranges are 95% intervals"
    )
