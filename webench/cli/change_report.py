"""What ``webench try`` prints: the word first, then what it rests on."""

from webench.api.change import ChangeReport
from webench.change.verdict import ContrastVerdict, FloorVerdict, MeasureVerdict

SECONDS, DOLLARS, METRIC = "{:,.1f} s", "${:,.4f}", "{:.3f}"
UNITS = {"latency_s": SECONDS, "total_cost_usd": DOLLARS, "web_cost_usd": DOLLARS, "model_cost_usd": DOLLARS}


def _measure(one: MeasureVerdict) -> str:
    unit = UNITS.get(one.measure, METRIC)
    has_total = one.measure in UNITS and one.reference_mean
    total = f" ({one.later_mean / one.reference_mean - 1:+.0%} in total)" if has_total else ""
    low, high = one.change.ci95
    return (
        f"  {one.label}: {one.shown}, p {one.p:.4f}. {unit.format(one.reference_mean)} -> "
        f"{unit.format(one.later_mean)} an answer{total}, a change of {one.change.mean_diff:+.4g} "
        f"({low:+.4g} to {high:+.4g})"
    )


def _floor(one: FloorVerdict, allowed: float) -> str:
    said = "holds" if one.holds else "is broken" if one.worse else "isn't shown to hold"
    chance = f"chance of losing more {one.chance_below:.2%}, allowed {allowed:.2%}"
    return f"  {one.label} may lose {-one.floor:g}: {said}, {chance}"


def _typical(measures: list[MeasureVerdict]) -> str:
    medians = [(one, UNITS.get(one.measure, METRIC)) for one in measures]
    return ", ".join(
        f"{one.label} {unit.format(one.reference_median)} -> {unit.format(one.later_median)}" for one, unit in medians
    )


def _print_verdict(one: ContrastVerdict, floor_chance: float) -> None:
    print(f"{one.word}: {one.contrast} ({one.questions} questions, {one.pairs} pairs of answers)")
    if one.also_differs:
        print(f"  NOT ONE CHANGE: the two differ in {', '.join(one.also_differs)}. The word is about all of them")
    for measure in one.measures:
        print(_measure(measure))
    for floor in one.floors:
        print(_floor(floor, floor_chance))
    if one.close:
        print(f"  CLOSE to the bar, so the word could easily have been another: {', '.join(one.close)}")
    if one.word == "NOT SHOWN":
        print("  That isn't proof that nothing changed")
    for arm, counts in one.unfinished.items():
        if counts:
            ended = ", ".join(f"{n} {status}" for status, n in counts.items())
            print(f"  {arm} didn't finish every answer: {ended}. They count, with their time and cost until then")
    print(f"  the typical answer, which decides nothing: {_typical(one.measures)}")


def print_change(report: ChangeReport) -> None:
    for one in report.verdicts:
        _print_verdict(one, report.rule.floor_chance)
    tests = len(report.verdicts) * len(report.rule.measures)
    print(
        f"each p is corrected for {tests} comparisons ({report.rule.correction}) and has to be below "
        f"{report.rule.alpha:g}; ranges are 95% intervals; rule {report.rule_sha256[:12]}"
    )
