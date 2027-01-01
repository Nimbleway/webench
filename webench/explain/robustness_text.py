"""The report's tables of each result without each setup, and of the answers that finished."""

from collections.abc import Sequence

from webench.explain.report import ContrastReport
from webench.explain.robustness import WithoutSetup
from webench.explain.text import NONE, Units, heading, table


def _cell(row: WithoutSetup | None, units: Units) -> str:
    if row is None:
        return NONE
    if row.comparison is None:
        return "**only this setup has it**"
    change = units.change(row.measure, row.comparison.change, row.comparison.questions)
    return f"{change} **now {row.comparison.verdict}**" if row.changes_verdict else change


def without_setup_text(reports: Sequence[ContrastReport], units: Units) -> str | None:
    """None when no contrast has two setups."""
    rows = [row for report in reports for row in report.without_setup]
    if not rows:
        return None
    measures = list(dict.fromkeys(row.measure for row in rows))
    names = {one.measure: one.label for report in reports for one in report.comparisons}
    lines: list[list[str]] = []
    for report in reports:
        for setup in dict.fromkeys(row.setup for row in report.without_setup):
            by_measure = {row.measure: row for row in report.without_setup if row.setup == setup}
            cells = [_cell(by_measure.get(measure), units) for measure in measures]
            lines.append([heading(report.contrast.name, report.condition), setup, *cells])
    flipped = sum(row.changes_verdict for row in rows)
    return (
        "### Without each setup\n\nEach difference again with one setup left out. "
        f"{flipped} of {len(rows)} verdicts change; those are marked. A verdict that changes rests on that setup, or "
        "on the number of answers it adds.\n\n"
        + table(["Contrast", "Left out", *(names[measure] for measure in measures)], lines)
    )


def finished_text(reports: Sequence[ContrastReport], units: Units) -> str | None:
    """None when every paired answer finished."""
    unfinished = [report for report in reports if min(report.finished.later, report.finished.reference) < 1]
    if not unfinished:
        return None
    lines: list[list[str]] = []
    for report in unfinished:
        done = report.finished
        low, high = (f"{bound:+.1%}" for bound in done.change.ci95)
        interval = f" ({low} to {high})" if done.questions >= units.min_pairs else ""
        scores = [units.value(units.headline, score) for score in (done.later_score, done.reference_score)]
        lines.append(
            [heading(report.contrast.name, report.condition), f"{done.later:.1%}", f"{done.reference:.1%}"]
            + [f"{done.change.mean_diff:+.1%}{interval}", done.verdict]
            + [" / ".join(scores), f"{done.both_finished} of {report.pairs}"]
        )
    header = ["Contrast", "Later arm finished", "Reference finished", "Change (95% interval)", ""]
    header += ["Score where both finished, later / reference", "Pairs scored there"]
    return (
        f"### Answers finished\n\n{table(header, lines)}\n\nThe score where both finished is descriptive only: those "
        "pairs are selected, because an arm drops out on the questions it couldn't finish. The results above count "
        "every answer as the manifest says."
    )
