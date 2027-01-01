"""The report's tables of web time and of new tokens."""

from collections.abc import Sequence

from webench.explain.text import number, table
from webench.explain.usage import ArmSummary
from webench.explain.web_time import BACK_TO_BACK_S


def _left_out(answers: int, left_out: int) -> str:
    return f"{answers} ({left_out} left out)" if left_out else str(answers)


def web_time_text(arms: Sequence[ArmSummary]) -> str | None:
    """None when no call has a start time."""
    timed = [(arm, row) for arm in arms for row in arm.web_time]
    if not timed:
        return None
    header = ["Seconds per answer", "Condition", "Setup", "Answers", "Web work", "On the clock", "Waited to start"]
    rows = [
        [arm.arm, arm.condition, row.setup, _left_out(row.answers, row.left_out)]
        + [number(value, ".1f") for value in (row.work_s, row.clock_s, row.waited_s, row.most_saved_s)]
        + [row.grouped_by]
        for arm, row in timed
    ]
    notes = (
        "Measured: web work adds up the calls' own seconds, on the clock counts a second once however many calls ran "
        "in it, and waited to start is from the agent issuing a call to its start, added up over calls. "
        "Not measured: most saved is an upper bound for the groups found. It assumes calls issued together had all "
        "started with the first, and that none ran slower for it."
    )
    if any(row.grouped_by == "start time" for _, row in timed):
        notes += (
            f" Where the traces have no issue times, calls that overlap or start within {BACK_TO_BACK_S:g} s of the "
            "last one's end are taken as issued together: a guess that can group too many calls or too few."
        )
    return f"### Time on the web\n\n{table([*header, 'Most saved', 'Grouped by'], rows)}\n\n{notes}"


def new_tokens_text(arms: Sequence[ArmSummary]) -> str | None:
    """None when no result has a token count."""
    counted = [(arm, arm.new_tokens) for arm in arms if arm.new_tokens is not None]
    if not counted:
        return None
    header = ["Tokens per answer", "Condition", "Answers", "Search text", "Page text", "Paging", "Polling", "Markup"]
    rows = [
        [arm.arm, arm.condition, _left_out(new.answers, new.left_out)]
        + [
            number(value, ",.0f")
            for value in (new.search, new.page, new.paging, new.polling, new.markup, new.other, new.total)
        ]
        for arm, new in counted
    ]
    notes = (
        "What web results added to the context, each counted once. Markup is the link and image markup inside those "
        "results, taken out of the other columns. Other is research and failed or refused calls."
    )
    if any(new.markup is None for _, new in counted):
        notes += " An arm with no markup figure has some uncounted: it is still in its other columns."
    return f"### New tokens\n\n{table([*header, 'Other', 'Total'], rows)}\n\n{notes}"
