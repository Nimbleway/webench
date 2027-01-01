"""How the Markdown report writes its numbers, names and tables."""

from collections.abc import Iterable, Sequence

from webench.explain.report import ExplainReport
from webench.explain.usage import Choice
from webench.stats import PairedDiff

NONE = "–"


def table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    # a line break inside a cell would end its row
    return "\n".join(
        "| " + " | ".join(" ".join(cell.split()).replace("|", "\\|") for cell in line) + " |" for line in lines
    )


def share(value: float) -> str:
    return "<1%" if 0 < value < 0.005 else f"{value:.0%}"


def number(value: float | None, spec: str) -> str:
    return NONE if value is None else format(value, spec)


def usd(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return NONE
    value = round(round(value, 10), 4)  # so float noise never tips a tie
    sign = "-" if value < 0 else "+" if signed else ""
    return f"{sign}${abs(value):.4f}"


def name(choice: Choice | None, cost_usd: float = 0.0) -> str:
    """``search · acme · high``, with ``(poll)`` or ``(page)`` for a call that isn't new work. A poll is free, so one
    with a ``cost_usd`` carries what its job cost beyond the price at its start."""
    if choice is None:
        return "not explained by any call"
    provider = choice.provider or ("provider not recorded" if choice.role == "work" else None)
    named = " · ".join(part for part in (choice.what, provider, choice.effort) if part)
    if choice.role == "poll" and cost_usd:
        return f"{named} (poll: the job's settled cost)"
    return named if choice.role == "work" else f"{named} ({choice.role})"


class Units:
    """How each measure is written."""

    def __init__(self, report: ExplainReport) -> None:
        self.decimals = {metric.name: metric.decimals for metric in report.manifest.metrics}
        self.min_pairs = report.manifest.methodology.min_pairs
        self.headline = report.manifest.metrics[0].name

    def value(self, measure: str, value: float | None, *, signed: bool = False) -> str:
        if measure.endswith("_usd"):
            return usd(value, signed=signed)
        plus = "+" if signed else ""
        if measure.endswith("_s"):
            return number(value, f"{plus}z.1f") + ("" if value is None else " s")
        return number(value, f"{plus}z.{self.decimals.get(measure, 1)}f")

    def change(self, measure: str, diff: PairedDiff, questions: int) -> str:
        """The difference with its interval, or without one over fewer ``questions`` than get a verdict."""
        if questions < self.min_pairs:
            return self.value(measure, diff.mean_diff, signed=True)
        low, high = (self.value(measure, bound, signed=True) for bound in diff.ci95)
        return f"{self.value(measure, diff.mean_diff, signed=True)} ({low} to {high})"


def heading(name: str, condition: str) -> str:
    return name if condition == "default" else f"{name}, {condition}"


def bullets(lines: Iterable[str]) -> str:
    return "\n".join(f"- {line}" for line in lines) or "- None recorded."
