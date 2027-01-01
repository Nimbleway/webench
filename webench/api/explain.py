"""``webench explain``: explain how benchmark arms differ, from an input folder or webench's own run folders, and
write the report as JSON and Markdown."""

from collections.abc import Sequence
from pathlib import Path

from webench.explain.files import read_input, read_references, write_report
from webench.explain.models import ExplainInput
from webench.explain.report import explain
from webench.explain.run_folders import load_runs
from webench.explain.standard import EXPLAIN_NAME, UNEXPLAINED, Explained
from webench.explain.verify import Verified, verify
from webench.models import Record


class ExplainOutcome(Record):
    files: list[Path]
    verified: list[Verified]
    sums: bool  # every split adds up to what it splits

    @property
    def passed(self) -> bool:
        return self.sums and all(one.matches for one in self.verified)


def _write(given: ExplainInput, out: Path, name: str, references: Path | None) -> ExplainOutcome:
    totals = read_references(references) if references is not None else []
    report = explain(given)
    return ExplainOutcome(
        files=write_report(report, out, name),
        verified=verify(report, totals),
        sums=all(check.passed for check in report.checks),
    )


def explain_input(folder: Path, *, out: Path | None = None, references: Path | None = None) -> ExplainOutcome:
    """The report on an input folder (``docs/explain.md``), written there unless ``out`` names another."""
    return _write(read_input(folder), out or folder, EXPLAIN_NAME, references)


def explain_runs(
    runs: Sequence[Path],
    *,
    reference: str | None = None,
    scorer_version: str | None = None,
    out: Path | None = None,
    references: Path | None = None,
) -> ExplainOutcome:
    """The report on webench run folders, written to the last one unless ``out`` names another."""
    given = load_runs(runs, reference=reference, scorer_version=scorer_version)
    return _write(given, out or runs[-1], EXPLAIN_NAME, references)


def explain_pair(first: Path, later: Path, *, scorer_version: str | None = None) -> Explained:
    """``explain-vs-<first>.json`` and ``.md`` in the later run's folder: what ``webench check --rules`` leaves. A
    pair that can't be explained, or whose folder can't be written, is skipped with the reason."""
    try:
        given = load_runs([first, later], scorer_version=scorer_version)
        return Explained(files=_write(given, later, f"{EXPLAIN_NAME}-vs-{first.name}", None).files)
    except UNEXPLAINED as error:
        return Explained(skipped=f"{later.name} vs {first.name}: {error}")
