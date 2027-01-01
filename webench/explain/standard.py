"""The explanation every scored run gets without being asked for: ``webench board`` and each validation stage write it
beside their own reports."""

from collections.abc import Collection
from pathlib import Path

from webench.errors import InvalidExplainInput, NothingToCompare, NoVerdictsFromScorer
from webench.explain.files import write_report
from webench.explain.report import explain
from webench.explain.run_folders import load_runs
from webench.models import Record

EXPLAIN_NAME = "explain"


UNEXPLAINED = (InvalidExplainInput, NothingToCompare, NoVerdictsFromScorer, OSError)
"""Why a scored run may have no explanation: nothing to compare, or a folder that can't be written. The run's own
results stand without one."""


class Explained(Record):
    """The report's files, or why there is none."""

    files: list[Path] = []
    skipped: str | None = None


def explain_scored(
    run: Path,
    out: Path,
    *,
    scorer_version: str | None,
    reference: str | None = None,
    config_hashes: Collection[str] | None = None,
    prompt_ids: Collection[str] | None = None,
) -> Explained:
    """``explain.json`` and ``explain.md`` on one run folder, in ``out``. A run that can't be explained is skipped
    with the reason: its own reports stand without one."""
    try:
        given = load_runs(
            [run],
            reference=reference,
            scorer_version=scorer_version,
            config_hashes=config_hashes,
            prompt_ids=prompt_ids,
        )
        return Explained(files=write_report(explain(given), out, EXPLAIN_NAME))
    except UNEXPLAINED as error:
        return Explained(skipped=str(error))
