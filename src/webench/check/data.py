"""What a check reads from a run folder, once: the board's own reading of it, plus the judge's failed verdicts and
an optional repeat judging pass. Reads only, so a run still in progress can be checked."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from webench.errors import MixedScorerVersions
from webench.models import Prompt, Response, RunManifest, Verdict
from webench.report.board import load_run_with_verdict_lines
from webench.rules import Key, response_quality
from webench.store import RunFolder
from webench.store.locks import lock_held


@dataclass(frozen=True)
class CheckData:
    """A run's prompts, final responses and counted verdicts (``rules``), the response ids whose last verdict is a
    judge failure, and the verdicts of a repeat judging pass, when one is given."""

    manifest: RunManifest
    prompts: Sequence[Prompt]
    finals: Mapping[Key, Response]
    scorer_version: str | None
    verdicts: Mapping[str, Verdict]
    judge_failed: frozenset[str] = frozenset()
    repeat_verdicts: Sequence[Verdict] = field(default_factory=tuple)
    running: bool = False  # a run holds the folder's lock: calls in flight leave no record

    def scored(self, response: Response | None) -> Verdict | None:
        """The counted verdict of an ok response when it scored something; None otherwise."""
        if response is None or response.status != "ok":
            return None
        found = self.verdicts.get(response.response_id)
        return found if found is not None and response_quality(found) is not None else None


def _judge_failed(lines: Iterable[Verdict], verdicts: Mapping[str, Verdict]) -> frozenset[str]:
    """Responses whose last verdict line isn't ``ok`` and that have no counted verdict."""
    last: dict[str, Verdict] = {}
    for line in lines:
        last[line.response_id] = line
    return frozenset(rid for rid, line in last.items() if line.status != "ok" and rid not in verdicts)


def load_check(
    folder: RunFolder, scorer_version: str | None = None, *, repeat_verdicts: Sequence[Verdict] = ()
) -> CheckData:
    """The check's data for a run folder (``load_run`` picks the scorer version). MixedScorerVersions for a repeat
    verdict of another scorer: its difference from the first pass isn't one judge's noise."""
    # The lock is looked at on both sides of the read: a run that finishes while it is read would otherwise pair
    # a snapshot from before its last calls with a free lock, and pass as a finished run.
    running = lock_held(folder.responses)
    run, lines = load_run_with_verdict_lines(folder, scorer_version)
    if (other := next((v for v in repeat_verdicts if v.scorer_version != run.scorer_version), None)) is not None:
        raise MixedScorerVersions(
            f"repeat verdict of response {other.response_id} is from scorer {other.scorer_version!r}, "
            f"not the run's {run.scorer_version!r}: judge noise needs a repeat pass of the same scorer"
        )
    return CheckData(
        manifest=run.manifest,
        prompts=run.prompts,
        finals=run.finals,
        scorer_version=run.scorer_version,
        verdicts=run.verdicts,
        judge_failed=_judge_failed(lines, run.verdicts),
        repeat_verdicts=tuple(repeat_verdicts),
        running=running or lock_held(folder.responses),
    )
