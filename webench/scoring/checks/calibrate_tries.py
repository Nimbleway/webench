"""The tries a version has used up on each answer, counted from its saved verdict lines. A line that didn't give every
score the comparison needs is a try, unless its error clearly says the failure was on our side. After ``Rule.max_tries``
of them the version leaves that answer alone, so it can't fail on hard answers until it is lucky."""

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from webench.models import Verdict
from webench.scoring.checks.calibrate_lines import lacks_a_score
from webench.vendors.errors import is_clearly_ours


@dataclass(frozen=True)
class Standing:
    """One version's counted verdicts, and the ids of the cases that: lack a needed score, in order; have at least one
    try; and lack a score with no tries left. ``missing_errors`` are the errors in the last saved lines of the missing
    ones."""

    counted: Mapping[str, Verdict]
    missing: Sequence[str]
    missing_errors: Sequence[str]
    failed_a_try: frozenset[str]
    out_of_tries: frozenset[str]


def standing_of(
    verdicts: Sequence[Verdict],
    counted: Mapping[str, Verdict],
    needed: Mapping[str, Collection[str | None]],
    max_tries: int,
) -> Standing:
    """``verdicts`` are all the lines of a version, ``counted`` those that count, and ``needed`` is each case's
    ``needed_scores``."""
    tries = Counter(
        verdict.response_id
        for verdict in verdicts
        if verdict.response_id in needed and _uses_up_a_try(verdict, needed[verdict.response_id])
    )
    last_errors = {verdict.response_id: verdict.error for verdict in verdicts}
    missing = [case for case, scores in needed.items() if case not in counted or lacks_a_score(counted[case], scores)]
    return Standing(
        counted=counted,
        missing=missing,
        missing_errors=[error for case in missing if (error := last_errors.get(case))],
        failed_a_try=frozenset(tries),
        out_of_tries=frozenset(case for case in missing if tries[case] >= max_tries),
    )


def _uses_up_a_try(verdict: Verdict, needed: Collection[str | None]) -> bool:
    if verdict.status == "ok" and not lacks_a_score(verdict, needed):
        return False
    return verdict.error is None or not is_clearly_ours(verdict.error)
