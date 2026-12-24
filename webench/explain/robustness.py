"""Whether a result rests on one setup, and how much of it is answers that didn't finish."""

import statistics
from collections.abc import Sequence

from webench.explain.comparisons import Comparison, Verdict, compare, verdict
from webench.explain.models import ExplainAnswer, ExplainManifest
from webench.explain.pairs import Pair, difference, question_count
from webench.models import Record
from webench.stats import PairedDiff


class WithoutSetup(Record):
    """One main measure again, with one setup's pairs left out."""

    setup: str  # the one left out
    measure: str
    comparison: Comparison | None  # None: only that setup has the measure
    changes_verdict: bool


class Finished(Record):
    """Answers that finished, and the headline score of the pairs both arms finished. Those pairs are selected: each
    arm drops out where it did badly, so their scores describe and don't compare the arms."""

    later: float  # share of the paired answers
    reference: float
    change: PairedDiff
    verdict: Verdict
    questions: int
    both_finished: int  # pairs both arms finished and that are scored
    later_score: float | None  # over those pairs; None when there are none
    reference_score: float | None


def without_each_setup(
    pairs: Sequence[Pair], full: Sequence[Comparison], manifest: ExplainManifest
) -> list[WithoutSetup]:
    """The headline score, total cost and response time, each with one setup left out in turn."""
    setups = list(dict.fromkeys(pair.later.setup for pair in pairs))
    if len(setups) < 2:
        return []
    main = (manifest.metrics[0].name, "total_cost_usd", "latency_s")
    rows: list[WithoutSetup] = []
    for setup in setups:
        rest = [pair for pair in pairs if pair.later.setup != setup]
        for whole in (one for one in full if one.measure in main):
            left = compare(rest, whole.measure, manifest)
            changes = left is None or left.verdict != whole.verdict
            rows.append(WithoutSetup(setup=setup, measure=whole.measure, comparison=left, changes_verdict=changes))
    return rows


def _is_finished(answer: ExplainAnswer) -> float:
    return float(answer.status == "ok")


def finished(pairs: Sequence[Pair], manifest: ExplainManifest) -> Finished:
    """Over ``pairs``, of which there is at least one."""
    method, headline = manifest.methodology, manifest.metrics[0].name
    questions = question_count(pairs)
    change = difference(pairs, _is_finished, method)
    if change is None:
        raise ValueError("finished needs at least one pair")
    both = [pair for pair in pairs if pair.later.status == pair.reference.status == "ok"]
    score = compare(both, headline, manifest)
    return Finished(
        later=statistics.fmean(_is_finished(pair.later) for pair in pairs),
        reference=statistics.fmean(_is_finished(pair.reference) for pair in pairs),
        change=change,
        verdict=verdict(change, questions, higher_is_better=True, method=method),
        questions=questions,
        both_finished=0 if score is None else score.change.n,
        later_score=None if score is None else score.later,
        reference_score=None if score is None else score.reference,
    )
