"""Every version judges the same answers, side by side: a batch of answers by each version in turn, then the next, so
a drift of the web or of a model during the run reaches all of them alike."""

import itertools
from collections import Counter
from collections.abc import Iterator

from webench.errors import ScoringStopped
from webench.scoring.checks.calibrate_plan import Calibration
from webench.scoring.run import FailureStreak, score_run
from webench.spend import SpendMeter
from webench.vendors.errors import without_made_up_parts

BATCH = 20


def judge_all(calibration: Calibration, *, workers: int, max_usd: float | None) -> str | None:
    """Judge what is left to judge, each answer with the evidence vendor the reference picks. Why it stopped early,
    under one cap for all versions; None when every one of those answers was tried."""
    meter = SpendMeter(max_usd)
    comparison = FailureStreak(read_as=without_made_up_parts)
    to_judge = {name: set(ids) for name, ids in calibration.to_judge().items()}
    for batch in _batches(calibration):
        for name, scorer in calibration.scorers.items():
            if not (ids := to_judge[name].intersection(batch)):
                continue
            if (stopped := meter.reached()) is not None:
                return stopped
            try:
                summary = score_run(
                    calibration.folder,
                    scorer,
                    vendor_of=lambda vendor: vendor,
                    response_ids=ids,
                    workers=workers,
                    meter=meter,
                    evidence_vendor_of=calibration.reference.evidence_vendor,
                    comparison=comparison,
                )
            except ScoringStopped as error:
                return error.reason
            if summary.stopped is not None:
                return summary.stopped
    return None


def _batches(calibration: Calibration) -> Iterator[tuple[str, ...]]:
    """The case ids, those with the fewest saved verdict lines first (the most any one version has, then all versions'
    together) and never beside others with more: answers that stopped one run come last in the next, so they can't
    stop every run before the others are judged."""
    saved = [Counter(verdict.response_id for verdict in calibration.verdicts(name)) for name in calibration.scorers]

    def most_then_all(case_id: str) -> tuple[int, int]:
        lines = [by_case[case_id] for by_case in saved]
        return max(lines), sum(lines)

    ordered = sorted((answer.case.id for answer in calibration.answers), key=most_then_all)
    for _, alike in itertools.groupby(ordered, key=most_then_all):
        yield from itertools.batched(alike, BATCH)
