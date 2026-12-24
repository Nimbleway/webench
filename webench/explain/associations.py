"""How the headline quality gap lines up with what the later arm did. The splits add up to the gap, but they are
observations: the arm chose its tools after seeing the question, so a group may score as it does because of its
questions, not its tools."""

import math
import statistics
from collections.abc import Callable, Sequence

from webench.explain.models import ExplainAnswer, Methodology
from webench.explain.pairs import RESOURCES, Measure, Pair, difference
from webench.explain.usage import Choice, choice
from webench.models import Record
from webench.stats import PairedDiff

NO_WEB = "no web call"


class GapPart(Record):
    """The pairs of one group. The groups of a split don't overlap, so ``contribution`` adds up to the whole gap."""

    group: str
    pairs: int
    questions: int
    reference_score: float  # how the other arm did on the same questions: low means hard ones
    quality: PairedDiff
    contribution: float  # the group's summed difference over every pair of the contrast
    total_cost_change_usd: float | None
    latency_change_s: float | None


class UsedOrNot(Record):
    """The gap where the later arm used one tool, provider and effort, and where it didn't."""

    choice: Choice
    used: PairedDiff
    not_used: PairedDiff
    used_questions: int
    not_used_questions: int
    reference_score_used: float
    reference_score_not_used: float


def route(answer: ExplainAnswer) -> str:
    """The kinds of work the answer's calls did, whatever their order or number: ``extract + search``."""
    ran = {call.method or call.tool for call in answer.calls if call.role == "work" and call.status == "ok"}
    return " + ".join(sorted(ran)) or NO_WEB


def scored(pairs: Sequence[Pair], quality: Measure) -> list[Pair]:
    return [pair for pair in pairs if quality(pair.later) is not None and quality(pair.reference) is not None]


def _reference_score(pairs: Sequence[Pair], quality: Measure) -> float:
    return statistics.fmean(quality(pair.reference) or 0.0 for pair in pairs)


def _questions(pairs: Sequence[Pair]) -> int:
    return len({pair.question_id for pair in pairs})


def split_gap(
    pairs: Sequence[Pair], quality: Measure, method: Methodology, group_of: Callable[[Pair], str]
) -> list[GapPart]:
    """The gap over ``pairs`` (each scored on both sides) by group, the largest contribution first."""
    groups: dict[str, list[Pair]] = {}
    for pair in pairs:
        groups.setdefault(group_of(pair), []).append(pair)
    parts: list[GapPart] = []
    for name, members in groups.items():
        gap = difference(members, quality, method)
        if gap is None:
            continue
        cost = difference(members, RESOURCES["total_cost_usd"], method)
        latency = difference(members, RESOURCES["latency_s"], method)
        parts.append(
            GapPart(
                group=name,
                pairs=len(members),
                questions=_questions(members),
                reference_score=_reference_score(members, quality),
                quality=gap,
                contribution=gap.mean_diff * gap.n / len(pairs),
                total_cost_change_usd=None if cost is None else cost.mean_diff,
                latency_change_s=None if latency is None else latency.mean_diff,
            )
        )
    return sorted(parts, key=lambda part: (-abs(part.contribution), part.group))


def used_or_not(pairs: Sequence[Pair], quality: Measure, method: Methodology) -> list[UsedOrNot]:
    """Each tool, provider and effort the later arm used on some questions and not on others, where both sides have
    ``min_pairs`` questions."""
    kinds = {choice(call) for pair in pairs for call in pair.later.calls if call.role == "work" and call.status == "ok"}
    rows: list[UsedOrNot] = []
    for kind in sorted(kinds, key=str):
        used = [pair for pair in pairs if any(choice(c) == kind and c.status == "ok" for c in pair.later.calls)]
        chosen = {id(pair) for pair in used}
        rest = [pair for pair in pairs if id(pair) not in chosen]
        if min(_questions(used), _questions(rest)) < method.min_pairs:
            continue
        with_it, without = difference(used, quality, method), difference(rest, quality, method)
        if with_it is not None and without is not None:
            rows.append(
                UsedOrNot(
                    choice=kind,
                    used=with_it,
                    not_used=without,
                    used_questions=_questions(used),
                    not_used_questions=_questions(rest),
                    reference_score_used=_reference_score(used, quality),
                    reference_score_not_used=_reference_score(rest, quality),
                )
            )
    return rows


def adds_up(parts: Sequence[GapPart], gap: PairedDiff) -> bool:
    return math.isclose(math.fsum(part.contribution for part in parts), gap.mean_diff, abs_tol=1e-9)
