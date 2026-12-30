"""What ``webench questions`` prints: one line per use, and per kind of match a check found in it; and what saved
answers were left out."""

from collections import Counter
from typing import get_args

from webench.api.questions import FreeAnswers
from webench.questions.matching import FEED_QUESTIONS, MatchKind
from webench.questions.overlap import OverlapReport, UseOverlap, Verdict
from webench.questions.register import QuestionUse

_SHOWN_IDS = 5


def print_use(use: QuestionUse) -> None:
    questions = f"{len(use.questions)} questions" if use.questions else f"no question: {use.none_because}"
    print(f"{use.on}  {use.use:<6}  {', '.join(use.subjects)}: {questions}" + (f" ({use.note})" if use.note else ""))


def _overlap_line(overlap: UseOverlap, verdict: Verdict) -> str | None:
    """One use's matches of one verdict, None when it has none: how many by each kind, and the first ids."""
    ids = {match.question_id: match.kind for match in overlap.matches if match.verdict == verdict}
    if not ids:
        return None
    counts = Counter(ids.values())
    kinds = ", ".join(f"{counts[kind]} by {kind}" for kind in get_args(MatchKind) if counts[kind])
    shown = ", ".join(list(ids)[:_SHOWN_IDS]) + (", ..." if len(ids) > _SHOWN_IDS else "")
    where = f"{overlap.use} {', '.join(overlap.subjects)} on {overlap.on}"
    return f"{verdict:<8}  {where} ({overlap.questions} questions): {kinds}: {shown}"


def _print_compared(report: OverlapReport) -> None:
    """What the questions were compared with, and what couldn't be."""
    print(f"closed sets compared with: {', '.join(report.closed_sets) or 'none, so no question counts as closed'}")
    if report.page_unknown or report.earlier_page_unknown:
        print(
            f"source page not known, so not checked, for {report.page_unknown} of these questions and "
            f"{report.earlier_page_unknown} in the register"
        )
    if report.feeds:
        print(f"{report.feeds} pages left out as feeds: more than {FEED_QUESTIONS} questions name each")


def print_check(report: OverlapReport) -> None:
    """Every overlap, the worst first, then what each question comes to and what couldn't be compared."""
    if report.tests:
        print(f"testing {', '.join(report.tests)}")
    else:
        print("no --tests: only closed questions are refused, not those that built what you test")
    for verdict in get_args(Verdict):
        for line in filter(None, (_overlap_line(overlap, verdict) for overlap in report.overlaps)):
            print(line)
    worst = report.worst()
    counts = Counter(worst.values())
    never = len(set(report.question_ids) - worst.keys())
    summary = ", ".join(f"{counts[verdict]} {verdict}" for verdict in get_args(Verdict))
    print(f"{len(set(report.question_ids))} questions: {summary}, {never} with no earlier use")
    _print_compared(report)
    if counts["invalid"]:
        print("REFUSED: leave the invalid questions out (--out lists them all), or ask others")


def print_answers(free: FreeAnswers, out: str) -> None:
    print(f"{len(free.answers)} answers written to {out}")
    print(f"left out: {free.closed} to closed questions, {free.near_closed} to questions close to one")
    _print_compared(free.compared)
    if unlogged := sum(not answer.logged for answer in free.answers):
        print(f"{unlogged} {'has' if unlogged == 1 else 'have'} no log: nothing was saved under its own id")
