"""Each rival against the router's choice of today, on the same questions, valued on a whole answer.

Nothing changes by a verdict alone. A rival that earns a test has won on the questions that picked it, which flatters
it: the test asks again, on questions nobody has seen.
"""

import hashlib
import json
import statistics
from collections.abc import Collection, Iterable, Sequence
from typing import Literal, get_args

from webench.models import Record, Vertical
from webench.router.provider_answers import Answer, Setting, complete_questions, points_of
from webench.router.provider_rule import ProviderRule, ToolBars
from webench.stats import PairedDiff, paired_bootstrap, share_above_zero

Word = Literal["TEST", "SHARED TEST", "STILL IN", "NO", "OUT", "NO VERDICT"]
"""``TEST``: worth a paid test of its own. ``SHARED TEST``: too small a gain for one, but free, so it can join the next
test of something else. ``STILL IN`` and ``OUT`` are a first look's. ``NO``: today's choice stays."""
FINAL: frozenset[Word] = frozenset({"TEST", "SHARED TEST", "NO"})
Result = Literal["candidate", "keep today's", "not shown"]
"""What the words of every rival come to together (``result_of``)."""


class Sizes(Record):
    """What taking the rival instead changes: points a call, and points, cost and time on a whole answer. Costs and
    times are in percent of an average answer's, those of failed calls left out, as if calls ran one after another."""

    change: PairedDiff
    leads: float  # the share of redraws in which the rival is ahead
    answer_points: float  # as if every answer that uses the tool moved by one call's difference: the most it can be
    answer_cost: PairedDiff
    answer_time: PairedDiff


class RivalVerdict(Record):
    rival: str
    word: Word
    why: str
    asked: int  # questions the rival was asked
    questions: int = 0  # those of them that both sides answered and that were scored: the ones compared
    size: Sizes | None = None  # None when nothing was compared
    read_sha256: str  # of the answers it was read from

    @property
    def settled(self) -> bool:
        """Whether answers decided it for good: a rival that can't run may get a backend or a key later."""
        return self.word in FINAL and self.size is not None

    @property
    def can_win(self) -> bool:
        """False for a rival that got its NO without a look at its answers: users can't get it."""
        return self.word != "NO" or self.size is not None


class Reading(Record):
    word: Word
    why: str


def read_sha256(*settings: Setting) -> str:
    """The same in whatever order the answers were saved."""
    read = [
        [one.name, sorted((q, sorted(a.model_dump_json() for a in given.values())) for q, given in one.answers.items())]
        for one in settings
    ]
    return hashlib.sha256(json.dumps(read).encode()).hexdigest()


def _of(setting: Setting, questions: Iterable[str]) -> list[Answer]:
    return [answer for question in questions for answer in setting.answers.get(question, {}).values()]


def unreadable(
    today: Setting, rival: Setting, asked: Collection[str], questions: Sequence[str], rule: ProviderRule
) -> str:
    """Why the answers to ``asked``, of which ``questions`` are complete, can't carry a verdict; empty when they can."""
    for setting in (rival, today):
        given = _of(setting, asked)
        failed = sum(answer.failed for answer in given)
        if failed > rule.max_failed_share * len(given):
            return f"{failed} of {len(given)} answers of {setting.name} failed: look at the failures first"
    if len(questions) < rule.min_complete_share * len(asked):
        return f"only {len(questions)} of {len(asked)} questions have every answer and score on both sides"
    for setting in (rival, today):
        if unpriced := sum(answer.usd is None for answer in _of(setting, questions) if not answer.failed):
            return f"{unpriced} answers of {setting.name} have no price"
    return ""


def _shares(
    setting: Setting, questions: Sequence[str], measure: Literal["usd", "seconds"], percent: float
) -> dict[str, float]:
    """``percent`` times the mean of each question's answers, for the questions with one that didn't fail."""
    given = {q: [getattr(answer, measure) for answer in _of(setting, [q]) if not answer.failed] for q in questions}
    return {question: percent * statistics.fmean(values) for question, values in given.items() if values}


def sizes(today: Setting, rival: Setting, questions: Sequence[str], bars: ToolBars, rule: ProviderRule) -> Sizes:
    new, old = points_of(rival, questions), points_of(today, questions)
    change = paired_bootstrap(new, old, resamples=rule.resamples)
    whole = bars.answer

    def added(measure: Literal["usd", "seconds"], of_answer: float) -> PairedDiff:
        percent = 100 * whole.calls / of_answer
        each = [_shares(setting, questions, measure, percent) for setting in (rival, today)]
        return paired_bootstrap(each[0], each[1], resamples=rule.resamples)

    return Sizes(
        change=change,
        leads=share_above_zero([new[q] - old[q] for q in questions], resamples=rule.resamples),
        answer_points=whole.share_using * change.mean_diff,
        answer_cost=added("usd", whole.cost_usd),
        answer_time=added("seconds", whole.seconds),
    )


def min_added(size: Sizes) -> float:
    """What the rival surely adds to an answer, in percent: the larger of cost and time."""
    return max(size.answer_cost.ci95[0], size.answer_time.ci95[0])


def max_added(size: Sizes) -> float:
    """What it could add."""
    return max(size.answer_cost.ci95[1], size.answer_time.ci95[1])


def _first_look(size: Sizes, rule: ProviderRule) -> Reading:
    """Drops a rival that is behind, unless it is much cheaper or faster and not far behind."""
    if min_added(size) > rule.may_add_pct:
        return Reading(word="OUT", why=f"it surely adds more than {rule.may_add_pct:g}% to an answer's cost or time")
    cost, time, worth = size.answer_cost.mean_diff, size.answer_time.mean_diff, rule.worth_a_test
    may_save = cost <= -worth.cost_pct or time <= -worth.time_pct
    if size.change.mean_diff > 0 or (may_save and size.change.mean_diff > -rule.may_lose_points_per_call):
        why = "ahead, or much cheaper or faster and not far behind: ask the rest of the questions"
        return Reading(word="STILL IN", why=why)
    return Reading(word="OUT", why="behind on the first questions")


def _saves(size: Sizes, *, cost_pct: float, time_pct: float) -> bool:
    """Whether it surely saves at least one of the two."""
    return size.answer_cost.ci95[1] <= -cost_pct or size.answer_time.ci95[1] <= -time_pct


def _verdict(size: Sizes, rule: ProviderRule, *, need: float) -> Reading:
    limit, lost, worth = f"{rule.may_add_pct:g}%", f"{rule.may_lose_points_per_call:g} points", rule.worth_a_test
    if min_added(size) > rule.may_add_pct:
        return Reading(word="NO", why=f"it surely adds more than {limit} to an answer's cost or time")
    leads = size.leads >= need
    holds = size.change.ci95[0] > -rule.may_lose_points_per_call
    better = leads and size.answer_points >= worth.points
    if better or (holds and _saves(size, cost_pct=worth.cost_pct, time_pct=worth.time_pct)):
        if max_added(size) > rule.may_add_pct:
            why = (
                f"good, but it may add more than {limit} to an answer's cost or time: too uncertain, ask more questions"
            )
            return Reading(word="NO VERDICT", why=why)
        return Reading(word="TEST", why="better" if better else f"cheaper or faster, and not {lost} worse")
    worse = size.change.ci95[1] < 0
    if leads or (holds and not worse and _saves(size, cost_pct=rule.least_pct, time_pct=rule.least_pct)):
        if max_added(size) <= rule.least_pct:
            return Reading(word="SHARED TEST", why="a gain too small for a test of its own, at no cost")
        return Reading(word="NO", why="a gain too small for a test, and it may add cost or time")
    return Reading(word="NO", why=f"no gain shown: a lead needs {need:.1%} of the redraws")


def reading_of(size: Sizes, rule: ProviderRule, bars: ToolBars, *, asked: int, need: float) -> Reading:
    """The first look's word until the planned questions are ``asked``, and the verdict's from then on."""
    return _first_look(size, rule) if asked < bars.verdict else _verdict(size, rule, need=need)


def out_of_reach(rival: Setting, rule: ProviderRule) -> str:
    """Why users can't get ``rival``, whatever its answers; empty when they can."""
    if rival.refused:
        return f"WebRouter can't run it as measured: {rival.refused}"
    if rival.tier is not None and rival.tier.provider in rule.without_key:
        return "your callers hold no key for it"
    return ""


def _compare_one(today: Setting, rival: Setting, bars: ToolBars, rule: ProviderRule, *, need: float) -> RivalVerdict:
    asked = {question: today.answers.get(question, {}) for question in rival.answers}
    read = read_sha256(rival, today.model_copy(update={"answers": asked}))
    plain = RivalVerdict(rival=rival.name, word="NO", why="", asked=len(asked), read_sha256=read)
    if why := out_of_reach(rival, rule):
        return plain.model_copy(update={"why": why})
    questions = complete_questions([today, rival], asked)
    counted = plain.model_copy(update={"questions": len(questions)})
    if len(asked) < bars.first_look:
        why = f"it was asked {len(asked)} questions, and a first look needs {bars.first_look}"
        return counted.model_copy(update={"word": "NO VERDICT", "why": why})
    if why := unreadable(today, rival, asked, questions, rule):
        return counted.model_copy(update={"word": "NO VERDICT", "why": why})
    size = sizes(today, rival, questions, bars, rule)
    reading = reading_of(size, rule, bars, asked=len(asked), need=need)
    return counted.model_copy(update={"word": reading.word, "why": reading.why, "size": size})


def compare(today: Setting, rivals: Sequence[Setting], rule: ProviderRule, tool: Vertical) -> list[RivalVerdict]:
    """A verdict on every rival, the best one first. Only a rival that users can get raises the bar for the others."""
    can_win = sum(not out_of_reach(rival, rule) for rival in rivals)
    need, bars = rule.lead_needed(max(can_win, 1)), rule.bars(tool)
    verdicts = [_compare_one(today, rival, bars, rule, need=need) for rival in rivals]
    words = get_args(Word)
    return sorted(verdicts, key=lambda one: (words.index(one.word), -(one.size.change.mean_diff if one.size else 0)))


def result_of(rivals: Sequence[RivalVerdict], rule: ProviderRule, tool: Vertical) -> Result:
    """``candidate`` when a rival earned a test. ``keep today's`` when every rival is surely no better: even at the far
    end of its 95% interval it gains less than ``worth_a_test.points`` on a whole answer. Else ``not shown``."""
    if any(one.word in ("TEST", "SHARED TEST") for one in rivals):
        return "candidate"
    share_using, worth = rule.bars(tool).answer.share_using, rule.worth_a_test.points
    no_better = all(one.size is not None and share_using * one.size.change.ci95[1] < worth for one in rivals)
    return "keep today's" if no_better else "not shown"
