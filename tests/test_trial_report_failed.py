"""The time and cost lines of a trial that was read, beside its word: what they say when answers failed, which the word
counts and the lines leave out, and when the total rose under a typical answer that is surely better. Every report is
made up, and the verdict's figures are others than the lines' own."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import pytest

from tests.test_trial_report import SLIM, TERSE, WINNER
from tests.trial_command_fakes import ALL_KEYS
from tests.trial_fakes import MEASURES, TODAY, rule
from tests.trial_run_fakes import Changed, Paid, Range, Reading, finished_trial, numbers, parts, run_paid, where
from webench.change.rule import ChangeRule
from webench.change.verdict import MeasureVerdict
from webench.stats import PairedDiff
from webench.trial.plan import TrialPlan
from webench.trial.reading import SideAnswers, TrialReport

LABELS = {"total_cost_usd": "cost", "latency_s": "time"}


@dataclass(frozen=True)
class Decided:
    """What decided a measure, over all answers: the typical answer's change, and both sides' mean."""

    typical: Range
    today: float
    changed: float

    def of(self, plain: MeasureVerdict) -> MeasureVerdict:
        change, low, high = self.typical
        typical = PairedDiff(n=40, mean_diff=change, ci95=(low, high), significant=True, seed=0, resamples=4000)
        means = {"reference_mean": self.today, "later_mean": self.changed}
        return plain.model_copy(update={**means, "typical": typical if plain.typical else None})


DECIDED = {
    ("slim", "cost"): Decided((-0.27, -0.34, -0.19), 0.2130, 0.1877),
    ("slim", "time"): Decided((-0.36, -0.42, -0.29), 127.9, 91.3),
    ("terse", "cost"): Decided((0.21, -0.02, 0.47), 0.2130, 0.2468),
    ("terse", "time"): Decided((0.05, -0.08, 0.17), 127.9, 143.6),
}
OWN = {
    ("slim", "cost"): SLIM.figures.cost,
    ("slim", "time"): SLIM.figures.time,
    ("terse", "cost"): TERSE.figures.cost,
    ("terse", "time"): TERSE.figures.time,
}


@dataclass(frozen=True)
class Told(Reading):
    """A reading whose verdicts rest on ``DECIDED`` and hold the measures of the rule. ``rose``: the measures of
    ``slim`` whose total rose while the typical answer is surely better."""

    rose: tuple[str, ...] = ()

    def report(self, plan: TrialPlan) -> TrialReport:
        plain = super().report(plan)
        verdicts = []
        for one, verdict in zip(self.changed, plain.verdicts, strict=True):
            measures = [self._measured(one.name, told) for told in verdict.measures]
            decided = {
                "measures": [measure for measure in measures if measure.measure in plan.rule.measures],
                "unfinished": {side: self._unfinished(side) for side in (one.name, TODAY)},
            }
            verdicts.append(verdict.model_copy(update=decided))
        return plain.model_copy(update={"verdicts": verdicts})

    def _measured(self, name: str, plain: MeasureVerdict) -> MeasureVerdict:
        label = LABELS.get(plain.measure)
        if label is None:
            return plain
        rose = {"total_rose": name == "slim" and label in self.rose}
        return DECIDED[name, label].of(plain).model_copy(update=rose)

    def _unfinished(self, side: str) -> dict[str, int]:
        ended = self.sides.get(side, SideAnswers(answers=40, failed=0, timed_out=0))
        return {why: count for why, count in (("error", ended.failed), ("timeout", ended.timed_out)) if count}


def printed(tmp_path: Path, capsys: pytest.CaptureFixture[str], reading: Reading, by: ChangeRule) -> str:
    root, path = finished_trial(tmp_path, reading, by)
    ran = run_paid(Paid(), root, ALL_KEYS, capsys, str(path))
    assert ran.code in (0, 1), ran.after
    return ran.after


def line_of(text: str, change: str, measure: str) -> str:
    """The line that ``text`` has for ``measure`` under the word of ``change``."""
    lines = [line for line in parts(text, ["slim", "terse"])[change].splitlines() if re.match(rf"\s*{measure}\b", line)]
    assert lines, text
    return lines[0]


TIMED_OUT = SideAnswers(answers=40, failed=0, timed_out=3)
FAILED = SideAnswers(answers=40, failed=3, timed_out=0)

BY_THE_TYPICAL_ANSWER = {
    ("slim", "cost"): "  cost: the typical answer is cheaper, -31.0% (-37.0% to -24.0%); in total -12.0% "
    "(-18.0% to -5.0%), $0.1600 -> $0.1408 an answer",
    ("slim", "time"): "  time: the typical answer is faster, -43.0% (-48.0% to -39.0%); in total -8.0% "
    "(-66.0% to +57.0%), 80.0 s -> 73.6 s an answer",
    ("terse", "cost"): "  cost: the typical answer +16.0% (-9.0% to +44.0%); in total +22.0% "
    "(-13.0% to +62.0%), $0.1600 -> $0.1952 an answer",
    ("terse", "time"): "  time: the typical answer -7.0% (-19.0% to +6.0%); in total +33.0% "
    "(-26.0% to +91.0%), 80.0 s -> 106.4 s an answer",
}
BY_THE_TOTAL = {
    **BY_THE_TYPICAL_ANSWER,
    ("slim", "cost"): "  cost: the typical answer -31.0% (-37.0% to -24.0%); in total cheaper, -12.0% "
    "(-18.0% to -5.0%), $0.1600 -> $0.1408 an answer",
    ("slim", "time"): "  time: the typical answer -43.0% (-48.0% to -39.0%); in total faster, -8.0% "
    "(-66.0% to +57.0%), 80.0 s -> 73.6 s an answer",
}
WITHOUT_COST = {
    **BY_THE_TYPICAL_ANSWER,
    ("slim", "cost"): "  cost: the typical answer -31.0% (-37.0% to -24.0%); in total -12.0% "
    "(-18.0% to -5.0%), $0.1600 -> $0.1408 an answer",
}
THE_WINNERS = (
    "  cost: the typical answer -28.0% (-35.0% to -21.0%); in total -11.0% (-23.0% to +1.0%), "
    "$0.1600 -> $0.1424 an answer",
    "  time: the typical answer -41.0% (-52.0% to -27.0%); in total -15.0% (-71.0% to +45.0%), "
    "80.0 s -> 68.0 s an answer",
)


BOTH_OF_SLIM = (("slim", "cost"), ("slim", "time"))
BOTH_OF_TERSE = (("terse", "cost"), ("terse", "time"))


@dataclass(frozen=True)
class Failures:
    """Whose answers failed, what the word was decided on, each line without a word about them, and the ones that also
    give what decided."""

    sides: Mapping[str, SideAnswers]
    decided_on: Literal["typical", "total"]
    plain: Mapping[tuple[str, str], str]
    more: tuple[tuple[str, str], ...] = ()
    measures: tuple[str, ...] = MEASURES


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            Failures({"slim": TIMED_OUT}, "typical", BY_THE_TYPICAL_ANSWER, BOTH_OF_SLIM),
            id="a change's timed out, by the typical answer",
        ),
        pytest.param(
            Failures({"slim": TIMED_OUT}, "total", BY_THE_TOTAL, BOTH_OF_SLIM), id="a change's timed out, by the total"
        ),
        pytest.param(
            Failures({"terse": FAILED}, "typical", BY_THE_TYPICAL_ANSWER, BOTH_OF_TERSE), id="the other change's failed"
        ),
        pytest.param(
            Failures({TODAY: TIMED_OUT}, "typical", BY_THE_TYPICAL_ANSWER, (*BOTH_OF_SLIM, *BOTH_OF_TERSE)),
            id="today's timed out, by the typical answer",
        ),
        pytest.param(
            Failures({TODAY: FAILED}, "total", BY_THE_TOTAL, (*BOTH_OF_SLIM, *BOTH_OF_TERSE)),
            id="today's failed, by the total",
        ),
        pytest.param(
            Failures({"slim": TIMED_OUT}, "typical", WITHOUT_COST, (("slim", "time"),), ("quality", "latency_s")),
            id="cost decided nothing",
        ),
        pytest.param(Failures({}, "typical", BY_THE_TYPICAL_ANSWER), id="none, by the typical answer"),
        pytest.param(Failures({}, "total", BY_THE_TOTAL), id="none, by the total"),
    ],
)
def test_a_line_beside_failed_answers_also_gives_what_decided_and_says_that_it_holds_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: Failures
) -> None:
    reading = Told((SLIM, TERSE), winner=WINNER, sides=case.sides)

    text = printed(tmp_path, capsys, reading, rule(*case.measures, time_and_cost=case.decided_on))

    for key, plain in case.plain.items():
        line = line_of(text, *key)
        if key not in case.more:
            assert line == plain
            continue
        where(line, OWN[key])
        assert "failed" in line.lower()
        decided = DECIDED[key]
        if case.decided_on == "typical":
            where(line, decided.typical)
        else:
            assert {decided.today, decided.changed} <= numbers(line), line
            assert line.index(str(decided.today)) < line.index(str(decided.changed)), line
    assert [line for line in THE_WINNERS if line not in text.splitlines()] == []


THE_TOTAL_ROSE = r"(?i)\btotal\b[^\n]*\brose\b"
NOTHING_IS_SHOWN = r"(?i)(?:\bnothing\b|\bnot\b|n't\b)[^\n]*\bshown\b"


@pytest.mark.parametrize("sides", [{}, {"slim": TIMED_OUT}], ids=["none failed", "some timed out"])
@pytest.mark.parametrize(
    "rose", [("time",), ("cost",), ("cost", "time"), ()], ids=["time rose", "cost rose", "both rose", "neither rose"]
)
def test_a_line_says_that_the_total_rose_only_when_that_is_why_nothing_is_shown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], rose: tuple[str, ...], sides: dict[str, SideAnswers]
) -> None:
    """Every total here rose. Only in ``rose`` is the typical answer surely better."""
    risen = replace(SLIM.figures, cost_total=(0.12, 0.05, 0.18), time_total=(0.08, -0.57, 0.66))
    changed = (Changed("slim", "NOT SHOWN", risen), TERSE)
    reading = Told(changed, winner=WINNER, sides=sides, rose=rose)

    text = printed(tmp_path, capsys, reading, rule(time_and_cost="typical"))

    for key in (*BOTH_OF_SLIM, *BOTH_OF_TERSE):
        line = line_of(text, *key)
        says_so = key in [("slim", measure) for measure in rose]
        assert bool(re.search(THE_TOTAL_ROSE, line)) is says_so, line
        assert bool(re.search(NOTHING_IS_SHOWN, line)) is says_so, line
    assert [line for line in THE_WINNERS if line not in text.splitlines()] == []
