"""The look at a trial after its first questions, and what a trial says that asked both sets of them. Every answer is
made up, so that what a change gained on each set is known."""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pytest

from tests.fixtures import prompts, web_call
from tests.harness_fakes import fake_version
from tests.trial_asking_fakes import change, numbered
from tests.trial_command_fakes import trial_project
from tests.trial_fakes import LOST, TODAY, Answer, Answers, Effect, experiment, number, one_pass, rule
from tests.trial_run_fakes import Paid, Ran, headings, named_after, named_before, parts, run_paid, where
from tests.trial_stop_fakes import write_trial
from webench.change.rule import ChangeRule
from webench.change.verdict import Word
from webench.trial.look import first_look
from webench.trial.plan import plan_trial
from webench.trial.reading import Lines, TrialReport, read_trial
from webench.validation.changes import Change

SAME = Effect()
EITHER = {"total_cost_usd": -0.05, "latency_s": -0.05}
LESS_TIME = {"latency_s": -0.05}
BETTER = {"quality": 0.03}
DecidedOn = Literal["typical", "total"]


def quick_rule(decided_on: DecidedOn) -> ChangeRule:
    """With as few swaps and resamples as three changes on three measures may rest on."""
    return rule(time_and_cost=decided_on, alpha=0.1, swaps=9_000, floor_chance=0.1, resamples=1_000)


def answer(effect: Effect, *, size: float = 1.0, priced: bool = True) -> Answer:
    """Today's version takes 43 s and $0.11 for a question of size 1, for a quality of 0.4. In floating point, exactly
    5% less than these can come out a hair less than 5%."""
    web_usd = 0.03 * size * effect.cost if priced else None
    return Answer(
        quality=0.4 + effect.quality,
        seconds=43 * size * effect.time,
        model_usd=0.08 * size * effect.cost,
        calls=(web_call(cost=web_usd),),
    )


# --- the look -------------------------------------------------------------------------------------------------------

GIANT = 10


@dataclass(frozen=True)
class First:
    """What each change does to the first ten questions, and what the look makes of it. ``gained`` is None where the
    figure depends on what a typical answer is taken to be."""

    changes: Mapping[str, Effect]
    goes_on: bool
    gained: Mapping[str, Mapping[str, float | None]] | None
    unless: Mapping[str, float] = field(default_factory=lambda: EITHER)
    decided_on: DecidedOn = "total"
    giant: Effect | None = None  # what ``ash`` does to the tenth question, then a hundred times as large as the others
    second_pass: Mapping[str, Effect] | None = None
    unpriced: Collection[tuple[str, int]] = ()  # the sides and questions of web calls without a known price
    left_out: Mapping[str, int] = field(default_factory=dict)  # by measure, of ``ash``; none of the others
    others: Effect | Literal["lost"] | None = None  # what became of four more questions on the changes' sides

    def answers(self, changes: Mapping[str, Effect]) -> Answers:
        def answers(side: str, model: str, question: str) -> Answer:
            n = number(question)
            effect = changes.get(side, SAME)
            size = 1 + 0.15 * (n % 5)
            if n == GIANT and self.giant is not None:
                size, effect = 100, self.giant if side == "ash" else SAME
            if n > 10 and side != TODAY:
                if self.others == "lost":
                    return LOST
                effect = self.others or SAME
            return answer(effect, size=size, priced=(side, n) not in self.unpriced)

        return answers


def cost_and_time(cost: float | None, time: float | None) -> dict[str, float | None]:
    return {"total_cost_usd": cost, "latency_s": time}


@pytest.mark.parametrize(
    "first",
    [
        pytest.param(
            First({"ash": Effect(cost=0.96, time=0.94)}, True, {"ash": cost_and_time(-0.04, -0.06)}),
            id="cost 4% lower and time 6% lower",
        ),
        pytest.param(
            First({"ash": Effect(cost=0.95)}, True, {"ash": cost_and_time(-0.05, 0)}), id="cost exactly 5% lower"
        ),
        pytest.param(
            First({"ash": Effect(time=0.95)}, True, {"ash": cost_and_time(0, -0.05)}), id="time exactly 5% lower"
        ),
        pytest.param(
            First({"ash": Effect(time=0.95)}, True, {"ash": cost_and_time(0, -0.05)}, decided_on="typical"),
            id="the typical time exactly 5% lower",
        ),
        pytest.param(
            First({"ash": Effect(cost=0.96, time=0.96)}, False, {"ash": cost_and_time(-0.04, -0.04)}),
            id="cost 4% lower and time 4% lower",
        ),
        pytest.param(
            First({"ash": Effect(cost=0.9501, time=0.9501)}, False, {"ash": cost_and_time(-0.0499, -0.0499)}),
            id="just below in both",
        ),
        pytest.param(
            First({"ash": Effect(cost=1.06, time=1.06)}, False, {"ash": cost_and_time(0.06, 0.06)}),
            id="as far off the wrong way",
        ),
        pytest.param(
            First({"ash": Effect(quality=0.03, time=0.5)}, True, {"ash": {"quality": 0.03}}, unless=BETTER),
            id="quality exactly 0.03 higher",
        ),
        pytest.param(
            First({"ash": Effect(quality=0.0299, time=0.5)}, False, {"ash": {"quality": 0.0299}}, unless=BETTER),
            id="quality just below, and a gain nobody asked for",
        ),
        pytest.param(
            First({"ash": Effect(quality=-0.04)}, False, {"ash": {"quality": -0.04}}, unless=BETTER),
            id="quality as far off the wrong way",
        ),
        pytest.param(
            First(
                {"ash": Effect(time=0.94), "birch": Effect(cost=1.2)},
                True,
                {"ash": cost_and_time(0, -0.06), "birch": cost_and_time(0.2, 0)},
            ),
            id="only the first of two changes",
        ),
        pytest.param(
            First(
                {"ash": Effect(time=1.2), "birch": Effect(cost=0.94)},
                True,
                {"ash": cost_and_time(0, 0.2), "birch": cost_and_time(-0.06, 0)},
            ),
            id="only the second of two changes",
        ),
        pytest.param(
            First(
                {"ash": Effect(time=0.96), "birch": Effect(cost=0.96)},
                False,
                {"ash": cost_and_time(0, -0.04), "birch": cost_and_time(-0.04, 0)},
            ),
            id="neither of two changes",
        ),
        pytest.param(
            First({"ash": SAME}, True, {"ash": cost_and_time(0, -0.06)}, second_pass={"ash": Effect(time=0.88)}),
            id="over both times the questions were asked",
        ),
        pytest.param(
            First(
                {"ash": Effect(cost=0.96)},
                False,
                {"ash": cost_and_time(-0.04, 0)},
                unpriced=[("ash", 3)],
                left_out={"total_cost_usd": 1},
            ),
            id="cost 4% lower where it is known, and one of the change's isn't",
        ),
        pytest.param(
            First(
                {"ash": Effect(cost=0.94)},
                True,
                {"ash": cost_and_time(-0.06, 0)},
                unpriced=[(TODAY, 3), ("ash", 3), ("ash", 8)],
                left_out={"total_cost_usd": 2},
            ),
            id="cost 6% lower where it is known, and two questions' isn't",
        ),
        pytest.param(
            First(
                {"ash": SAME},
                False,
                {"ash": cost_and_time(0, 0)},
                decided_on="typical",
                unpriced=[(TODAY, n) for n in range(1, 6)],
                left_out={"total_cost_usd": 5},
            ),
            id="a typical cost known for just half of the questions",
        ),
        pytest.param(
            First(
                {"ash": SAME},
                True,
                {"ash": cost_and_time(None, 0)},
                unpriced=[("ash", n) for n in range(1, 7)],
                left_out={"total_cost_usd": 6},
            ),
            id="a cost known for fewer than half of the questions, which can't be told",
        ),
        pytest.param(
            First({"ash": SAME}, False, {"ash": {"latency_s": 0}}, unless=LESS_TIME, unpriced=[("ash", 3)]),
            id="a cost that isn't known, and that nobody asked for",
        ),
        pytest.param(First({"ash": SAME}, True, None, giant=Effect(cost=0.8, time=0.8)), id="the total gains"),
        pytest.param(
            First({"ash": SAME}, False, None, giant=Effect(cost=0.8, time=0.8), decided_on="typical"),
            id="only the total gains, and the typical answer decides",
        ),
        pytest.param(
            First({"ash": Effect(cost=0.9, time=0.9)}, True, None, giant=SAME, decided_on="typical"),
            id="the typical answer gains",
        ),
        pytest.param(
            First({"ash": Effect(cost=0.9, time=0.9)}, False, None, giant=SAME),
            id="only the typical answer gains, and the total decides",
        ),
        pytest.param(
            First({"ash": SAME}, False, {"ash": cost_and_time(0, 0)}, others=Effect(cost=0.2, time=0.2)),
            id="only later questions gain",
        ),
        pytest.param(
            First({"ash": Effect(time=0.94)}, True, {"ash": cost_and_time(0, -0.06)}, others=Effect(time=3)),
            id="later questions lose it all",
        ),
        pytest.param(
            First({"ash": Effect(time=0.94)}, True, {"ash": cost_and_time(0, -0.06)}, others="lost"),
            id="later answers were lost",
        ),
    ],
)
def test_a_trial_goes_on_when_a_change_gained_what_was_asked_in_one_measure_of_the_first_questions(
    tmp_path: Path, first: First
) -> None:
    by_pass = [first.changes] if first.second_pass is None else [first.changes, first.second_pass]
    trial = experiment(
        dict.fromkeys(first.changes, {"latency_s": -0.9}),
        repeats=len(by_pass),
        stop={"after": 10, "unless": dict(first.unless)},
    )
    asked = prompts(10 if first.others is None else 14)
    passes = [
        one_pass(tmp_path / f"pass-{n}", trial, asked, first.answers(changes)) for n, changes in enumerate(by_pass)
    ]

    look = first_look(passes, trial, quick_rule(first.decided_on), {f"q{n}" for n in range(1, 11)})

    assert look.goes_on is first.goes_on
    assert look.questions == 10
    assert look.gained.keys() == first.changes.keys()
    for name, gained in (first.gained or {}).items():
        assert look.gained[name] == pytest.approx(gained, abs=1e-9), name
    nothing = dict.fromkeys(first.unless, 0)
    assert look.left_out == {name: nothing for name in first.changes} | {"ash": nothing | dict(first.left_out)}


# --- a trial that asked both sets -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class BothSets:
    """What each change does to the first questions and to the others, whose last one is ``last_size`` times as large
    as the rest."""

    first: Mapping[str, Effect]
    others: Mapping[str, Effect]
    questions: tuple[int, int] = (12, 4)
    unless: Mapping[str, float] = field(default_factory=lambda: EITHER)
    decided_on: DecidedOn = "total"
    last: Effect | None = None  # what ``ash`` does to the last question, then a hundred times as large as the others
    unpriced: Collection[tuple[str, int]] = ()

    def answers(self, side: str, model: str, question: str) -> Answer:
        n = number(question)
        effect = (self.first if n <= self.questions[0] else self.others).get(side, SAME)
        size = 1.0
        if n == sum(self.questions) and self.last is not None:
            size, effect = 100, self.last if side == "ash" else SAME
        return answer(effect, size=size, priced=(side, n) not in self.unpriced)


def read_and_printed(tmp_path: Path, capsys: pytest.CaptureFixture[str], asked: BothSets) -> tuple[TrialReport, Ran]:
    """What ``read_trial`` says of the trial, and how the command prints that report."""
    after, others = asked.questions
    root = trial_project(tmp_path, numbered(after + others), bars=quick_rule(asked.decided_on))
    tried = [change(name, 21 + n, best_gain={"latency_s": -0.9}) for n, name in enumerate(asked.first)]
    unless = ", ".join(f"{measure} = {gain}" for measure, gain in asked.unless.items())
    path = write_trial(root, stop=f"after = {after}\nunless = {{ {unless} }}", changes=tried)
    plan = plan_trial(root, path, version=fake_version)
    folder = one_pass(tmp_path / "pass-1", plan.experiment, plan.prompts, asked.answers)

    report = read_trial([folder], plan.experiment, plan.rule, first={f"q{n}" for n in range(1, after + 1)})

    plan.folder.mkdir(parents=True)
    (plan.folder / "report.json").write_text(report.model_dump_json())
    return report, run_paid(Paid(), root, {}, capsys, str(path))


def words(report: TrialReport) -> dict[str, Word]:
    return {one.contrast.removesuffix(f" vs {TODAY}"): one.word for one in report.verdicts}


def present(change: Change | None) -> Change:
    assert change is not None
    return change


Figures = Mapping[str, float]
FIRST, OTHERS = "first 4 questions", "other 12 questions"
GAINED: Mapping[str, Mapping[str, Figures]] = {
    FIRST: {
        "ash": {"quality": 0.04, "cost": -0.10, "time": -0.20},
        "birch": {"quality": -0.03, "cost": -0.06, "time": -0.60},
    },
    OTHERS: {
        "ash": {"quality": 0.08, "cost": -0.30, "time": -0.40},
        "birch": {"quality": 0.01, "cost": 0.02, "time": 0.20},
    },
}


def assert_gained_alike(lines: Lines, questions: int, gained: Figures) -> None:
    """Every one of the ``questions`` gained the same, so the ranges leave no doubt."""
    cost, time = present(lines.cost), present(lines.time)
    assert (lines.quality.n, cost.questions, time.questions) == (questions,) * 3
    assert (lines.quality.mean_diff, *lines.quality.ci95) == pytest.approx((gained["quality"],) * 3)
    for share, figure in ((cost, gained["cost"]), (time, gained["time"])):
        for one in (share.total, share.typical):
            assert (one.change, *one.ci95) == pytest.approx((figure,) * 3)


def test_the_word_comes_from_all_questions_and_both_sets_are_shown_apart(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``ash`` gains on both sets, on the second one more. ``birch`` loses on every question of the second set, which
    alone would drop it, just what it gained on the first."""
    asked = BothSets(
        first={"ash": Effect(0.04, cost=0.9, time=0.8), "birch": Effect(-0.03, cost=0.94, time=0.4)},
        others={"ash": Effect(0.08, cost=0.7, time=0.6), "birch": Effect(0.01, cost=1.02, time=1.2)},
        questions=(4, 12),
    )

    report, ran = read_and_printed(tmp_path, capsys, asked)

    assert words(report) == {"ash": "KEEP", "birch": "NOT SHOWN"}
    assert [one.questions for one in report.verdicts] == [16, 16]
    ash, birch = report.lines
    assert (ash.quality.mean_diff, birch.quality.mean_diff) == pytest.approx((0.07, 0.0))
    assert (present(ash.cost).total.change, present(birch.cost).total.change) == pytest.approx((-0.25, 0.0))
    assert (present(ash.time).total.change, present(birch.time).total.change) == pytest.approx((-0.35, 0.0))

    assert [one.questions for one in report.sets] == [4, 12]
    for one, gained in zip(report.sets, GAINED.values(), strict=True):
        assert [lines.name for lines in one.lines] == ["ash", "birch"]
        for lines in one.lines:
            assert_gained_alike(lines, one.questions, gained[lines.name])

    text = ran.after
    assert {name: word for name, (word, _) in headings(text, ["ash", "birch"]).items()} == words(report)
    for named, gained in GAINED.items():
        for name, figures in gained.items():
            for measure, figure in figures.items():
                at = where(text, (figure,) * 3)
                assert named_before(text, at, FIRST, OTHERS) == named, text
                assert named_before(text, at, "ash", "birch") == name, text
                assert named_before(text, at, "quality", "cost", "time") == measure, text


def test_the_report_of_a_trial_that_went_on_keeps_what_its_first_questions_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """On the other questions the change does the opposite."""
    asked = BothSets(
        first={"ash": Effect(cost=0.96, time=0.9)},
        others={"ash": Effect(cost=1.3, time=1.4)},
        questions=(8, 8),
        unpriced=[("ash", 3), ("ash", 12)],
    )

    report, ran = read_and_printed(tmp_path, capsys, asked)

    assert report.look is not None
    assert (report.look.questions, report.look.goes_on) == (8, True)
    assert report.look.gained == {"ash": pytest.approx(cost_and_time(-0.04, -0.1))}
    assert report.look.left_out == {"ash": cost_and_time(1, 0)}
    assert report.look.enough == {"ash": ["latency_s"]}
    assert [one.questions for one in report.verdicts] == [16]
    assert "it stopped after" not in ran.after


FASTER, SLOWER = Effect(time=0.6), Effect(time=1.5)
A_LEAD = "a lead, not a KEEP"


@pytest.mark.parametrize(
    ("asked", "expected", "leads"),
    [
        pytest.param(
            BothSets({"ash": FASTER}, {"ash": Effect(cost=0.951)}),
            {"ash": "NOT SHOWN"},
            ["ash"],
            id="cost 4.9% lower and time the same",
        ),
        pytest.param(
            BothSets({"ash": FASTER}, {"ash": Effect(cost=0.95)}), {"ash": "KEEP"}, [], id="cost exactly 5% lower"
        ),
        pytest.param(
            BothSets({"ash": FASTER}, {"ash": Effect(time=0.95)}), {"ash": "KEEP"}, [], id="time exactly 5% lower"
        ),
        pytest.param(
            BothSets({"ash": FASTER}, {"ash": Effect(cost=0.9501, time=0.9501)}),
            {"ash": "NOT SHOWN"},
            ["ash"],
            id="just below in both",
        ),
        pytest.param(
            BothSets({"ash": FASTER}, {"ash": Effect(quality=0.0299, time=0.6)}, unless=BETTER),
            {"ash": "NOT SHOWN"},
            ["ash"],
            id="quality just below, and a gain nobody asked for",
        ),
        pytest.param(
            BothSets({"ash": FASTER}, {"ash": Effect(quality=0.03)}, unless=BETTER),
            {"ash": "KEEP"},
            [],
            id="quality exactly 0.03 higher",
        ),
        pytest.param(
            BothSets({"ash": FASTER}, {"ash": SAME}, unpriced=[("ash", 14)]),
            {"ash": "NOT SHOWN"},
            ["ash"],
            id="the same cost where it is known, and one isn't",
        ),
        pytest.param(
            BothSets({"ash": FASTER}, {"ash": SAME}, unpriced=[("ash", 14), ("ash", 15), (TODAY, 16)]),
            {"ash": "KEEP"},
            [],
            id="a cost known for fewer than half of the questions, which can't be told",
        ),
        pytest.param(
            BothSets({"ash": FASTER}, {"ash": SAME}, unless=LESS_TIME, unpriced=[("ash", 14)]),
            {"ash": "NOT SHOWN"},
            ["ash"],
            id="a cost that isn't known, and that nobody asked for",
        ),
        pytest.param(BothSets({"ash": SLOWER}, {"ash": SAME}), {"ash": "DROP"}, [], id="dropped"),
        pytest.param(BothSets({"ash": SAME}, {"ash": SAME}), {"ash": "NOT SHOWN"}, [], id="nothing gained at all"),
        pytest.param(
            BothSets({"ash": FASTER}, {"ash": Effect(time=0.9)}, last=SAME, decided_on="typical"),
            {"ash": "KEEP"},
            [],
            id="the typical answer gains, and it decides",
        ),
        pytest.param(
            BothSets({"ash": FASTER}, {"ash": Effect(time=0.9)}, last=SAME),
            {"ash": "NOT SHOWN"},
            ["ash"],
            id="only the typical answer gains, and the total decides",
        ),
        pytest.param(
            BothSets(
                {"ash": FASTER, "birch": FASTER, "cedar": SLOWER},
                {"ash": SAME, "birch": Effect(time=0.94), "cedar": SAME},
            ),
            {"ash": "NOT SHOWN", "birch": "KEEP", "cedar": "DROP"},
            ["ash"],
            id="one lead of three changes",
        ),
    ],
)
def test_a_change_that_gains_only_on_the_first_questions_is_a_lead_and_not_kept(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], asked: BothSets, expected: dict[str, Word], leads: Sequence[str]
) -> None:
    report, ran = read_and_printed(tmp_path, capsys, asked)

    assert words(report) == expected
    assert report.leads == leads
    assert [one.questions for one in report.sets] == [12, 4]

    text = ran.after
    assert ran.code == (0 if {*expected.values()} == {"KEEP"} else 1), text
    assert {name: word for name, (word, _) in headings(text, [*expected]).items()} == expected
    said = [match.start() for match in re.finditer(A_LEAD, text)]
    assert len(said) == len(leads), text
    for at, name in zip(said, leads, strict=True):
        rest_of_line = text[at:].partition("\n")[0]
        assert name in (named_before(text, at, *expected), named_after(rest_of_line, 0, *expected)), text
    for name, part in parts(text, [*expected]).items():
        next_build = re.findall(r"(?i)next build", part)
        assert len(next_build) == (1 if expected[name] == "KEEP" else 0), text
