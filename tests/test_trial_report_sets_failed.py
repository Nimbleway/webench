"""What the report of a trial with a ``[stop]`` prints beside failed answers: the figures that decided stand in a
change's own lines, and not in those of the first questions or of the others, which decide nothing. The report is made
up, and no two of its figures are the same."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest

from tests.harness_fakes import fake_version
from tests.test_trial_report import SLIM, TERSE
from tests.test_trial_report_failed import DECIDED, FAILED, OWN, TIMED_OUT, Decided, Told
from tests.trial_asking_fakes import change, numbered
from tests.trial_command_fakes import ALL_KEYS, trial_project
from tests.trial_fakes import TODAY, rule
from tests.trial_run_fakes import Figures, Paid, numbers, parts, run_paid, where
from tests.trial_stop_fakes import write_trial
from webench.trial.plan import TrialPlan, plan_trial
from webench.trial.reading import SetLines, SideAnswers, TrialReport

DecidedOn = Literal["typical", "total"]

SETS = {
    "first 16 questions": {
        "slim": Figures(
            quality=(0.19, 0.12, 0.26),
            cost=(-0.33, -0.38, -0.25),
            cost_total=(-0.14, -0.20, -0.06),
            time=(-0.45, -0.51, -0.40),
            time_total=(-0.10, -0.68, 0.55),
        ),
        "terse": Figures(
            quality=(0.03, -0.05, 0.13),
            cost=(0.13, -0.12, 0.46),
            cost_total=(0.24, -0.15, 0.65),
            time=(-0.09, -0.25, 0.10),
            time_total=(0.31, -0.28, 0.93),
        ),
    },
    "other 24 questions": {
        "slim": Figures(
            quality=(0.22, 0.15, 0.31),
            cost=(-0.30, -0.39, -0.23),
            cost_total=(-0.11, -0.22, 0.01),
            time=(-0.41, -0.49, -0.37),
            time_total=(-0.07, -0.64, 0.59),
        ),
        "terse": Figures(
            quality=(0.05, -0.02, 0.10),
            cost=(0.18, -0.07, 0.43),
            cost_total=(0.20, -0.11, 0.60),
            time=(-0.06, -0.16, 0.03),
            time_total=(0.35, -0.23, 0.90),
        ),
    },
}


@dataclass(frozen=True)
class ToldOfBothSets(Told):
    """A reading that also says what every change did on each of ``SETS``."""

    def report(self, plan: TrialPlan) -> TrialReport:
        sets = [
            SetLines(questions=questions, lines=[figures[one.name].lines(one.name) for one in self.changed])
            for questions, figures in zip((16, 24), SETS.values(), strict=True)
        ]
        return super().report(plan).model_copy(update={"sets": sets})


def printed(tmp_path: Path, capsys: pytest.CaptureFixture[str], sides: Mapping[str, SideAnswers], by: DecidedOn) -> str:
    """What the command prints of a trial of 40 questions that went on after the first 16 and was read already."""
    root = trial_project(tmp_path, numbered(40), bars=rule(time_and_cost=by))
    tried = [change(name, minor, best_gain={"latency_s": -0.5}) for name, minor in (("slim", 21), ("terse", 22))]
    path = write_trial(root, stop="after = 16\nunless = { latency_s = -0.05 }", changes=tried, max_usd=100.0)
    plan = plan_trial(root, path, version=fake_version)
    plan.folder.mkdir(parents=True)
    report = ToldOfBothSets((SLIM, TERSE), sides=sides).report(plan)
    (plan.folder / "report.json").write_text(report.model_dump_json())
    ran = run_paid(Paid(), root, ALL_KEYS, capsys, str(path))
    assert ran.code == 1, ran.after
    return ran.after


def line_of(text: str, measure: str) -> str:
    found = re.search(rf"(?m)^\s*{measure}\b.*$", text)
    assert found is not None, text
    return found[0]


def what_decided(decided: Decided, by: DecidedOn) -> set[float]:
    """The verdict's own figures, as a line prints them."""
    if by == "total":
        return {decided.today, decided.changed}
    return {round(100 * abs(share), 1) for share in decided.typical}


@pytest.mark.parametrize(
    ("sides", "by", "beside_failures"),
    [
        pytest.param({TODAY: FAILED}, "typical", ("slim", "terse"), id="today's failed, by the typical answer"),
        pytest.param({TODAY: FAILED}, "total", ("slim", "terse"), id="today's failed, by the total"),
        pytest.param({"slim": TIMED_OUT}, "typical", ("slim",), id="a change's timed out, by the typical answer"),
        pytest.param({"slim": TIMED_OUT}, "total", ("slim",), id="a change's timed out, by the total"),
    ],
)
def test_what_decided_stands_in_a_changes_own_lines_and_not_in_those_of_either_set_of_questions(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    sides: Mapping[str, SideAnswers],
    by: DecidedOn,
    beside_failures: tuple[str, ...],
) -> None:
    text = printed(tmp_path, capsys, sides, by)

    for name, part in parts(text, ["slim", "terse"]).items():
        own, *of_sets = re.split("|".join(SETS), part)
        assert len(of_sets) == 2, text
        for measure in ("cost", "time"):
            decided = what_decided(DECIDED[name, measure], by)
            line = line_of(own, measure)
            where(line, OWN[name, measure])
            assert decided <= numbers(line) if name in beside_failures else not decided & numbers(line), line
            assert ("failed" in line.lower()) is (name in beside_failures), line
            for figures, of_set in zip(SETS.values(), of_sets, strict=True):
                line = line_of(of_set, measure)
                where(line, figures[name].cost if measure == "cost" else figures[name].time)
                assert not decided & numbers(line), line
                assert "failed" not in line.lower(), line
