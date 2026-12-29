"""A trial that may stop after its first questions: which ``[stop]`` it takes, in which order it asks, and what its
printed plan says about it."""

import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tests.harness_fakes import fake_version
from tests.trial_asking_fakes import Asking, change, numbered, project, rows
from tests.trial_command_fakes import ALL_KEYS, Before, amounts, run_try, trial_project
from tests.trial_fakes import OPUS, SONNET, TODAY, rule
from tests.trial_run_fakes import Made, Paid, PaidApi, numbers, run_paid, said
from tests.trial_stop_fakes import ASH, write_trial
from webench.errors import InvalidExperiment
from webench.trial.experiment import load_experiment
from webench.trial.plan import TrialPlan, plan_trial

LESS_TIME = "unless = { latency_s = -0.05 }"
Read = Callable[[Path, Path], object]


def loaded(root: Path, path: Path) -> object:
    return load_experiment(path)


def planned(root: Path, path: Path) -> TrialPlan:
    return plan_trial(root, path, version=fake_version)


@dataclass(frozen=True)
class Stops:
    """What stands under ``[stop]``, and which of the suite's 110 questions the trial asks."""

    after: int = 55
    unless: str = "{ total_cost_usd = -0.05, latency_s = -0.05 }"
    fields: dict[str, Any] = field(default_factory=dict)

    def written(self, root: Path) -> Path:
        return write_trial(root, stop=f"after = {self.after}\nunless = {self.unless}", **self.fields)


@pytest.mark.parametrize(
    ("read", "refused", "taken", "named"),
    [
        pytest.param(loaded, Stops(unless="{}"), Stops(), {"unless"}, id="nothing to gain"),
        pytest.param(
            loaded, Stops(unless="{ latency_s = 0 }"), Stops(unless="{ latency_s = -0.001 }"), {"unless"}, id="0"
        ),
        pytest.param(
            loaded,
            Stops(unless="{ total_cost_usd = 0.05 }"),
            Stops(unless="{ total_cost_usd = -0.05 }"),
            {"unless"},
            id="a cost that rises",
        ),
        pytest.param(
            loaded,
            Stops(unless="{ quality = -0.02 }"),
            Stops(unless="{ quality = 0.02 }"),
            {"unless"},
            id="a quality that falls",
        ),
        pytest.param(
            loaded,
            Stops(unless="{ total_cost_usd = -0.05, latency_s = 0.05 }"),
            Stops(),
            {"unless"},
            id="one gain of two is none",
        ),
        pytest.param(
            loaded,
            Stops(unless="{ latency_s = -1 }"),
            Stops(unless="{ latency_s = -0.999 }"),
            {"unless"},
            id="a share of -1",
        ),
        pytest.param(loaded, Stops(after=0), Stops(after=1), {"after"}, id="after no question"),
        pytest.param(planned, Stops(after=110), Stops(after=109), {"110"}, id="after all of the suite"),
        pytest.param(planned, Stops(after=111), Stops(after=109), {"111", "110"}, id="after more than there are"),
        pytest.param(planned, Stops(fields={"limit": 55}), Stops(), {"55"}, id="after all of the 55 it asks"),
        pytest.param(
            planned, Stops(fields={"limit": 55}), Stops(fields={"limit": 56}), {"55"}, id="one question is left"
        ),
    ],
)
def test_a_stop_that_cant_be_carried_out_is_refused_and_the_nearest_one_that_can_is_taken(
    tmp_path: Path, read: Read, refused: Stops, taken: Stops, named: set[str]
) -> None:
    root = project(tmp_path, numbered(110))
    assert read(root, taken.written(root))
    path = refused.written(root)
    with pytest.raises(InvalidExperiment) as error:
        read(root, path)
    assert str(error.value).startswith(str(path))
    says = str(error.value).replace(str(path), "")
    assert named <= set(re.findall(r"\w+", says)), says


def kinds(name: str, **count: int) -> list[dict[str, str]]:
    """So many questions of each kind, one kind after the other."""
    return [row for tool, n in count.items() for row in rows(*(f"{name}-{tool}-{i}" for i in range(n)), tool=tool)]


FIRST_120 = kinds("first", search=60, research=40, extract=20)
OTHER_80 = kinds("other", extract=40, search=20, research=20)


def test_the_first_questions_are_asked_every_time_before_any_other_and_each_set_mixes_its_kinds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A block is judged before the next one is asked, so the questions of a block are those that came with equally many
    answers judged. Without a ``[stop]`` the blocks are those that were asked before there was one."""
    root = trial_project(tmp_path, numbered(12), bars=rule(swaps=12_000))
    path = write_trial(root, stop=f"after = 6\n{LESS_TIME}", at_once=4, repeats=2)
    blocks: defaultdict[int, Counter[str]] = defaultdict(Counter)

    def made(asking: Asking) -> Made:
        blocks[len(paid.judge.scored)][asking.question] += 1
        return Made(seconds=60.0 if asking.side == TODAY else 36.0)

    paid = Paid(made)
    ran = run_paid(paid, root, ALL_KEYS, capsys, str(path))

    assert ran.code in (0, 1), ran.after
    assert [len(block) for block in blocks.values()] == [4, 2, 4, 2, 4, 2, 4, 2]
    assert all(set(block.values()) == {2} for block in blocks.values())  # both sides
    one, two, three, four, five, six, seven, eight = (set(block) for block in blocks.values())
    assert one | two == three | four == {"q1", "q2", "q3", "q4", "q5", "q6"}
    assert five | six == seven | eight == {"q7", "q8", "q9", "q10", "q11", "q12"}

    (tmp_path / "plain").mkdir()
    root = project(tmp_path / "plain", numbered(12))
    plain = planned(root, write_trial(root, at_once=4, repeats=2))
    assert plain.first_blocks == 0
    assert [[prompt.id for prompt in block] for block in plain.blocks] == [
        ["q2", "q10", "q9", "q6"],
        ["q11", "q3", "q4", "q8"],
        ["q5", "q1", "q12", "q7"],
    ]

    (tmp_path / "mixed").mkdir()
    root = project(tmp_path / "mixed", [*FIRST_120, *OTHER_80])
    orders = set()
    for seed in range(16):
        plan = planned(root, write_trial(root, stop=f"after = 120\n{LESS_TIME}", at_once=4, seed=seed))
        assert (plan.first_blocks, len(plan.blocks)) == (30, 50)
        assert {prompt.id for block in plan.blocks[:30] for prompt in block} == {row["id"] for row in FIRST_120}
        first = Counter(prompt.vertical for block in plan.blocks[:15] for prompt in block)
        assert first == pytest.approx({"search": 30, "research": 20, "extract": 10}, abs=2)
        second = Counter(prompt.vertical for block in plan.blocks[30:40] for prompt in block)
        assert second == pytest.approx({"extract": 20, "search": 10, "research": 10}, abs=2)
        orders.add(tuple(prompt.id for block in plan.blocks for prompt in block))
    assert len(orders) == 16


@dataclass(frozen=True)
class MayStop:
    """A trial of 12 questions that may stop, and what its plan says about that."""

    stop: str
    fields: dict[str, Any]
    counted: set[float]  # the questions and the answers up to there
    usd: float
    gains: tuple[str, ...]  # a pattern for each measure and for what has to be gained in it


@pytest.mark.parametrize(
    "trial",
    [
        pytest.param(
            # 60 answers, half of them at $0.10 and half at $0.30, each judged for $0.04 and $0.06.
            MayStop(
                stop="after = 5\nunless = { total_cost_usd = -0.07, latency_s = -0.13 }",
                fields={
                    "changes": [ASH, change("birch", 22, best_gain={"latency_s": -0.5})],
                    "models": (SONNET, OPUS),
                    "repeats": 2,
                    "judge_web_usd": 0.06,
                },
                counted={5, 60},
                usd=18.00,
                gains=(r"cost", r"(?<![\d.])(?:7(?:\.0+)?\s?%|0\.07)", r"time|latency", r"13(?:\.0+)?\s?%|0\.13"),
            ),
            id="two measures, two changes, two models, twice",
        ),
        pytest.param(
            MayStop(
                stop="after = 7\nunless = { quality = 0.03 }",
                fields={},
                counted={7, 14},
                usd=1.96,
                gains=(r"quality", r"(?<![\d.])(?:0\.03|3(?:\.0+)?\s?(?:%|points))"),
            ),
            id="one measure, one change, one model, once",
        ),
    ],
)
def test_the_plan_has_one_more_line_that_says_where_the_trial_may_stop(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], trial: MayStop
) -> None:
    dearer = Before(today_usd=(0.25, 0.05), changed_usd=(0.25, 0.05), model=OPUS)
    root = trial_project(tmp_path, numbered(12), Before(), dearer)

    def plan_with(stop: str) -> list[str]:
        path = write_trial(root, stop=stop, **trial.fields)
        return said(run_try(PaidApi(Paid()), root, {}, capsys, str(path), "--dry-run").text)

    without, printed = plan_with(""), plan_with(trial.stop)

    assert len(printed) == len(without) + 1, printed
    (line,) = [line for line in printed if line not in without]
    assert numbers(line) >= trial.counted, line
    assert trial.usd in amounts(line), line
    assert [gain for gain in trial.gains if not re.search(f"(?i){gain}", line)] == [], line
