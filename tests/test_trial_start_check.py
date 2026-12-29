"""``compare_started``: what the sides of a trial were given when they started, held against today's version. A problem
keeps the trial from being paid for; a note is there to be read."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tests.trial_asking_fakes import change, planned
from tests.trial_fakes import OPUS, SONNET
from webench.trial.plan import TrialPlan
from webench.trial.stand_in import GivenTool
from webench.trial.start_check import Started, compare_started

ALL = ("search", "extract", "web_run")
FEWER = ("search", "web_run")
MORE = (*ALL, "fetch_raw")
ONLY_RESULTS = "it can only act on results"


@dataclass(frozen=True)
class Came:
    """What one side gave one model: tools by name, those of ``reworded`` with another text; or why it didn't start."""

    names: Sequence[str] = ALL
    reworded: tuple[str, ...] = ()
    error: str | None = None


NOTHING = Came(())
BROKEN = Came((), error="no such program: web-router-mcp")
Tools = Mapping[tuple[str, str], Came]
"""By side and model. Whoever isn't named was given ``ALL``."""


def started(plan: TrialPlan, tools: Tools) -> list[Started]:
    found = []
    for side in plan.sides:
        for model in plan.experiment.models:
            came = tools.get((side.side.name, model), Came())
            given = tuple(
                GivenTool(name=name, text=f"What {name} does{', in detail' * (name in came.reworded)}. url: string")
                for name in came.names
            )
            found.append(Started(side=side.side.name, model=model, tools=given, error=came.error))
    assert found
    return found


def today(**fields: Any) -> dict[str, Any]:
    return {"today": {"name": "today", "webrouter": "webrouter[all]==0.20.0", "release": "0.20.0", **fields}}


def faster(**fields: Any) -> dict[str, Any]:
    return {"changes": [change("faster", 21, **fields)]}


TWO_CHANGES = {"changes": [change("faster", 21, drops=["extract"]), change("cheaper", 22)]}


@pytest.mark.parametrize(
    ("fields", "tools", "named"),
    [
        pytest.param({}, {}, None, id="everybody has the same"),
        pytest.param({}, {("today", OPUS): BROKEN}, ("today", OPUS, BROKEN.error), id="today didn't start"),
        pytest.param({}, {("today", SONNET): NOTHING}, ("today", SONNET), id="today was given nothing"),
        pytest.param(
            faster(drops=ALL),
            {("faster", OPUS): BROKEN},
            ("faster", OPUS, BROKEN.error),
            id="the change didn't start, though it may leave everything out",
        ),
        pytest.param(
            faster(drops=ALL),
            {("faster", SONNET): NOTHING},
            ("faster", SONNET),
            id="the change was given nothing, though it may leave everything out",
        ),
        pytest.param(
            faster(drops=ALL), {("faster", SONNET): Came(["search"])}, None, id="all but one left out on purpose"
        ),
        pytest.param({}, {("faster", OPUS): Came(FEWER)}, ("faster", OPUS, "extract"), id="a tool is lost"),
        pytest.param(faster(drops=["extract"]), {("faster", OPUS): Came(FEWER)}, None, id="a tool left out on purpose"),
        pytest.param(
            faster(drops=["search"]),
            {("faster", SONNET): Came(FEWER)},
            ("faster", SONNET, "extract"),
            id="lost, with another left out on purpose",
        ),
        pytest.param(
            TWO_CHANGES,
            {("faster", SONNET): Came(FEWER), ("cheaper", SONNET): Came(FEWER)},
            ("cheaper", SONNET, "extract"),
            id="lost, and left out on purpose by the other change",
        ),
        pytest.param(
            {},
            {("today", OPUS): Came(FEWER), ("faster", OPUS): Came(FEWER)},
            None,
            id="with one of the models neither side has it",
        ),
        pytest.param({}, {("today", SONNET): Came(FEWER)}, None, id="the change has one more"),
        pytest.param(
            today(must_serve=["fetch_raw"]),
            {("today", OPUS): Came(MORE), ("faster", SONNET): Came(MORE), ("faster", OPUS): Came(MORE)},
            ("today", SONNET, "fetch_raw"),
            id="today lacks what it has to serve",
        ),
        pytest.param(today(must_serve=["web_run", "extract"]), {}, None, id="today has what it has to serve"),
        pytest.param(
            faster(must_serve=["fetch_raw"]),
            {("faster", OPUS): Came(MORE)},
            ("faster", SONNET, "fetch_raw"),
            id="the change lacks what it alone has to serve",
        ),
        pytest.param(
            faster(must_serve=["fetch_raw"]),
            {("faster", SONNET): Came(MORE), ("faster", OPUS): Came(MORE)},
            None,
            id="the change has what it alone has to serve",
        ),
    ],
)
def test_a_side_without_the_tools_it_needs_is_a_problem_that_names_it(
    tmp_path: Path, fields: dict[str, Any], tools: Tools, named: tuple[str, ...] | None
) -> None:
    """``named``: what the one problem names, the side and the model first. None: there is no problem."""
    plan = planned(tmp_path, 4, models=(SONNET, OPUS), **fields)

    problems = compare_started(plan, started(plan, tools)).problems

    if named is None:
        assert problems == []
        return
    (problem,) = problems
    assert [name for name in named if name not in problem] == []
    assert (SONNET if named[1] == OPUS else OPUS) not in problem


ADDED, LEFT_OUT = r"\badd(s|ed)\b|\bnew\b|\bgain", r"\bdrop|\blos[et]|\bleft out|\bleaves? out|\bremove|\bno longer"


@pytest.mark.parametrize(
    ("fields", "came", "named", "unsaid"),
    [
        pytest.param({}, Came(MORE), {"fetch_raw"}, LEFT_OUT, id="added"),
        pytest.param(faster(drops=["extract"]), Came(FEWER), {"extract"}, ADDED, id="left out"),
        pytest.param({}, Came(reworded=("extract",)), {"extract"}, f"{ADDED}|{LEFT_OUT}", id="worded differently"),
        pytest.param(
            faster(drops=["extract"]),
            Came((*FEWER, "fetch_raw"), reworded=("web_run",)),
            {"fetch_raw", "extract", "web_run"},
            ONLY_RESULTS,
            id="all three",
        ),
    ],
)
def test_what_a_change_gives_otherwise_than_today_is_noted_and_so_is_a_change_that_reads_the_same(
    tmp_path: Path, fields: dict[str, Any], came: Came, named: set[str], unsaid: str
) -> None:
    """Only the second model is given anything else. ``unsaid``: what no note about it may say, such as that a new tool
    was dropped."""
    plan = planned(tmp_path, 4, models=(SONNET, OPUS), **fields)

    check = compare_started(plan, started(plan, {("faster", OPUS): came}))

    assert check.problems == []
    assert all("faster" in note for note in check.notes)
    (same,) = [note for note in check.notes if SONNET in note]
    assert ONLY_RESULTS in same
    others = [note for note in check.notes if OPUS in note]
    assert len(others) == len(check.notes) - 1 <= len(named)
    assert {name for name in MORE for note in others if re.search(rf"\b{name}\b", note)} == named
    assert not [note for note in others if ONLY_RESULTS in note or re.search(f"(?i){unsaid}", note)]
