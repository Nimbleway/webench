"""``compare_started``: a side whose tools' texts send the assistant to a tool that this side doesn't have."""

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

ALL = ("search", "extract", "web_run", "site_map")
MORE = (*ALL, "fetch_raw")
NO_SEARCH = ("extract", "web_run", "site_map")
Texts = Mapping[tuple[str, str], str]
"""What a tool of a side says, by both of their names. The others say nothing of any tool."""


@dataclass(frozen=True)
class Named:
    """What one problem names. ``by``: the tools whose texts name the ``missing`` one."""

    side: str
    model: str
    missing: str
    by: tuple[str, ...]

    def is_in(self, problem: str) -> bool:
        others = {"web_run", "site_map", "fetch_raw"} - {self.missing, *self.by}
        other_model = SONNET if self.model == OPUS else OPUS
        return all(name in problem for name in (self.side, self.model, self.missing, *self.by)) and not any(
            name in problem for name in (*others, other_model)
        )


def with_both(side: str, missing: str, *by: str) -> tuple[Named, ...]:
    return tuple(Named(side, model, missing, by) for model in (SONNET, OPUS))


@dataclass(frozen=True)
class Given:
    """What the sides of a trial have, by side or by side and model (whoever isn't there has ``ALL``), the texts that
    make a problem of it, and texts that don't."""

    has: Mapping[str | tuple[str, str], Sequence[str]]
    says: Texts
    problems: tuple[Named, ...]
    harmless: Texts
    drops: tuple[str, ...] = ()
    more_changes: tuple[dict[str, Any], ...] = ()

    def started(self, plan: TrialPlan, texts: Texts) -> list[Started]:
        found = []
        for side in (one.side.name for one in plan.sides):
            for model in plan.experiment.models:
                names = self.has.get((side, model), self.has.get(side, ALL))
                tools = tuple(GivenTool(name=name, text=texts.get((side, name), "Runs. url: string")) for name in names)
                found.append(Started(side=side, model=model, tools=tools))
        return found


def left_out(tool: str, *, says: str, harmless: str) -> Given:
    """The change leaves ``tool`` out on purpose, and its ``web_run`` says ``says``."""
    return Given(
        has={"today": MORE, "faster": [name for name in MORE if name != tool]},
        says={("faster", "web_run"): says},
        problems=with_both("faster", tool, "web_run"),
        harmless={("faster", "web_run"): harmless},
        drops=(tool,),
    )


@pytest.mark.parametrize(
    "given",
    [
        pytest.param(
            left_out(
                "fetch_raw",
                says="A result may be cut: call fetch_raw with its handle.",
                harmless="A result may be cut: call fetch_raw_page with its handle, or prefetch_raw before.",
            ),
            id="left out on purpose, inside a longer name or not",
        ),
        pytest.param(
            Given(
                has={"faster": MORE},
                says={("today", "web_run"): "`fetch_raw` returns the rest."},
                problems=with_both("today", "fetch_raw", "web_run"),
                harmless={("faster", "web_run"): "`fetch_raw` returns the rest."},
            ),
            id="today's side, or the side that has it",
        ),
        pytest.param(
            Given(
                has={"faster": MORE},
                says={("cheaper", "extract"): "The rest comes from fetch_raw."},
                problems=with_both("cheaper", "fetch_raw", "extract"),
                harmless={("faster", "extract"): "The rest comes from fetch_raw."},
                more_changes=(change("cheaper", 22),),
            ),
            id="only another change has it",
        ),
        pytest.param(
            Given(
                has={("faster", SONNET): MORE},
                says={("today", "web_run"): "Ask fetch_raw, then go on."},
                problems=(Named("today", SONNET, "fetch_raw", ("web_run",)),),
                harmless={("today", "web_run"): "Ask web_run again, then go on."},
            ),
            id="with one of the models no side has it",
        ),
        pytest.param(
            Given(
                has={"faster": MORE},
                says={
                    ("today", "web_run"): "fetch_raw(handle) returns the rest.",
                    ("today", "extract"): "Cut pages: see `fetch_raw`.",
                },
                problems=with_both("today", "fetch_raw", "extract", "web_run"),
                harmless={("today", "web_run"): "Give `extract` the pages that `search` found, or use site_map."},
            ),
            id="two tools name it, or name only tools of their own side",
        ),
        pytest.param(
            Given(
                has={"today": MORE, "faster": NO_SEARCH},
                says={("faster", "web_run"): "Use `search` before it.", ("faster", "site_map"): "Not for fetch_raw."},
                problems=(*with_both("faster", "search", "web_run"), *with_both("faster", "fetch_raw", "site_map")),
                harmless={},
                drops=("search", "fetch_raw"),
            ),
            id="two are missing",
        ),
        pytest.param(
            left_out("search", says="Use `search` first.", harmless="Use it to search the web."),
            id="an ordinary word in backticks",
        ),
        pytest.param(
            left_out("search", says='Use "search" first.', harmless="Search first, then read. Never search twice."),
            id="an ordinary word in double quotes",
        ),
        pytest.param(
            left_out("search", says="Use 'search' first.", harmless="The site's search isn't used."),
            id="an ordinary word in single quotes, or between two apostrophes",
        ),
        pytest.param(
            left_out("extract", says="Give the pages to `extract`.", harmless="Give the pages to `extractor`."),
            id="another ordinary word, or a longer one in backticks",
        ),
    ],
)
def test_a_text_that_names_a_tool_only_another_side_has_is_a_problem(tmp_path: Path, given: Given) -> None:
    changes = [change("faster", 21, drops=list(given.drops)), *given.more_changes]
    plan = planned(tmp_path, 4, models=(SONNET, OPUS), changes=changes)

    problems = compare_started(plan, given.started(plan, given.says)).problems

    assert len(problems) == len(given.problems), problems
    assert [named for named in given.problems if not any(named.is_in(problem) for problem in problems)] == [], problems
    assert compare_started(plan, given.started(plan, given.harmless)).problems == []
