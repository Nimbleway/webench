"""The free check before a trial is paid for: every side starts as it will in the paid run, and the tools the assistant
gets from it are compared with today's."""

import re
from collections.abc import Iterable, Mapping, Sequence, Set

from webench.models import Record
from webench.trial.experiment import Side
from webench.trial.plan import TrialPlan
from webench.trial.stand_in import GivenTool


class Started(Record):
    """What one side gave one model."""

    side: str
    model: str
    tools: tuple[GivenTool, ...]
    error: str | None = None  # why it didn't start


class StartCheck(Record):
    problems: list[str]  # the trial must not be paid for
    notes: list[str]  # to be read before paying


Texts = Mapping[str, str]
"""What each tool says of itself, by name."""


def _sentences(who: str, said: Mapping[str, Iterable[str]]) -> list[str]:
    """One for each thing ``said`` of any tools."""
    return [f"{who} {what}: {', '.join(sorted(tools))}" for what, tools in said.items() if tools]


def _missing(who: str, side: Side, tools: Texts, today: Texts) -> list[str]:
    must_serve = set(side.must_serve) - tools.keys()
    lost = today.keys() - tools.keys() - set(side.drops) - must_serve
    return _sentences(
        who, {"lacks tools it must serve": must_serve, "lacks tools of today's that its drops don't name": lost}
    )


def _names(text: str, tool: str) -> bool:
    """A name that may be an ordinary word counts only in backticks or quotes, alone or as a call."""
    said = text.replace("\\n", "\n").replace('\\"', '"')  # Claude Code's arguments come as JSON, which escapes both
    name = re.escape(tool)
    return re.search(rf"\b{name}\b" if "_" in tool else rf"([`\"']){name}(?:\1|\()", said) is not None


def _named_but_missing(who: str, tools: Texts, served: Set[str]) -> list[str]:
    """One for each tool of those the sides have, ``served``, that this one hasn't and its own texts name."""
    named_by = {
        missing: sorted(name for name, text in tools.items() if _names(text, missing))
        for missing in sorted(served - tools.keys())
    }
    return [
        f"{who} doesn't have {missing}, but the texts of tools it has name it: {', '.join(by)}"
        for missing, by in named_by.items()
        if by
    ]


def _differences(who: str, side: Side, tools: Texts, today: Texts) -> list[str]:
    if tools == today:
        return [f"{who} has tools that read exactly as today's: it can only act on results"]
    return _sentences(
        who,
        {
            "adds": tools.keys() - today.keys(),
            "leaves out on purpose": (today.keys() - tools.keys()) & set(side.drops),
            "describes otherwise than today": {
                name for name in tools.keys() & today.keys() if tools[name] != today[name]
            },
        },
    )


def compare_started(plan: TrialPlan, started: Sequence[Started]) -> StartCheck:
    """Holds what every side gave each model against today's version, which ``plan`` has first."""
    came = {(one.side, one.model): one for one in started}
    given = {who: {tool.name: tool.text for tool in one.tools} for who, one in came.items()}
    problems, notes = [], []
    for model in plan.experiment.models:
        today = given[plan.experiment.today.name, model]
        served = {name for (_, asked), tools in given.items() if asked == model for name in tools}
        for side in (planned.side for planned in plan.sides):
            who, tools = f"{side.name} with {model}", given[side.name, model]
            if (error := came[side.name, model].error) is not None:
                problems.append(f"{who} didn't start: {error}")
            elif not tools:
                problems.append(f"{who} was given no tool")
            else:
                problems += _missing(who, side, tools, today) + _named_but_missing(who, tools, served)
                if today and side != plan.experiment.today:
                    notes += _differences(who, side, tools, today)
    return StartCheck(problems=problems, notes=notes)
