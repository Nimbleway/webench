"""``optimize_for``: the router's goal, by the name and values to use beside the older ``prefer``."""

from __future__ import annotations

from typing import Any

import pytest

from webrouter_data_driven import DataDrivenRouter
from webrouter_data_driven.errors import RouterConfigError


@pytest.mark.parametrize(
    ("goal", "prefer"), [("cost", "cheap"), ("speed", "fast"), ("quality", "accurate"), ("balanced", None)]
)
def test_a_goal_is_its_preference(goal: Any, prefer: str | None) -> None:
    assert DataDrivenRouter(optimize_for=goal).prefer == prefer


def test_the_goal_wins_over_the_older_name() -> None:
    assert DataDrivenRouter(prefer="cheap", optimize_for="speed").prefer == "fast"


def test_an_unknown_older_value_is_refused_even_when_the_goal_wins() -> None:
    with pytest.raises(RouterConfigError, match="prefer takes 'cheap', 'fast', 'accurate' or None; got 'typo'"):
        DataDrivenRouter(prefer="typo", optimize_for="speed")  # type: ignore[arg-type]


@pytest.mark.parametrize("goal", ["cheap", "", 1])
def test_an_unknown_goal_names_the_four(goal: Any) -> None:
    with pytest.raises(RouterConfigError, match="'balanced', 'cost', 'speed', 'quality'"):
        DataDrivenRouter(optimize_for=goal)


@pytest.mark.parametrize(("asked", "ranked_by"), [("speed", "fast"), ("balanced", None), ("a-later-goal", "cheap")])
def test_the_goal_of_a_call_wins_over_the_routers(asked: str, ranked_by: str | None) -> None:
    shown = ("search:exa", "search:parallel:parallel-turbo+fast", "search:perplexity:fast")
    parts = [name.split(":", 2) for name in shown]
    candidates = [
        {"tool": tool, "provider": provider, "mode": mode[0] if mode else None} for tool, provider, *mode in parts
    ]
    request = {"schema": 1, "prompt": "who won", "candidates": candidates, "optimize_for": asked}
    expected = DataDrivenRouter(prefer=ranked_by).route({**request, "optimize_for": None})  # type: ignore[arg-type]
    assert expected.get("attempts")
    assert DataDrivenRouter(optimize_for="cost").route(request) == expected
