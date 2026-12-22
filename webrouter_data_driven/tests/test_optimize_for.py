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


@pytest.mark.parametrize("goal", ["cheap", "", 1])
def test_an_unknown_goal_names_the_four(goal: Any) -> None:
    with pytest.raises(RouterConfigError, match="'balanced', 'cost', 'speed', 'quality'"):
        DataDrivenRouter(optimize_for=goal)
