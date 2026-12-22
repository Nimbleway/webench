"""Per-question budgets: typical x 2^u, u evenly spaced within each tool and shuffled with the settings' seed."""

import json
import math
import random
from pathlib import Path
from typing import Any

from webench.harness.budgets import draw
from webench.harness.settings import DrawSettings, load_harness_settings

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_FILE = ROOT / "harness_configs.toml"
PARITY_FILE = ROOT / "tests" / "data" / "harness" / "budget_parity.json"

# 4 search and 3 extract questions; ids sort neither by tool nor in the order given.
SMALL = [("q7", "search"), ("q2", "extract"), ("q5", "search"), ("q1", "search"), ("q6", "extract"), ("q3", "search")]
SMALL += [("q4", "extract")]
SMALL_TOOLS = dict(SMALL)


def _cases(kind: str) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = json.loads(PARITY_FILE.read_text())["cases"]
    return [case for case in cases if case["kind"] == kind]


def _pairs(case: dict[str, Any]) -> list[tuple[str, str]]:
    return [(question["id"], question["tool"]) for question in case["questions"]]


def _settings(*, scale_to_mean: bool, seed: int = 7, u_low: float = -1.0, u_high: float = 2.0) -> DrawSettings:
    return DrawSettings(seed=seed, u_low=u_low, u_high=u_high, scale_to_mean=scale_to_mean, decimals=9)


def _by_tool(budgets: dict[str, float]) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = {}
    for question_id, budget in budgets.items():
        grouped.setdefault(SMALL_TOOLS[question_id], []).append(budget)
    return {tool: sorted(values) for tool, values in grouped.items()}


def test_cost_draw_reproduces_the_original_harness_budget_files() -> None:
    settings = load_harness_settings(SETTINGS_FILE).budgets.cost
    cases = _cases("cost")
    assert len(cases) == 2
    for case in cases:
        assert case["seed"] == settings.seed
        assert case["questions"]
        assert len(case["budgets"]) == len(case["questions"])
        assert draw(_pairs(case), case["typical"], settings) == case["budgets"], case["source"]


def test_time_draw_reproduces_the_original_harness_time_budget_files() -> None:
    settings = load_harness_settings(SETTINGS_FILE).budgets.time
    cases = _cases("time")
    assert len(cases) == 2
    for case in cases:
        assert case["seed"] == settings.seed
        assert case["questions"]
        assert len(case["budgets"]) == len(case["questions"])
        assert draw(_pairs(case), case["typical"], settings) == case["budgets"], case["source"]


def test_draw_does_not_depend_on_question_order() -> None:
    budgets = load_harness_settings(SETTINGS_FILE).budgets
    shuffler = random.Random(99)
    for case, settings in ((_cases("cost")[0], budgets.cost), (_cases("time")[1], budgets.time)):
        pairs = _pairs(case)
        assert pairs
        shuffled = list(pairs)
        shuffler.shuffle(shuffled)
        assert shuffled != pairs
        expected = case["budgets"]
        assert draw(list(reversed(pairs)), case["typical"], settings) == expected
        assert draw(shuffled, case["typical"], settings) == expected
        assert draw(tuple(shuffled), case["typical"], settings) == expected


def test_each_tool_gets_the_full_evenly_spaced_spread() -> None:
    budgets = draw(SMALL, 10.0, _settings(scale_to_mean=False))
    assert set(budgets) == set(SMALL_TOOLS)
    expected_u = {"search": [-0.625, 0.125, 0.875, 1.625], "extract": [-0.5, 0.5, 1.5]}
    by_tool = _by_tool(budgets)
    assert set(by_tool) == set(expected_u)
    for tool, us in expected_u.items():
        drawn_u = [math.log2(budget / 10.0) for budget in by_tool[tool]]
        assert len(drawn_u) == len(us)
        for drawn, expected in zip(drawn_u, us, strict=True):
            assert abs(drawn - expected) < 1e-6, tool

    lone = draw([("only", "browse"), *SMALL], 10.0, _settings(scale_to_mean=False))
    assert lone["only"] == 14.142135624
    assert {k: v for k, v in lone.items() if k != "only"} == budgets


def test_scaled_draw_has_the_typical_mean_and_unscaled_does_not() -> None:
    scaled = draw(SMALL, 10.0, _settings(scale_to_mean=True, u_low=-1.0, u_high=1.0))
    assert len(scaled) == len(SMALL)
    assert abs(sum(scaled.values()) / len(scaled) - 10.0) < 1e-6

    unscaled = draw(SMALL, 10.0, _settings(scale_to_mean=False, u_low=-1.0, u_high=1.0))
    assert len(unscaled) == len(SMALL)
    assert abs(sum(unscaled.values()) / len(unscaled) - 10.0) > 1e-3

    seed_7 = draw(SMALL, 10.0, _settings(scale_to_mean=False, seed=7))
    seed_8 = draw(SMALL, 10.0, _settings(scale_to_mean=False, seed=8))
    assert seed_7 != seed_8
    assert _by_tool(seed_7) == _by_tool(seed_8)

    assert draw([], 10.0, _settings(scale_to_mean=True)) == {}
    assert draw([], 10.0, _settings(scale_to_mean=False)) == {}


def test_shipped_budget_settings() -> None:
    budgets = load_harness_settings(SETTINGS_FILE).budgets
    assert budgets.cost.seed == 1231
    assert budgets.cost.u_low == -1.0
    assert budgets.cost.u_high == 1.0
    assert budgets.cost.scale_to_mean is True
    assert budgets.cost.decimals == 6
    assert budgets.time.seed == 1232
    assert budgets.time.u_low == -1.0
    assert budgets.time.u_high == 2.0
    assert budgets.time.scale_to_mean is False
    assert budgets.time.decimals == 1
