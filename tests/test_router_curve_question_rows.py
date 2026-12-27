"""How many question-run rows trained each depth model in `webench router curve`, and which sources a scored family
lists. The wordings are in `tests/router_curve_fakes.py`."""

import json
import re
from pathlib import Path

import pytest

from tests.router_curve_fakes import Row, curve_request, generated, measure, one_of_each, point, prices, reports
from tests.router_curve_gain_fakes import exclude_from_the_depth_model
from tests.router_fakes import write_release
from webench.api import RouterCurveRequest, measure_router_curve
from webench.cli import __main__ as cli

THREE_FAMILIES = [
    *prices("north", "marmot otter"),
    *reports("north", "lynx"),
    *prices("south", "heron badger"),
    *reports("south", "gull"),
    *prices("west", "newt toad"),
    *reports("west", "perch trout"),
]
"""Ten rows. Every family holds both labels the depth model needs, so any one of them trains it."""
NEW_QUESTIONS: list[Row] = [
    {"query": "Compare every finch market", "tool": "research"},
    {"query": "Which crane is the tallest?", "tool": "search"},
    {"query": "Extract the stork from https://example.org/item", "tool": "extract"},
]
WHERE_QUESTION_RUNS_TRAIN: list[tuple[str, float | None]] = [
    ("own_rows", None),
    ("random_folds", None),
    ("held_out_families", None),
    ("features", 2),
    ("regularization_c", 1.5),
]


def exclude_from_the_table(request: RouterCurveRequest, *sources: str) -> RouterCurveRequest:
    """``sources`` still train the depth model: only ``[tool_table]`` excludes them."""
    tool_table, stage2 = request.release.read_text().split("[stage2]")
    excluded = 'excluded_sources = ["licensed_out"]'
    assert excluded in tool_table
    tool_table = tool_table.replace(excluded, f"excluded_sources = {json.dumps(['licensed_out', *sources])}")
    write_release(request.release, f"{tool_table}[stage2]{stage2}")
    return request


def test_a_two_stage_point_counts_every_question_row_when_none_repeats_a_scored_question(tmp_path: Path) -> None:
    curve = measure(
        tmp_path,
        THREE_FAMILIES,
        extra_rows=generated(prices("synthetic", "swift raven")),
        questions=NEW_QUESTIONS,
        depth=True,
        folds=5,
        feature_counts=[2],
        regularization_c=[1.5],
    )
    for test, setting in WHERE_QUESTION_RUNS_TRAIN:
        assert point(curve, test, setting, "two_stage").question_rows == 3, test


def test_a_question_row_that_repeats_a_scored_question_is_not_counted_in_that_fold(tmp_path: Path) -> None:
    """Two of the five question rows repeat north's questions. Each of the ten random folds is one row."""
    repeats: list[Row] = [
        {"query": "what is the usual price of MARMOT", "tool": "search"},
        {"query": "Write a report, on the lynx trade!", "tool": "research"},
    ]
    curve = measure(
        tmp_path,
        THREE_FAMILIES,
        questions=[*repeats, *NEW_QUESTIONS],
        depth=True,
        folds=10,
        feature_counts=[2],
        regularization_c=[1.5],
    )
    counted = {
        test: point(curve, test, setting, "two_stage").question_rows for test, setting in WHERE_QUESTION_RUNS_TRAIN
    }
    held_out = (3 + 5 + 5) / 3
    assert counted == {
        "own_rows": 5,  # the one test that leaves no repeat out
        "random_folds": pytest.approx((2 * 4 + 8 * 5) / 10),
        "held_out_families": pytest.approx(held_out),
        "features": pytest.approx(held_out),
        "regularization_c": pytest.approx(held_out),
    }


def test_no_question_row_is_counted_where_routers_train_on_benchmark_rows_alone(tmp_path: Path) -> None:
    curve = measure(tmp_path, THREE_FAMILIES, questions=NEW_QUESTIONS, depth=True, family_counts=[1, 2])
    counted = {(p.test, p.setting): p.question_rows for p in curve.points if p.router == "two_stage"}
    assert counted == {
        ("own_rows", None): 3,
        ("random_folds", None): 3,
        ("held_out_families", None): 3,
        ("benchmark_only", None): 0,
        ("fewer_families", 1): 0,
        ("fewer_families", 2): 0,
        ("same_rows", 1): 0,
        ("same_rows", 2): 0,
    }


@pytest.mark.parametrize("question_runs", ['["first"]', "[]"], ids=["an empty run", "no run"])
def test_a_two_stage_point_counts_0_question_rows_without_question_runs(tmp_path: Path, question_runs: str) -> None:
    request = curve_request(tmp_path, THREE_FAMILIES, depth=True, family_counts=[1])
    named = '\nquestion_runs = ["first"]'
    release = request.release.read_text()
    assert named in release
    write_release(request.release, release.replace(named, f"\nquestion_runs = {question_runs}"))
    counted = {p.test: p.question_rows for p in measure_router_curve(request).curve.points if p.router == "two_stage"}
    assert counted == dict.fromkeys(["own_rows", "random_folds", "held_out_families", "fewer_families", "same_rows"], 0)


def test_the_report_holds_null_question_rows_for_the_table_and_a_number_for_the_two_stage_router(
    tmp_path: Path,
) -> None:
    request = curve_request(tmp_path, THREE_FAMILIES, questions=NEW_QUESTIONS, depth=True)
    measure_router_curve(request)
    points = json.loads(request.out.read_bytes())["points"]
    counted = {
        router: {p["question_rows"] for p in points if p["router"] == router} for router in ("table", "two_stage")
    }
    # 0 is benchmark_only's
    assert counted == {"table": {None}, "two_stage": {0, 3}}


def test_the_command_prints_question_rows_only_on_the_two_stage_lines_whose_depth_model_they_trained(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """north and south both hold the one question the run holds, so it trains only while neither is scored."""
    rows = [*THREE_FAMILIES, *prices("south", "marmot")]
    request = curve_request(
        tmp_path,
        rows,
        questions=[{"query": "what is the usual price of MARMOT", "tool": "search"}],
        depth=True,
        folds=11,
        family_counts=[1],
        feature_counts=[2],
        regularization_c=[1.5],
    )
    options = {"--datasets": request.datasets, "--release": request.release, "--out": request.out}
    argv = ["router", "curve", *(str(part) for option in options.items() for part in option)]
    assert cli.run([*argv, "--cache", str(request.cache)], root=tmp_path) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if "question row" in line]
    said = [
        re.match(r"(\w+)\s.*\btwo_stage\b.*\btraining rows\s+\+ (\d+(?:\.\d+)?) question rows\b", line)
        for line in lines
    ]
    assert {found[1]: float(found[2]) for found in said if found} == pytest.approx(
        {
            "own_rows": 1,
            "random_folds": 9 / 11,
            "held_out_families": 1 / 3,
            "features": 1 / 3,
            "regularization_c": 1 / 3,
        },
        abs=0.051,
    )
    assert len(lines) == 5


def test_a_scored_family_lists_the_sources_that_train_only_one_of_the_routers(tmp_path: Path) -> None:
    """aside trains the depth model alone and is in no family: no row of it is scored, so it is no scored family."""
    rows = one_of_each("page_one", "marmot otter lynx") + one_of_each("page_two", "heron badger gull")
    rows += one_of_each("page_three", "newt toad perch") + one_of_each("asks", "trout puffin swift")
    rows += one_of_each("aside", "crane finch raven")
    request = curve_request(
        tmp_path,
        rows,
        extra_rows=generated(prices("synthetic", "stork")),
        families={"maker": ["synthetic", "page_two", "idle", "page_three", "page_one"]},
        depth=True,
    )
    exclude_from_the_depth_model(request, "page_three")
    exclude_from_the_table(request, "page_two", "synthetic", "aside")
    curve = measure_router_curve(request).curve
    assert curve.families == {"asks": ("asks",), "maker": ("page_one", "page_three", "page_two", "synthetic")}
