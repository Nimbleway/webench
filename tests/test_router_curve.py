"""`webench router curve` on invented rows: what each test trains on and scores, what can't be measured, and what is
written. The wordings and what they teach a table are in `tests/router_curve_fakes.py`."""

import hashlib
import importlib.metadata
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.router_curve_fakes import (
    Row,
    curve_release,
    curve_request,
    generated,
    measure,
    measured,
    one_of_each,
    pages,
    point,
    prices,
    reports,
    unavailable,
)
from tests.router_fakes import row, write_release
from webench.api import RouterCurveRequest, measure_router_curve
from webench.cli import __main__ as cli
from webench.errors import ReleaseTargetMissing, UnreadableRelease
from webench.release import read_release
from webench.router.curve import RouterCurve

ONE_LABEL_EACH = (
    prices("asks", "marmot otter lynx heron")
    + pages("pulls", "badger gull newt toad")
    + reports("studies", "perch trout puffin swift")
)
"""Each source has one label and a wording of its own: what is learned from its rows is the source."""
SAME_IN_BOTH = (
    prices("north", "marmot otter")
    + pages("north", "badger gull")
    + prices("south", "lynx heron")
    + pages("south", "newt toad")
)
"""Both sources hold both labels in the same wordings: each teaches the other."""
FOUR_ALIKE = (
    one_of_each("north", "marmot otter lynx")
    + one_of_each("east", "heron badger gull")
    + one_of_each("south", "newt toad perch")
    + one_of_each("west", "trout puffin swift")
)


@pytest.mark.parametrize(("depth", "routers"), [(False, {"table"}), (True, {"table", "two_stage"})])
def test_each_test_gives_a_point_for_the_table_and_with_a_depth_model_for_the_two_stage_router(
    tmp_path: Path, depth: bool, routers: set[str]
) -> None:
    curve = measure(tmp_path, FOUR_ALIKE, depth=depth, folds=6, feature_counts=[2])
    tests = [("own_rows", None), ("random_folds", None), ("held_out_families", None), ("features", 2)]
    assert measured(curve) == {(test, setting, router) for test, setting in tests for router in routers}
    assert curve.unavailable == ()


@pytest.mark.parametrize(
    ("rows", "held_out"), [(ONE_LABEL_EACH, 0.0), (SAME_IN_BOTH, 1.0)], ids=["learned the source", "learned the need"]
)
def test_a_router_that_learned_the_source_scores_high_on_its_own_rows_and_low_on_held_out_families(
    tmp_path: Path, rows: list[Row], held_out: float
) -> None:
    """With 4 folds every fold is smaller than a wording's 4 rows, so random folds never hide a whole wording."""
    curve = measure(tmp_path, rows, folds=4)
    assert point(curve, "own_rows").macro_f1 == 1.0
    assert point(curve, "random_folds").macro_f1 == 1.0
    assert point(curve, "held_out_families").macro_f1 == held_out
    assert set(point(curve, "held_out_families").recall.values()) == {held_out}


def test_the_sources_of_one_family_are_held_out_together_and_the_others_each_alone(tmp_path: Path) -> None:
    rows = reports("page_two", "marmot otter") + reports("page_one", "lynx heron")
    rows += prices("asks", "badger gull newt") + pages("pulls", "toad perch trout puffin")
    curve = measure(
        tmp_path,
        rows,
        extra_rows=generated(prices("synthetic", "swift crane")),
        families={"maker": ["page_two", "idle", "page_one"], "generator": ["synthetic"]},
    )
    assert curve.families == {"maker": ("page_one", "page_two"), "asks": ("asks",), "pulls": ("pulls",)}
    held_out = point(curve, "held_out_families")
    assert held_out.recall["research"] == 0.0
    # 13 rows train in all; the folds hold maker's 4, asks' 3 and pulls' 4
    assert held_out.train_rows == pytest.approx((9 + 10 + 9) / 3)


def test_extra_source_rows_train_but_are_never_scored_and_do_not_train_in_benchmark_only(tmp_path: Path) -> None:
    benchmark = prices("asks", "marmot otter lynx") + reports("studies", "heron badger gull")
    not_trained_on = [*prices("licensed_out", "newt"), *(r | {"split": "test"} for r in prices("asks", "toad"))]
    extra = generated(reports("synthetic", "perch trout")) + generated(reports("synthetic", "puffin"), agreed=None)
    extra += generated(pages("synthetic", "swift crane raven robin stork wren egret"))
    extra += generated(pages("synthetic", "finch"), agreed=False)
    curve = measure(tmp_path, benchmark + not_trained_on, extra_rows=extra)
    assert curve.scored_rows == 6
    assert measured(curve) >= {(t, None, "table") for t in ("own_rows", "held_out_families", "benchmark_only")}
    assert all(set(p.recall) == {"search", "research"} for p in curve.points)
    assert point(curve, "own_rows").train_rows == 16
    # held out, studies' wording is still taught by the extra rows; asks' is taught by none, and falls to extract
    held_out = point(curve, "held_out_families")
    assert held_out.train_rows == 13
    assert held_out.recall == {"search": 0.0, "research": 1.0}
    # search F1 0 and research F1 1; extract is routed to but no scored row holds it
    assert held_out.macro_f1 == pytest.approx(1 / 2)
    alone = point(curve, "benchmark_only")
    assert alone.train_rows == 3
    assert alone.recall == {"search": 0.0, "research": 0.0}


@pytest.mark.parametrize(
    ("extra", "questions", "made"),
    [
        (generated(prices("synthetic", "crane"), agreed=False), [], False),
        (generated(prices("synthetic", "crane")), [], True),
        ([], [{"query": "Compare every finch market", "tool": "research"}], True),
    ],
    ids=["only a disagreed row", "an extra row", "a question run's row"],
)
def test_benchmark_only_is_left_out_when_every_training_row_is_a_benchmark_row(
    tmp_path: Path, extra: list[Row], questions: list[Row], made: bool
) -> None:
    curve = measure(tmp_path, FOUR_ALIKE, extra_rows=extra, questions=questions, depth=True)
    routers = {"table", "two_stage"} if made else set()
    assert {p.router for p in curve.points if p.test == "benchmark_only"} == routers
    assert ("held_out_families", None, "table") in measured(curve)
    assert "benchmark_only" not in {p.test for p in curve.unavailable}


@pytest.mark.parametrize(
    ("again", "held_out", "random", "benchmark_only", "search_recall"),
    [
        ("WHAT is the Usual price of marmot?", 2, 22 / 5, 1.5, 1 / 3),
        ("  What is  the usual\tprice of marmot? ", 2, 22 / 5, 1.5, 1 / 3),
        ("What is, the usual price of marmot ?!", 2, 22 / 5, 1.5, 1 / 3),
        ("What is the usual price of marmots?", 3, 24 / 5, 2.5, 1.0),
    ],
    ids=["letter case", "spacing", "punctuation", "another word is another question"],
)
def test_a_training_row_that_repeats_a_scored_question_is_left_out_of_that_fold(
    tmp_path: Path, again: str, held_out: float, random: float, benchmark_only: float, search_recall: float
) -> None:
    """The dataset is asks' two questions, pulls' two pages and its repeat of the first question, and a generated
    repeat of the second one. Held out, asks trains on pulls and the generated row less both repeats."""
    rows = [*prices("asks", "marmot otter"), *pages("pulls", "lynx heron"), row("pulls", "search", again)]
    curve = measure(tmp_path, rows, extra_rows=generated(prices("synthetic", "otter")), folds=5)
    assert point(curve, "own_rows").train_rows == 6
    assert point(curve, "held_out_families").train_rows == pytest.approx(held_out)
    assert point(curve, "random_folds").train_rows == pytest.approx(random)
    assert point(curve, "benchmark_only").train_rows == pytest.approx(benchmark_only)
    assert point(curve, "benchmark_only").recall["search"] == pytest.approx(search_recall)


@pytest.mark.parametrize(
    ("question", "fitted"), [("what is the usual price of MARMOT", False), ("Compare every finch market", True)]
)
def test_a_question_run_row_that_repeats_a_scored_question_does_not_train_the_depth_model(
    tmp_path: Path, question: str, fitted: bool
) -> None:
    """The question run holds the only research row, so a fold that leaves it out can't fit the depth model."""
    rows = prices("asks", "marmot otter") + pages("asks", "lynx") + prices("tells", "heron badger")
    curve = measure(tmp_path, rows, questions=[{"query": question, "tool": "research"}], depth=True)
    assert (("held_out_families", None, "two_stage") in measured(curve)) is fitted
    assert (("held_out_families", None, "two_stage") in unavailable(curve)) is not fitted


@pytest.mark.parametrize(
    ("nouns", "min_count", "train_rows", "routed_right"),
    [
        ("marmot otter lynx heron badger gull newt", 4, (14 + 15 + 15) / 3, 1.0),
        ("marmot otter lynx heron badger gull newt", 5, (14 + 15 + 15) / 3, 4 / 7),
        ("marmot otter lynx heron badger gull newt toad", 5, (15 + 15 + 16) / 3, 1.0),
        ("marmot otter lynx heron badger gull newt toad", 6, (15 + 15 + 16) / 3, 2 / 8),
    ],
    ids=["7 rows, none over 3", "7 rows, two folds of 2", "8 rows, none over 3", "8 rows, one fold of 2"],
)
def test_random_folds_differ_by_at_most_one_row_and_score_each_benchmark_row_once(
    tmp_path: Path, nouns: str, min_count: int, train_rows: float, routed_right: float
) -> None:
    """Every benchmark row has one wording, and a fold is routed right only while at least ``min_count`` rows with it
    are left to train on, so the share routed right says how many rows the folds hold."""
    rows = prices("asks", nouns)
    extra = generated(pages("synthetic", "perch trout puffin swift crane finch raven robin stork wren"))
    curve = measure(tmp_path, rows, extra_rows=extra, folds=3, min_count=min_count)
    assert curve.scored_rows == len(rows)
    assert curve.folds == 3
    assert point(curve, "random_folds").train_rows == pytest.approx(train_rows)
    assert point(curve, "random_folds").recall["search"] == pytest.approx(routed_right)


@pytest.mark.parametrize(
    "rows", [ONE_LABEL_EACH, [r for start in range(4) for r in ONE_LABEL_EACH[start::4]]], ids=["by source", "in turn"]
)
def test_random_folds_are_shuffled(tmp_path: Path, rows: list[Row]) -> None:
    """Three folds of four rows cut in file order, or dealt out in it, would be the three sources and score 0."""
    curve = measure(tmp_path, rows, folds=3)
    assert point(curve, "random_folds").macro_f1 > 0


def test_the_interval_redraws_whole_families(tmp_path: Path) -> None:
    """Held out, pulls is always routed right (the generated rows teach its wording) and asks never. A redraw of pulls
    alone holds only extract and scores 1; one of asks alone scores 0; rows redrawn one by one reach neither."""
    curve = measure(
        tmp_path,
        prices("asks", "marmot otter lynx heron") + pages("pulls", "badger gull newt toad"),
        extra_rows=generated(pages("synthetic", "perch trout puffin")),
        resamples=200,
    )
    held_out = point(curve, "held_out_families")
    # over both folds: extract has precision 4/8 and recall 1, F1 2/3; search F1 0
    assert held_out.macro_f1 == pytest.approx(1 / 3)
    assert held_out.macro_f1_ci95 == pytest.approx((0.0, 1.0))
    assert point(curve, "own_rows").macro_f1_ci95 == pytest.approx((1.0, 1.0))


def test_with_one_family_the_interval_is_the_value_itself(tmp_path: Path) -> None:
    odd_one = row("asks", "extract", "What is the usual price of badger?")
    rows = [*prices("asks", "marmot otter lynx"), odd_one]
    curve = measure(tmp_path, rows, extra_rows=generated(reports("synthetic", "gull newt")), folds=4)
    # every row routed to search: search precision 3/4 and recall 1, F1 6/7; extract F1 0
    for test in ("own_rows", "random_folds"):
        assert point(curve, test).macro_f1 == pytest.approx(3 / 7)
        assert point(curve, test).macro_f1_ci95 == pytest.approx((3 / 7, 3 / 7))


def test_fewer_families_trains_on_whole_families_and_same_rows_on_rows_of_all_the_others(tmp_path: Path) -> None:
    """Any one whole family teaches all three wordings. Three rows drawn from the nine of three families do so in
    about a third of the draws, so not in all eight."""
    curve = measure(
        tmp_path, FOUR_ALIKE, extra_rows=generated(prices("synthetic", "crane finch")), family_counts=[1, 2]
    )
    assert point(curve, "fewer_families", 1).train_rows == 3
    assert point(curve, "fewer_families", 2).train_rows == 6
    assert point(curve, "fewer_families", 1).macro_f1 == 1.0
    assert point(curve, "same_rows", 1).macro_f1 < 1.0


def test_same_rows_trains_on_as_many_rows_as_the_matching_fewer_families_draw(tmp_path: Path) -> None:
    rows = prices("one", "marmot") + prices("two", "otter lynx") + prices("four", "heron badger gull newt")
    rows += prices("eight", "toad perch trout puffin swift crane finch raven")
    curve = measure(tmp_path, rows, family_counts=[1, 2, 3])
    for k in (1, 2, 3):
        assert point(curve, "same_rows", k).train_rows == point(curve, "fewer_families", k).train_rows
    # three of the four families are all the others: 15 rows less the 1, 2, 4 or 8 scored
    assert point(curve, "fewer_families", 3).train_rows == pytest.approx((14 + 13 + 11 + 7) / 4)


@pytest.mark.parametrize("test", ["fewer_families", "same_rows"])
def test_neither_the_scored_family_nor_an_extra_source_trains_in_the_tests_by_family_count(
    tmp_path: Path, test: str
) -> None:
    """Only a family's own rows and the generated ones have its wording, so any of them in training scores."""
    extra = prices("synthetic", "crane finch raven robin") + pages("synthetic", "stork wren egret dunlin")
    curve = measure(tmp_path, ONE_LABEL_EACH, extra_rows=generated(extra), family_counts=[1, 2], draws=5)
    assert [point(curve, test, k).macro_f1 for k in (1, 2)] == [0.0, 0.0]


def test_question_runs_train_neither_benchmark_only_nor_fewer_families(tmp_path: Path) -> None:
    """The question run holds the only research row, so a depth model is fitted only where the run trains."""
    rows = prices("asks", "marmot otter") + pages("asks", "lynx") + prices("tells", "heron badger")
    questions = [{"query": "Compare every finch market", "tool": "research"}]
    curve = measure(tmp_path, rows, questions=questions, depth=True, family_counts=[1])
    assert ("held_out_families", None, "two_stage") in measured(curve)
    assert {("benchmark_only", None, "two_stage"), ("fewer_families", 1, "two_stage")} <= unavailable(curve)


ONE_LABEL_FAMILIES = [
    *reports("studies", "marmot otter"),
    *reports("surveys", "lynx heron"),
    *prices("asks", "badger gull"),
    *prices("wonders", "newt toad"),
    *prices("queries", "perch trout"),
    *prices("quizzes", "puffin swift"),
]


def test_with_a_depth_model_every_fewer_families_draw_holds_search_and_research(tmp_path: Path) -> None:
    """Two of the other five families, drawn once, hold both labels about half the time: never in all 18 draws."""
    curve = measure(tmp_path, ONE_LABEL_FAMILIES, depth=True, family_counts=[2], draws=3)
    for router in ("table", "two_stage"):
        assert point(curve, "fewer_families", 2, router).train_rows == 4
        assert point(curve, "fewer_families", 2, router).macro_f1 == 1.0


def test_a_family_count_no_draw_can_give_both_labels_is_unavailable_for_the_two_stage_router(tmp_path: Path) -> None:
    curve = measure(tmp_path, ONE_LABEL_FAMILIES, depth=True, family_counts=[1, 2])
    assert ("fewer_families", 1, "two_stage") in unavailable(curve)
    assert ("fewer_families", 1, "two_stage") not in measured(curve)
    assert ("fewer_families", 2, "two_stage") in measured(curve)


def test_a_family_count_not_below_the_number_of_families_is_unavailable(tmp_path: Path) -> None:
    rows = one_of_each("north", "marmot otter lynx") + one_of_each("east", "heron badger gull")
    rows += one_of_each("south", "newt toad perch")
    curve = measure(tmp_path, rows, family_counts=[2, 3, 4])
    assert measured(curve) == {
        ("own_rows", None, "table"),
        ("random_folds", None, "table"),
        ("held_out_families", None, "table"),
        ("fewer_families", 2, "table"),
        ("same_rows", 2, "table"),
    }
    assert unavailable(curve) == {(t, k, "table") for t in ("fewer_families", "same_rows") for k in (3, 4)}
    assert all(p.reason for p in curve.unavailable)


def test_holding_out_the_only_family_leaves_no_row_to_train_on(tmp_path: Path) -> None:
    curve = measure(tmp_path, prices("asks", "marmot otter lynx heron"))
    assert measured(curve) == {("own_rows", None, "table"), ("random_folds", None, "table")}
    assert unavailable(curve) == {("held_out_families", None, "table")}


def _confounded(source: str, nouns: str) -> list[Row]:
    """All questions to the table, most of them search. "explains" marks research, but every other word of the one
    long research question is far commoner in search: a depth model held near zero weights goes by those."""
    toll = "the usual yearly harbor toll of"
    *searches, long, short, other = nouns.split()
    return [
        *(row(source, "search", f"What is {toll} {noun}?") for noun in searches),
        row(source, "research", f"What explains {toll} {long}?"),
        *(row(source, "research", f"What explains {noun}?") for noun in (short, other)),
    ]


def test_each_regularization_c_fits_the_depth_model_and_only_the_two_stage_router_is_scored(tmp_path: Path) -> None:
    rows = _confounded("north", "marmot otter lynx heron badger gull newt")
    rows += _confounded("south", "toad perch trout puffin swift crane finch")
    curve = measure(tmp_path, rows, depth=True, regularization_c=[0.000001, 4.0, 100.0])
    of_test = {key for key in measured(curve) | unavailable(curve) if key[0] == "regularization_c"}
    assert of_test == {("regularization_c", c, "two_stage") for c in (0.000001, 4.0, 100.0)}
    small, own, large = (point(curve, "regularization_c", c, "two_stage") for c in (0.000001, 4.0, 100.0))
    assert large.macro_f1 == 1.0
    assert small.macro_f1 < large.macro_f1
    # 4.0 is the value the release's own depth model is fitted at
    assert own.model_dump(exclude={"test", "setting"}) == point(
        curve, "held_out_families", router="two_stage"
    ).model_dump(exclude={"test", "setting"})


def test_each_feature_count_keys_the_table_by_the_releases_first_features(tmp_path: Path) -> None:
    """Only ``url_target`` tells the two labels apart, and the release names it third."""
    rows: list[Row] = []
    for source, nouns in {"north": "marmot otter lynx heron", "south": "badger gull newt toad"}.items():
        *searches, page = nouns.split()
        rows += prices(source, " ".join(searches))
        rows.append(row(source, "extract", f"What is the usual price of {page} on https://example.org/item?"))
    order = ["plural", "kw_research", "url_target", "verb", "ui_action"]
    curve = measure(tmp_path, rows, features=order, feature_counts=[1, 2, 3, 5])
    # without url_target all is search: precision 6/8 and recall 1, F1 6/7; extract F1 0
    assert point(curve, "features", 1).macro_f1 == pytest.approx(3 / 7)
    assert point(curve, "features", 2).macro_f1 == pytest.approx(3 / 7)
    assert point(curve, "features", 3).macro_f1 == 1.0
    assert point(curve, "features", 5).macro_f1 == 1.0
    assert point(curve, "held_out_families").macro_f1 == 1.0


def test_a_fold_without_research_rows_leaves_only_the_table_measured(tmp_path: Path) -> None:
    rows = prices("asks", "marmot otter") + reports("studies", "lynx heron") + prices("wonders", "badger gull")
    curve = measure(tmp_path, rows, depth=True)
    assert ("held_out_families", None, "table") in measured(curve)
    assert ("own_rows", None, "two_stage") in measured(curve)
    assert ("held_out_families", None, "two_stage") not in measured(curve)
    assert ("held_out_families", None, "two_stage") in unavailable(curve)
    assert ("held_out_families", None, "table") not in unavailable(curve)


@pytest.mark.parametrize(
    "refused",
    [
        [{"folds": 1}, {"draws": 0}, {"resamples": 0}, {"family_counts": [2, 0]}, {"feature_counts": [0]}],
        [{"feature_counts": [2, 6]}],
        [{"regularization_c": [1.0, 0.0]}, {"regularization_c": [-1.0]}],
        [{"family_counts": [2, 2]}, {"regularization_c": [0.5, 0.5]}, {"feature_counts": [3, 3]}],
        [{"families": {"maker": ["asks"], "other": ["asks"]}}, {"families": {"maker": ["asks", "asks"]}}],
    ],
    ids=["below the least", "more features than the table's", "no penalty strength", "given twice", "source twice"],
)
def test_settings_that_cannot_be_measured_are_refused_when_the_release_is_read(
    tmp_path: Path, refused: list[dict[str, Any]]
) -> None:
    least = curve_release(
        ["asks", "pulls"],
        folds=2,
        draws=1,
        resamples=1,
        family_counts=[1, 2],
        feature_counts=[1, 5],
        regularization_c=[0.001, 0.5],
        families={"maker": ["asks"], "other": ["pulls"]},
    )
    accepted = read_release(write_release(tmp_path / "least.toml", least)).router_curve
    assert accepted is not None and accepted.feature_counts == (1, 5)
    for setting in refused:
        path = write_release(tmp_path / "refused.toml", curve_release(["asks", "pulls"], **setting))
        with pytest.raises(UnreadableRelease):
            read_release(path)
            pytest.fail(f"{setting} was read")


@pytest.mark.parametrize("table", ["tool_table", "router_curve"])
def test_a_release_without_a_table_it_needs_is_refused_by_that_tables_name(tmp_path: Path, table: str) -> None:
    request = curve_request(tmp_path, SAME_IN_BOTH, feature_counts=[1])
    tool_table, router_curve = request.release.read_text().split("[router_curve]\n")
    kept = {"tool_table": "[router_curve]\n" + router_curve, "router_curve": tool_table}[table]
    write_release(request.release, kept)
    with pytest.raises(ReleaseTargetMissing) as refused:
        measure_router_curve(request)
    assert refused.value.table == table
    assert not request.out.exists()


UNEVEN = (
    ONE_LABEL_EACH
    + one_of_each("north", "crane finch raven")
    + prices("south", "robin")
    + pages("east", "stork wren")
    + reports("west", "egret dunlin curlew plover osprey")
)
"""Families of seven sizes and mixes, so that folds and draws change what is measured."""


def _argv(request: RouterCurveRequest, out: Path) -> list[str]:
    options = {"--datasets": request.datasets, "--release": request.release, "--out": out, "--cache": request.cache}
    return ["router", "curve", *(str(part) for option in options.items() for part in option)]


def test_the_same_inputs_and_seed_give_the_same_bytes_in_any_process(tmp_path: Path) -> None:
    """Sets of strings are ordered by the process's hash seed: a fold or draw taken from one changes with it."""
    request = curve_request(tmp_path, UNEVEN, family_counts=[1, 3], folds=5)
    reports_written = []
    for hash_seed in ("1", "2"):
        out = tmp_path / f"curve-{hash_seed}.json"
        command = (
            "import sys; from pathlib import Path; from webench.cli.__main__ import run; "
            f"sys.exit(run({_argv(request, out)!r}, root=Path({str(tmp_path)!r})))"
        )
        done = subprocess.run(
            [sys.executable, "-c", command],
            env=os.environ | {"PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr[-500:]
        reports_written.append(out.read_bytes())
    assert reports_written[0] == reports_written[1]


def test_another_seed_measures_other_folds_and_draws(tmp_path: Path) -> None:
    first, second = (measure(tmp_path / str(seed), UNEVEN, seed=seed, family_counts=[1, 3], folds=5) for seed in (0, 1))
    assert (first.seed, second.seed) == (0, 1)
    assert first.points != second.points
    assert point(first, "own_rows").macro_f1 == point(second, "own_rows").macro_f1


def test_each_draw_is_drawn_anew(tmp_path: Path) -> None:
    once, often = (measure(tmp_path / str(draws), UNEVEN, draws=draws, family_counts=[1], folds=5) for draws in (1, 8))
    assert point(once, "fewer_families", 1).train_rows != point(often, "fewer_families", 1).train_rows


def test_the_report_says_what_it_was_measured_with_and_holds_no_question(tmp_path: Path) -> None:
    request = curve_request(tmp_path, FOUR_ALIKE, depth=True, family_counts=[4], folds=3, draws=4, seed=7, resamples=30)
    outcome = measure_router_curve(request)
    written = request.out.read_bytes()
    assert outcome.file == request.out
    assert outcome.sha256 == hashlib.sha256(written).hexdigest()
    curve = outcome.curve
    assert RouterCurve.model_validate_json(written) == curve
    assert curve.release_sha256 == hashlib.sha256(request.release.read_bytes()).hexdigest()
    manifest = (Path(request.datasets) / "manifest.toml").read_bytes()
    assert curve.datasets_manifest_sha256 == hashlib.sha256(manifest).hexdigest()
    assert (curve.seed, curve.resamples, curve.folds, curve.draws, curve.scored_rows) == (7, 30, 3, 4, 12)
    versions = {importlib.metadata.version(name) for name in ("webrouter", "scikit-learn", "numpy", "scipy")}
    assert versions <= set(curve.libraries.values())
    assert curve.unavailable
    text = written.decode().lower()
    assert [noun for noun in ("marmot", "otter", "heron", "badger", "newt", "trout", "swift") if noun in text] == []


def _mentions(line: str, *words: str) -> bool:
    return all(re.search(rf"\b{word}\b", line) for word in words)


def test_the_command_prints_each_point_each_unavailable_one_and_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    request = curve_request(tmp_path, ONE_LABEL_EACH, depth=True, family_counts=[2, 3], feature_counts=[2])
    assert cli.run(_argv(request, request.out), root=tmp_path) == 0
    written = request.out.read_bytes()
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1] == f"wrote {request.out} (sha256 {hashlib.sha256(written).hexdigest()})"
    curve = RouterCurve.model_validate_json(written)
    assert curve.points and curve.unavailable
    for p in curve.points:
        # the setting if any, the training rows, the F1, its interval's two ends, and one recall per tool
        setting = [] if p.setting is None else [f"{p.setting:g}"]
        numbers = len(setting) + 1 + 1 + 2 + len(p.recall)
        found = [
            line
            for line in lines
            if _mentions(line, p.test, p.router, *setting, *p.recall)
            and len(re.findall(r"(?<![\w.])\d+(\.\d+)?", line)) >= numbers
        ]
        assert found, f"no line gives all of {p}"
    for u in curve.unavailable:
        assert any(_mentions(line, u.test, u.router) and u.reason in line for line in lines), f"no line for {u}"
    tests = [test for test, _, _ in (*measured(curve), *unavailable(curve))]
    not_gains = [line for line in lines if not _mentions(line, "gain")]
    for test in set(tests):
        assert sum(_mentions(line, test) for line in not_gains) == tests.count(test), f"not one line per {test} point"
