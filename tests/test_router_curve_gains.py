"""What the depth model adds in `webench router curve`, families named like a source, and draws that can train the depth
model. The rows on which the two routers disagree are in `tests/router_curve_gain_fakes.py`."""

import re
from pathlib import Path

import pytest

from tests.router_curve_fakes import (
    Row,
    curve_request,
    generated,
    measure,
    measured,
    pages,
    point,
    prices,
    reports,
    unavailable,
)
from tests.router_curve_gain_fakes import (
    FOUR_ALIKE,
    WORDS_OF_THE_SOURCE,
    causes,
    clicks,
    exclude_from_the_depth_model,
    fails_after,
    gain,
    topic_question,
)
from tests.router_fakes import row
from webench.api import measure_router_curve
from webench.cli import __main__ as cli
from webench.errors import CurveFamilyIsASource
from webench.router.curve import RouterCurve

ONLY_WORDS_TELL = (
    prices("north", "marmot otter lynx")
    + causes("north", "heron badger")
    + prices("south", "gull newt toad")
    + causes("south", "perch trout")
)
"""The table routes all ten questions to search; the depth model learns "explains" from either family."""


def test_each_test_and_setting_with_both_routers_has_one_gain_and_none_without_a_depth_model(tmp_path: Path) -> None:
    extra = generated(prices("synthetic", "crane"))
    both = measure(
        tmp_path / "both",
        FOUR_ALIKE,
        extra_rows=extra,
        depth=True,
        folds=6,
        family_counts=[1, 4],
        feature_counts=[2, 3],
        regularization_c=[0.5],
    )
    # 4 families can't train beside the one scored: there are 4 in all
    assert sorted((g.test, g.setting or 0) for g in both.gains) == [
        ("benchmark_only", 0),
        ("features", 2),
        ("features", 3),
        ("fewer_families", 1),
        ("held_out_families", 0),
        ("own_rows", 0),
        ("random_folds", 0),
        ("regularization_c", 0.5),
        ("same_rows", 1),
    ]
    alone = measure(tmp_path / "alone", FOUR_ALIKE, extra_rows=extra, family_counts=[1], feature_counts=[2])
    assert alone.gains == ()


def test_no_gain_where_only_the_table_is_measured(tmp_path: Path) -> None:
    """Only studies holds research, so no depth model is fitted wherever studies is held out."""
    rows = prices("asks", "marmot otter") + reports("studies", "lynx heron") + prices("wonders", "badger gull")
    curve = measure(tmp_path, rows, depth=True, folds=6, family_counts=[1], feature_counts=[2], regularization_c=[4.0])
    table_only = {("held_out_families", None), ("features", 2), ("fewer_families", 1), ("same_rows", 1)}
    assert {(test, setting, "table") for test, setting in table_only} <= measured(curve)
    assert {(test, setting, "two_stage") for test, setting in table_only} <= unavailable(curve)
    assert sorted(g.test for g in curve.gains) == ["own_rows", "random_folds"]


@pytest.mark.parametrize(
    ("rows", "test", "table", "two_stage"),
    [
        # all routed to search: precision 6/10 and recall 1, F1 3/4; research F1 0
        (ONLY_WORDS_TELL, "held_out_families", 3 / 8, 1.0),
        # search: precision 6/8 and recall 1, F1 6/7; research: precision 1 and recall 4/6, F1 4/5
        (WORDS_OF_THE_SOURCE, "own_rows", 29 / 35, 1.0),
        # no search row routed right; research: precision 4/10 and recall 4/6, F1 1/2
        (WORDS_OF_THE_SOURCE, "held_out_families", 29 / 35, 1 / 4),
    ],
    ids=["only words tell", "learned the source, own rows", "learned the source, held out"],
)
def test_the_gain_is_the_two_stage_routers_score_less_the_tables(
    tmp_path: Path, rows: list[Row], test: str, table: float, two_stage: float
) -> None:
    curve = measure(tmp_path, rows, depth=True)
    assert point(curve, test).macro_f1 == pytest.approx(table)
    assert point(curve, test, router="two_stage").macro_f1 == pytest.approx(two_stage)
    assert gain(curve, test).macro_f1 == pytest.approx(two_stage - table)


def _every_tool(source: str, nouns: str) -> list[Row]:
    first, second, third, fourth, fifth, sixth, seventh, eighth = nouns.split()
    return [
        *prices(source, f"{first} {second} {third}"),
        *causes(source, f"{fourth} {fifth}"),
        *pages(source, sixth),
        *clicks(source, "browse", f"{seventh} {eighth}"),
    ]


@pytest.mark.parametrize(("test", "setting"), [("held_out_families", None), ("fewer_families", 1)])
def test_the_gains_interval_is_narrow_where_every_family_gains_alike(
    tmp_path: Path, test: str, setting: float | None
) -> None:
    """Every family gains on its five questions alike, whichever family trained. Both routers send south's extract
    request to browse, so south pulls both scores down together."""
    rows = _every_tool("north", "marmot otter lynx heron badger gull newt toad")
    rows += _every_tool("east", "perch trout puffin swift crane finch raven robin")
    rows += _every_tool("south", "stork wren egret dunlin curlew plover osprey kite") + clicks(
        "south", "extract", "tern"
    )
    curve = measure(tmp_path, rows, depth=True, resamples=4000, family_counts=[1], draws=3)
    for router in ("table", "two_stage"):
        low, high = point(curve, test, setting, router).macro_f1_ci95
        assert high - low > 0.1
    # of four tools, the table has search F1 3/4 and research F1 0 where the two-stage router has 1 and 1
    assert gain(curve, test, setting).macro_f1 == pytest.approx(5 / 16)
    assert gain(curve, test, setting).macro_f1_ci95 == pytest.approx((5 / 16, 5 / 16))


def test_the_gains_interval_is_wide_where_families_gain_apart(tmp_path: Path) -> None:
    """The generated rows teach the depth model that harbor questions are research, and the table that every question
    is search. A redraw of north alone (1 in 27, so inside 95% and outside 90%) gains 1; one without north loses 1.
    Each router's own interval is (0, 1), so their ends differ by nothing."""
    rows = topic_question("north", "research", "marmot otter")
    rows += topic_question("south", "search", "lynx heron") + topic_question("east", "search", "badger gull")
    extra = generated(
        prices("synthetic", "crane finch raven robin stork wren kite tern")
        + topic_question("synthetic", "research", "egret dunlin curlew plover osprey vole shrew")
    )
    curve = measure(tmp_path, rows, extra_rows=extra, depth=True, resamples=4000)
    for router in ("table", "two_stage"):
        assert point(curve, "held_out_families", router=router).macro_f1_ci95 == pytest.approx((0.0, 1.0))
    # table: search precision 4/6, F1 4/5, macro 2/5; two-stage: research precision 2/6, F1 1/2, macro 1/4
    assert gain(curve, "held_out_families").macro_f1 == pytest.approx(-3 / 20)
    assert gain(curve, "held_out_families").macro_f1_ci95 == pytest.approx((-1.0, 1.0))


def test_the_gains_interval_uses_every_draw(tmp_path: Path) -> None:
    """north and south teach each other's research questions and west's teaches neither, so what one draw adds is all
    or nothing for a family. The table scores 1/3 on any families in any draw (all to search: F1 2/3 and 0), so the
    gain's interval is the two-stage router's own, moved down by 1/3."""
    rows = prices("north", "marmot otter") + causes("north", "lynx heron")
    rows += prices("south", "badger gull") + causes("south", "newt toad")
    rows += prices("west", "perch trout") + topic_question("west", "research", "puffin swift")
    curve = measure(tmp_path, rows, depth=True, family_counts=[1], draws=10, resamples=4000)
    assert point(curve, "fewer_families", 1).macro_f1_ci95 == pytest.approx((1 / 3, 1 / 3))
    low, high = point(curve, "fewer_families", 1, "two_stage").macro_f1_ci95
    assert 1 / 3 < high < 1
    assert gain(curve, "fewer_families", 1).macro_f1_ci95 == pytest.approx((low - 1 / 3, high - 1 / 3))


def test_with_one_family_the_gains_interval_is_the_gain_itself(tmp_path: Path) -> None:
    curve = measure(tmp_path, prices("asks", "marmot otter lynx") + causes("asks", "heron badger"), depth=True)
    # all routed to search by the table: precision 3/5 and recall 1, F1 3/4; research F1 0
    assert gain(curve, "own_rows").macro_f1 == pytest.approx(5 / 8)
    assert gain(curve, "own_rows").macro_f1_ci95 == pytest.approx((5 / 8, 5 / 8))


def test_a_regularization_gain_is_over_the_table_on_held_out_families(tmp_path: Path) -> None:
    """Only north holds reports, so the table routes them right except when north is held out."""
    rows = [*ONLY_WORDS_TELL, *reports("north", "puffin swift")]
    curve = measure(tmp_path, rows, depth=True, folds=12, regularization_c=[0.001, 4.0], resamples=200)
    # own rows: search F1 3/4, research precision 1 and recall 2/6, F1 1/2; held out: search F1 2/3, research F1 0
    assert point(curve, "own_rows").macro_f1 == pytest.approx(5 / 8)
    assert point(curve, "random_folds").macro_f1 == pytest.approx(5 / 8)
    assert point(curve, "held_out_families").macro_f1 == pytest.approx(1 / 3)
    small, own = (point(curve, "regularization_c", c, "two_stage").macro_f1 for c in (0.001, 4.0))
    assert small < own
    assert gain(curve, "regularization_c", 0.001).macro_f1 == pytest.approx(small - 1 / 3)
    assert gain(curve, "regularization_c", 4.0).macro_f1 == pytest.approx(own - 1 / 3)
    # 4.0 is the value the release's own depth model is fitted at
    held_out = gain(curve, "held_out_families")
    assert gain(curve, "regularization_c", 4.0).macro_f1_ci95 == pytest.approx(held_out.macro_f1_ci95)


def test_each_point_has_the_share_of_each_scored_family_routed_right(tmp_path: Path) -> None:
    """The table routes every question to search: right for 2 of 3 and 1 of 2 rows of maker's two sources, together
    3 of 5, and for 3 of asks' 4."""
    rows = prices("page_one", "marmot otter") + causes("page_one", "lynx")
    rows += prices("page_two", "heron") + causes("page_two", "badger")
    rows += prices("asks", "gull newt toad") + causes("asks", "perch")
    curve = measure(
        tmp_path,
        rows,
        extra_rows=generated(prices("synthetic", "crane")),
        families={"maker": ["page_one", "page_two"]},
        depth=True,
        folds=9,
    )
    for test in ("own_rows", "random_folds", "held_out_families"):
        assert point(curve, test).by_family == pytest.approx({"maker": 3 / 5, "asks": 3 / 4})
        assert point(curve, test, router="two_stage").by_family == {"maker": 1.0, "asks": 1.0}


def test_a_familys_share_is_its_average_over_draws(tmp_path: Path) -> None:
    """north and south label alike and west labels the same wordings the other way round, so one draw routes all of a
    family's rows right or none of them, and west's never."""
    rows = prices("north", "marmot otter") + reports("north", "lynx heron")
    rows += prices("south", "badger gull") + reports("south", "newt toad")
    rows += [row("west", "research", f"What is the usual price of {noun}?") for noun in ("crane", "finch")]
    rows += [row("west", "search", f"Write a report on the {noun} trade") for noun in ("raven", "robin")]
    curve = measure(tmp_path, rows, depth=True, family_counts=[1], draws=12)
    for router in ("table", "two_stage"):
        found = point(curve, "fewer_families", 1, router)
        assert set(found.by_family) == {"north", "south", "west"}
        assert 0 < found.by_family["north"] < 1
        assert 0 < found.by_family["south"] < 1
        assert found.by_family["west"] == 0.0
        # each family holds a third of the search rows
        assert sum(found.by_family.values()) / 3 == pytest.approx(found.recall["search"])


def test_the_command_prints_a_line_per_gain_after_the_points(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    request = curve_request(tmp_path, WORDS_OF_THE_SOURCE, depth=True, family_counts=[1], feature_counts=[2])
    options = {"--datasets": request.datasets, "--release": request.release, "--out": request.out}
    argv = ["router", "curve", *(str(part) for option in options.items() for part in option)]
    assert cli.run([*argv, "--cache", str(request.cache)], root=tmp_path) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    curve = RouterCurve.model_validate_json(request.out.read_bytes())
    of_gains = [i for i, line in enumerate(lines) if re.search(r"\bgain\b", line)]
    assert len(of_gains) == len(curve.gains) == 6
    assert max(i for i, line in enumerate(lines) if "recall" in line) < of_gains[0]
    assert gain(curve, "own_rows").macro_f1 > 0 > gain(curve, "held_out_families").macro_f1
    for g in curve.gains:
        setting = "" if g.setting is None else rf".*\b{g.setting:g}\b"
        found = [lines[i] for i in of_gains if re.search(rf"\b{g.test}\b{setting}.*\bgain\b", lines[i])]
        assert len(found) == 1, f"{len(found)} lines for {g}"
        numbers = re.findall(r"(?<![\w.])[+-]?\d+(?:\.\d+)?", found[0].split("gain", 1)[1])
        assert [float(number) for number in numbers] == pytest.approx([g.macro_f1, *g.macro_f1_ci95], abs=0.0051)
        assert numbers[0][0] in "+-"


@pytest.mark.parametrize(
    ("families", "named"),
    [
        ({"north": ["east"]}, "north"),
        ({"synthetic": ["east"]}, "synthetic"),
        ({"maker": ["north"], "north": ["east"]}, "north"),
    ],
    ids=["a benchmark source", "an extra source", "a source of another family"],
)
def test_a_family_named_like_a_source_it_does_not_list_is_refused_and_nothing_is_written(
    tmp_path: Path, families: dict[str, list[str]], named: str
) -> None:
    extra = generated(prices("synthetic", "crane"))
    request = curve_request(tmp_path, FOUR_ALIKE, extra_rows=extra, families=families)
    with pytest.raises(CurveFamilyIsASource) as refused:
        measure_router_curve(request)
    assert refused.value.family == named
    assert not request.out.parent.exists()


def test_a_family_named_after_a_source_is_measured_only_when_it_lists_that_source(tmp_path: Path) -> None:
    curve = measure(tmp_path / "listed", FOUR_ALIKE, families={"north": ["north", "east"]})
    assert curve.families == {"north": ("east", "north"), "south": ("south",), "west": ("west",)}
    # 12 rows train in all; the folds hold north's 6, and 3 each of south's and west's
    assert point(curve, "held_out_families").train_rows == pytest.approx((6 + 9 + 9) / 3)
    with pytest.raises(CurveFamilyIsASource):
        measure(tmp_path / "unlisted", FOUR_ALIKE, families={"north": ["east"]})


@pytest.mark.parametrize(
    ("name", "rows", "extra", "trains"),
    [
        ("idle", [r | {"split": "test"} for r in prices("idle", "crane")], [], {"split": "train"}),
        ("synthetic", [], generated(prices("synthetic", "crane"), agreed=False), {"label_agreed": True}),
    ],
    ids=["a benchmark source", "an extra source"],
)
def test_a_family_may_have_the_name_of_a_source_without_training_rows(
    tmp_path: Path, name: str, rows: list[Row], extra: list[Row], trains: Row
) -> None:
    families = {name: ["east"]}
    curve = measure(tmp_path / "idle", FOUR_ALIKE + rows, extra_rows=extra, families=families)
    assert curve.families[name] == ("east",)
    rows, extra = ([r | trains for r in part] for part in (rows, extra))
    with pytest.raises(CurveFamilyIsASource):
        measure(tmp_path / "training", FOUR_ALIKE + rows, extra_rows=extra, families=families)


CLOSED = prices("closed", "crane") + reports("closed", "finch")
"""The one family that holds both labels, from a source only ``[stage2]`` excludes."""


@pytest.mark.parametrize(
    "rows",
    [
        [*reports("studies", "marmot otter"), *reports("surveys", "lynx heron"), *prices("asks", "badger gull")],
        [
            *reports("studies", "marmot otter"),
            row("echoes", "research", "what is the usual price of BADGER"),
            *pages("echoes", "puffin swift"),
            *prices("asks", "badger gull"),
            *prices("queries", "perch trout"),
        ],
    ],
    ids=["an excluded source", "and a repeat of a scored question"],
)
def test_every_draw_holds_both_labels_among_the_rows_the_depth_model_trains_on(tmp_path: Path, rows: list[Row]) -> None:
    """A draw of closed and a one-label family holds both labels, and so does one of echoes and wonders before asks'
    repeated question is left out, yet neither can fit the depth model. With one family to draw, only closed holds both:
    counting it as a draw that can fit the model would draw forever."""
    rows = [*rows, *prices("wonders", "newt toad"), *CLOSED]
    request = curve_request(tmp_path, rows, depth=True, family_counts=[1, 2], draws=10)
    with fails_after(seconds=30):
        curve = measure_router_curve(exclude_from_the_depth_model(request, "closed")).curve
    keys = {(test, 2, router) for test in ("fewer_families", "same_rows") for router in ("table", "two_stage")}
    assert keys <= measured(curve)
    # closed alone holds both labels, but trains no depth model
    assert ("fewer_families", 1, "two_stage") in unavailable(curve)
    assert ("fewer_families", 1, "table") in measured(curve)
