"""Rules of `webench router curve` that hold and that no other test would miss: which draws can train the depth model,
what a gain is taken from, and when a family named like a source is refused."""

from pathlib import Path

import pytest

from tests.router_curve_fakes import (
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
from tests.router_curve_gain_fakes import FOUR_ALIKE, causes, clicks, exclude_from_the_depth_model, fails_after, gain
from tests.router_fakes import row, write_release
from tests.test_router_curve_question_rows import exclude_from_the_table
from tests.test_router_curve_rules import UNLIKE_FAMILIES
from webench.api import RouterCurveRequest, measure_router_curve
from webench.errors import CurveFamilyIsASource, UnknownTrainingSource


def test_a_same_rows_draw_is_impossible_when_only_rows_the_depth_model_excludes_hold_research(tmp_path: Path) -> None:
    """closed's rows are drawn for the table, so a draw judged on the table's rows could hold both labels, and would be
    drawn forever."""
    rows = prices("asks", "marmot otter") + prices("wonders", "lynx heron")
    rows += prices("closed", "badger") + reports("closed", "gull")
    request = curve_request(tmp_path, rows, depth=True, family_counts=[1])
    with fails_after(seconds=20):
        curve = measure_router_curve(exclude_from_the_depth_model(request, "closed")).curve
    assert ("same_rows", 1, "two_stage") in unavailable(curve)
    assert ("same_rows", 1, "table") in measured(curve)


@pytest.mark.parametrize(
    ("question", "possible"),
    [("what is the usual price of MARMOT", False), ("What is the usual price of marmots?", True)],
    ids=["a repeat", "another question"],
)
def test_a_repeat_of_a_scored_question_does_not_make_a_family_hold_both_labels(
    tmp_path: Path, question: str, possible: bool
) -> None:
    """With asks scored, only echoes could hold both labels, and its research row is the question. In the other two
    folds asks holds both. Counting a repeat would draw forever."""
    rows = prices("asks", "marmot otter") + reports("asks", "lynx")
    rows += [*prices("echoes", "heron"), row("echoes", "research", question)]
    rows += prices("queries", "badger gull")
    with fails_after(seconds=20):
        curve = measure(tmp_path, rows, depth=True, family_counts=[1])
    assert (("fewer_families", 1, "two_stage") in measured(curve)) is possible
    assert (("fewer_families", 1, "two_stage") in unavailable(curve)) is not possible
    assert ("fewer_families", 1, "table") in measured(curve)


def test_a_features_gain_is_over_the_table_of_that_many_features(tmp_path: Path) -> None:
    """Only ``url_target`` tells the extract requests from the questions, and the release names it second. Both families
    are alike, so every redraw gains the same."""
    rows = prices("north", "marmot otter lynx") + causes("north", "heron badger") + pages("north", "gull newt")
    rows += prices("south", "toad perch trout") + causes("south", "puffin swift") + pages("south", "crane finch")
    order = ["plural", "url_target", "kw_research", "verb", "ui_action"]
    curve = measure(tmp_path, rows, depth=True, features=order, feature_counts=[1, 5])
    # one feature, all 14 to search: precision 6/14 and recall 1, F1 3/5; research and extract 0
    assert point(curve, "features", 1).macro_f1 == pytest.approx(1 / 5)
    # the depth model takes the 4 research rows out: search precision 6/10, F1 3/4; research 1; extract 0
    assert point(curve, "features", 1, "two_stage").macro_f1 == pytest.approx(7 / 12)
    # the full table takes the 4 extract rows out instead, for the same score
    assert point(curve, "held_out_families").macro_f1 == pytest.approx(7 / 12)
    assert gain(curve, "features", 1).macro_f1 == pytest.approx(23 / 60)
    assert gain(curve, "features", 1).macro_f1_ci95 == pytest.approx((23 / 60, 23 / 60))
    assert gain(curve, "features", 5).macro_f1 == pytest.approx(5 / 12)


ROUTED_BY_SOUTH_ALONE = [
    *prices("north", "marmot"),
    *causes("north", "otter"),
    *(row("north", "browse", f"What is the usual price of {noun}?") for noun in ("lynx", "heron")),
    *clicks("north", "browse", "badger"),
    *prices("south", "gull newt"),
    *causes("south", "toad"),
    *clicks("south", "browse", "perch"),
    *clicks("west", "search", "trout"),
    *clicks("west", "research", "puffin"),
    *clicks("west", "browse", "swift crane finch"),
]
"""north and west send every request to browse, and so does south for west's. Only south, when it is the family drawn
for north, sends north's four questions to search, where the depth model takes the research one out."""


def test_a_gain_is_the_mean_over_all_draws(tmp_path: Path) -> None:
    curve = measure(tmp_path, ROUTED_BY_SOUTH_ALONE, depth=True, family_counts=[1], draws=12)
    table = point(curve, "fewer_families", 1)
    # of 4 search rows, a draw of south for north routes 1 right, and one of west none
    south_drawn = table.recall["search"] * 4
    assert 0 < south_drawn < 1
    # west drawn: all 14 to browse, 7 rightly: F1 2/3, over 3 tools 2/9, for both routers
    # south drawn: search 1 right of 4 routed and 4 held, F1 1/4; browse 5 right of 10 and 7, F1 10/17; research 0
    with_south = (1 / 4 + 10 / 17) / 3
    assert table.macro_f1 == pytest.approx(2 / 9 + south_drawn * (with_south - 2 / 9))
    # the depth model then: search 1 right of 3 and 4, F1 2/7; research 1 right of 1 and 3, F1 1/2; browse as before
    assert gain(curve, "fewer_families", 1).macro_f1 == pytest.approx(south_drawn * (2 / 7 + 1 / 2 - 1 / 4) / 3)


def test_the_gains_interval_follows_the_releases_seed_and_resamples(tmp_path: Path) -> None:
    """One redraw is one value, and which families it holds is up to the seed: north gains nothing, south most."""
    gains = [
        gain(measure(tmp_path / str(seed), UNLIKE_FAMILIES, depth=True, seed=seed, resamples=1), "own_rows")
        for seed in range(8)
    ]
    # the table sends all 11 to search: precision 8/11 and recall 1, F1 16/19; research F1 0
    assert [g.macro_f1 for g in gains] == pytest.approx([11 / 19] * 8)
    assert [g.macro_f1_ci95[0] for g in gains] == [g.macro_f1_ci95[1] for g in gains]
    assert len({g.macro_f1_ci95 for g in gains}) > 1
    low, high = gain(measure(tmp_path / "often", UNLIKE_FAMILIES, depth=True, resamples=200), "own_rows").macro_f1_ci95
    assert low < high


def test_a_family_named_like_a_source_is_refused_before_anything_is_trained(tmp_path: Path) -> None:
    """south has no entry in ``[tool_table.sources]``, which only training a table on its rows finds out."""

    def without_souths_entry(folder: str, families: dict[str, list[str]]) -> RouterCurveRequest:
        request = curve_request(tmp_path / folder, FOUR_ALIKE, families=families)
        entry = '[tool_table.sources.south]\nversion = "v1"\n'
        release = request.release.read_text()
        assert entry in release
        write_release(request.release, release.replace(entry, ""))
        return request

    with pytest.raises(UnknownTrainingSource):
        measure_router_curve(without_souths_entry("trains", {}))
    with pytest.raises(CurveFamilyIsASource):
        measure_router_curve(without_souths_entry("refused", {"north": ["east"]}))


@pytest.mark.parametrize("source", ["aside", "synthetic"], ids=["a benchmark source", "an extra source"])
def test_a_family_named_like_a_source_that_trains_the_depth_model_alone_is_refused(tmp_path: Path, source: str) -> None:
    def named_like_it(folder: str) -> RouterCurveRequest:
        rows, extra = FOUR_ALIKE + prices("aside", "crane"), generated(prices("synthetic", "finch"))
        request = curve_request(tmp_path / folder, rows, extra_rows=extra, families={source: ["east"]}, depth=True)
        return exclude_from_the_table(request, source)

    with pytest.raises(CurveFamilyIsASource) as refused:
        measure_router_curve(named_like_it("trains"))
    assert refused.value.family == source
    trains_nothing = exclude_from_the_depth_model(named_like_it("idle"), source)
    assert measure_router_curve(trains_nothing).curve.families[source] == ("east",)
