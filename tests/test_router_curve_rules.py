"""Rules of `webench router curve` that `tests/test_router_curve.py` leaves open: what the depth model trains on in each
test, which draws are taken again, and what the interval and the averages over draws are made of."""

from pathlib import Path

import pytest

from tests.router_curve_fakes import generated, measure, measured, pages, point, prices, reports, unavailable
from tests.router_curve_gain_fakes import causes, clicks, topic_question
from tests.router_fakes import row


@pytest.mark.parametrize("is_extra", [False, True], ids=["benchmark row", "extra-source row"])
@pytest.mark.parametrize(
    ("question", "fitted"),
    [("what is the usual price of MARMOT", False), ("What is the usual price of marmots?", True)],
)
def test_a_row_that_repeats_a_scored_question_does_not_train_the_depth_model(
    tmp_path: Path, question: str, fitted: bool, is_extra: bool
) -> None:
    """With asks held out, the row is the only research row, so a fold that leaves it out can't fit the depth model."""
    rows = prices("asks", "marmot otter") + reports("asks", "lynx") + prices("tells", "heron badger")
    again = [row("tells", "research", question)]
    extra = generated(again) if is_extra else []
    curve = measure(tmp_path, rows if is_extra else rows + again, extra_rows=extra, depth=True)
    assert (("held_out_families", None, "two_stage") in measured(curve)) is fitted
    assert (("held_out_families", None, "two_stage") in unavailable(curve)) is not fitted


def test_the_depth_model_trains_on_the_drawn_rows_only(tmp_path: Path) -> None:
    """north and east word their research one way, south and west another: a family's research is recognized only by a
    depth model that saw the other family worded like it, which all the other rows hold and one drawn family may not."""
    rows = prices("north", "marmot") + causes("north", "otter") + prices("east", "lynx") + causes("east", "heron")
    rows += prices("south", "badger") + topic_question("south", "research", "gull")
    rows += prices("west", "newt") + topic_question("west", "research", "toad")
    curve = measure(tmp_path, rows, depth=True, family_counts=[1], draws=4)
    assert point(curve, "held_out_families", router="two_stage").macro_f1 == 1.0
    assert point(curve, "fewer_families", 1, "two_stage").macro_f1 < 1.0
    assert point(curve, "same_rows", 1, "two_stage").macro_f1 < 1.0


def test_extra_source_rows_do_not_train_the_depth_model_in_benchmark_only(tmp_path: Path) -> None:
    """Only the generated rows hold research, so a depth model is fitted only where they train."""
    rows = prices("asks", "marmot otter") + prices("tells", "lynx heron")
    curve = measure(tmp_path, rows, extra_rows=generated(reports("synthetic", "crane finch")), depth=True)
    assert ("held_out_families", None, "two_stage") in measured(curve)
    assert ("benchmark_only", None, "table") in measured(curve)
    assert ("benchmark_only", None, "two_stage") in unavailable(curve)


def test_with_a_depth_model_every_same_rows_draw_holds_search_and_research(tmp_path: Path) -> None:
    """Two of the other families' six rows, drawn once, hold both labels 3 times in 5: never in all 24 draws."""
    nouns = {"north": "marmot otter", "east": "lynx heron", "south": "badger gull", "west": "newt toad"}
    rows = [
        r for source, two in nouns.items() for r in prices(source, two.split()[0]) + reports(source, two.split()[1])
    ]
    curve = measure(tmp_path, rows, depth=True, family_counts=[1], draws=6)
    for router in ("table", "two_stage"):
        assert point(curve, "same_rows", 1, router).train_rows == 2
        assert point(curve, "same_rows", 1, router).macro_f1 == 1.0


ROUTED_RIGHT_ONLY_AFTER_SOUTH = [
    *prices("north", "marmot"),
    *(row("north", "extract", f"What is the usual price of {noun}?") for noun in ("otter", "lynx")),
    *prices("south", "heron badger"),
    *clicks("south", "browse", "gull newt toad"),
    *reports("west", "perch trout"),
]
"""With one family to train on, the only row ever routed right is north's search question, when south is the one drawn:
south teaches "What" as search and all else as browse, north teaches everything as extract, and west as research."""


def test_the_score_and_the_recalls_are_means_over_the_draws(tmp_path: Path) -> None:
    curve = measure(tmp_path, ROUTED_RIGHT_ONLY_AFTER_SOUTH, family_counts=[1], draws=10)
    fewer = point(curve, "fewer_families", 1)
    # a draw of south for north routes 1 of the 3 search rows right, any other draw none
    assert 0 < fewer.recall["search"] < 1 / 3
    assert {tool: share for tool, share in fewer.recall.items() if share} == {"search": fewer.recall["search"]}
    # that draw sends north's 3 questions to search: precision and recall 1/3, F1 1/3, over 4 tools 1/12
    assert fewer.macro_f1 == pytest.approx(fewer.recall["search"] * 3 / 12)


def test_the_interval_redraws_the_same_families_in_every_draw_and_covers_95_percent(tmp_path: Path) -> None:
    """The highest redraw is north alone, 1 in 27: inside a 95% interval and outside a 90% one. In a draw of south for
    north it scores 1/4 (search precision 1/3 and recall 1, F1 1/2; extract 0) where all rows score 1/12. Other families
    in each draw, or the first draw alone, never give three times the mean over draws."""
    curve = measure(tmp_path, ROUTED_RIGHT_ONLY_AFTER_SOUTH, family_counts=[1], draws=10, resamples=4000)
    fewer = point(curve, "fewer_families", 1)
    assert 0 < fewer.macro_f1 < 1 / 12
    assert fewer.macro_f1_ci95 == pytest.approx((0.0, 3 * fewer.macro_f1))


def test_the_interval_leaves_out_what_one_redraw_in_a_hundred_gives(tmp_path: Path) -> None:
    """Held out, only north and south are routed right, by each other. A redraw of those two alone scores 1, and is
    (2/5)^5 = 1% of redraws; one without either scores 0, and is (3/5)^5 = 8%."""
    rows = prices("north", "marmot") + prices("south", "otter") + reports("studies", "lynx")
    rows += pages("pulls", "heron") + clicks("clicks", "browse", "badger")
    low, high = point(measure(tmp_path, rows, resamples=4000), "held_out_families").macro_f1_ci95
    assert low == 0.0
    assert 0.0 < high < 1.0


UNLIKE_FAMILIES = (
    prices("north", "marmot otter lynx")
    + prices("east", "heron badger gull")
    + causes("east", "newt")
    + prices("south", "toad perch")
    + causes("south", "trout puffin")
)
"""All routed to search, which is right for all of north's rows, three in four of east's and half of south's."""


def test_the_interval_is_over_as_many_redraws_as_the_release_says(tmp_path: Path) -> None:
    once, often = (
        point(measure(tmp_path / str(resamples), UNLIKE_FAMILIES, resamples=resamples), "own_rows").macro_f1_ci95
        for resamples in (1, 200)
    )
    assert once[0] == once[1]
    assert often[0] < often[1]


def test_the_seed_decides_which_families_are_redrawn(tmp_path: Path) -> None:
    seeded = [
        point(measure(tmp_path / str(seed), UNLIKE_FAMILIES, seed=seed, resamples=1), "own_rows") for seed in range(8)
    ]
    assert len({p.macro_f1 for p in seeded}) == 1
    assert len({p.macro_f1_ci95 for p in seeded}) > 1


@pytest.mark.parametrize("in_the_family", [True, False])
def test_an_extra_source_in_a_scored_family_is_held_out_with_it(tmp_path: Path, in_the_family: bool) -> None:
    """With asks held out, only the generated rows teach its report and hold research."""
    rows = prices("asks", "marmot otter") + reports("asks", "lynx") + prices("tells", "heron badger gull")
    families = {"maker": ["synthetic", "asks"] if in_the_family else ["asks"]}
    extra = generated(reports("synthetic", "crane finch"))
    curve = measure(tmp_path, rows, extra_rows=extra, families=families, depth=True)
    assert curve.families == {"maker": ("asks", "synthetic") if in_the_family else ("asks",), "tells": ("tells",)}
    held_out = point(curve, "held_out_families")
    # the fold of maker trains on tells' 3 rows, and on the 2 generated ones unless they are held out too
    assert held_out.train_rows == pytest.approx(((3 if in_the_family else 5) + 5) / 2)
    assert held_out.recall["research"] == (0.0 if in_the_family else 1.0)
    assert (("held_out_families", None, "two_stage") in measured(curve)) is not in_the_family


def test_the_table_is_measured_at_a_family_count_no_draw_can_give_both_labels(tmp_path: Path) -> None:
    rows = reports("studies", "marmot otter") + reports("surveys", "lynx heron")
    rows += prices("asks", "badger gull") + prices("wonders", "newt toad")
    curve = measure(tmp_path, rows, depth=True, family_counts=[1])
    assert ("fewer_families", 1, "two_stage") in unavailable(curve)
    assert point(curve, "fewer_families", 1).train_rows == 2
    assert point(curve, "same_rows", 1).train_rows == 2
