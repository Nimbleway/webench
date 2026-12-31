"""``find_in_page`` and a figure with a unit that the page writes another way: among passages that share equally many of
the wanted words, those that hold the figure's number are chosen before the others.

The page is made up: 84,000 characters in lines of 100 that name their number (``L0012 ...``). A passage is 1,500
characters and starts 1,200 after the one before, so passage ``n`` (0 to 69) starts at line ``12 * n``, and its sixth
line is in no other passage."""

from __future__ import annotations

import pytest

from fakes import search_in


def _page(says: dict[int, str]) -> str:
    """The page on which passage ``n`` alone says ``says[n]``."""
    lines = {12 * passage + 5: text for passage, text in says.items()}
    page = "".join(f"L{n:04d} {lines.get(n, '')} {'lorem ipsum dolor sit amet ' * 4}"[:99] + "|" for n in range(840))
    assert len(page) == 84_000 and says
    for passage, text in says.items():
        assert page.index(f" {text} ", 1_200 * passage) == 1_200 * passage + 505
    return page


def _passages(page: str, numbers: tuple[int, ...]) -> str:
    return "".join(f"\n\n[...] {page[1_200 * n : 1_200 * n + 1_500]} [...]" for n in numbers)


def _assert_closest(text: str, says: dict[int, str], *shown: int) -> None:
    """Looking for ``text`` finds it nowhere word for word and shows the passages ``shown``, in this order."""
    page = _page(says)
    heading = "Not found word for word in 84,000 characters; the closest passages."
    assert search_in(page, text) == heading + _passages(page, shown)


def _five(text: str) -> dict[int, str]:
    """The page's first five passages saying ``text``."""
    return dict.fromkeys(range(5), text)


# --------------------------------------------------------------------------- the figure in another spelling


@pytest.mark.parametrize(
    ("text", "other", "figure"),
    [("$130.5B", "Class B", "$130.5 billion"), ("$130.5 billion", "in billion USD", "$130.5B")],
    ids=["letter-wanted", "word-wanted"],
)
@pytest.mark.parametrize(
    ("others", "at", "shown"),
    [
        ((0, 1, 2, 3, 4), 60, (0, 1, 2, 60)),
        ((0, 1, 2, 3), 4, (0, 1, 2, 4)),
        ((0, 1, 2, 3, 4, 5, 6, 7), 8, (0, 1, 2, 8)),
        ((3, 10, 20, 30, 41, 50, 69), 45, (3, 10, 20, 45)),
    ],
    ids=["five-before", "four-before", "eight-before", "before-and-after"],
)
def test_the_passage_with_the_figure_is_shown_with_the_first_three_of_the_others(
    text: str, other: str, figure: str, others: tuple[int, ...], at: int, shown: tuple[int, ...]
) -> None:
    _assert_closest(text, {**dict.fromkeys(others, other), at: figure}, *shown)


@pytest.mark.parametrize(
    "on_page",
    ["Revenue in USD billions 130.5", "130.5", "130.5 points", "USD130.5bn"],
    ids=["unit-in-a-heading", "no-unit", "another-word", "touching-letters"],
)
def test_the_number_is_enough_whatever_stands_beside_it_on_the_page(on_page: str) -> None:
    _assert_closest("$130.5B", {**_five("Class B"), 7: on_page}, 0, 1, 2, 7)


@pytest.mark.parametrize(
    ("text", "other", "figure"),
    [
        ("revenue of $130.5B", "revenue of", "Revenue was $130.5 billion"),
        ("revenue of $130.5 billion", "revenue of", "Revenue was $130.5B"),
        ("data center revenue of $130.5B", "data center revenue", "revenue of $130.5 billion"),
        ("2024 revenue $130.5B", "revenue in 2024", "Revenue was $130.5 billion"),
        ("$130.5B in 2024", "in 2024", "in all $130.5 billion"),
        ("$60.9B or $130.5B", "Class B or C", "$60.9 billion or more"),
        ("$60.9B or $130.5B", "Class B or C", "$130.5 billion or more"),
    ],
    ids=["letter", "word", "three-of-six", "year-before", "year-after", "first-of-two", "second-of-two"],
)
def test_among_passages_with_equally_many_of_the_words_the_one_with_the_figure_is_chosen_first(
    text: str, other: str, figure: str
) -> None:
    _assert_closest(text, {**_five(other), 7: figure}, 0, 1, 2, 7)


# --------------------------------------------------------------------------- what a figure with a unit is


@pytest.mark.parametrize("gap", ["", " "], ids=["touching", "after-a-space"])
@pytest.mark.parametrize(
    ("unit", "on_page"),
    [
        ("K", "thousand"),
        ("k", "thousand"),
        ("M", "million"),
        ("m", "million"),
        ("B", "billion"),
        ("b", "billion"),
        ("T", "trillion"),
        ("t", "trillion"),
        ("bn", "billion"),
        ("BN", "billion"),
        ("mn", "million"),
        ("Mn", "million"),
        ("tn", "trillion"),
        ("TN", "trillion"),
        ("thousand", "K"),
        ("Thousand", "K"),
        ("million", "M"),
        ("MILLION", "M"),
        ("billion", "bn"),
        ("Billion", "bn"),
        ("trillion", "T"),
        ("TRILLION", "T"),
    ],
)
def test_each_unit_makes_a_figure_in_any_case(unit: str, on_page: str, gap: str) -> None:
    _assert_closest(f"4.2{gap}{unit}", {**_five(f"column {unit}"), 7: f"4.2 {on_page}"}, 0, 1, 2, 7)


@pytest.mark.parametrize(
    ("text", "other", "figure"),
    [
        ("1,250K", "column K", "1,250 thousand"),
        ("1,250K", "column K", "1250 thousand"),
        ("1250 K", "column K", "1,250 thousand"),
        ("1,234,567K", "column K", "1,234,567 thousand"),
        ("12bn", "column bn", "12 billion"),
        ("USD47,312M", "in USD M", "USD 47,312 million"),
        ("(€4.2bn)", "column bn", "€4.2 billion"),
    ],
    ids=["comma-in-both", "comma-wanted", "comma-on-the-page", "two-commas", "whole", "letters-before", "in-brackets"],
)
def test_a_figures_number_is_the_whole_number_however_it_is_written(text: str, other: str, figure: str) -> None:
    _assert_closest(text, {**_five(other), 7: figure}, 0, 1, 2, 7)


# --------------------------------------------------------------------------- which four, and in which order


@pytest.mark.parametrize(
    ("others", "figures", "shown"),
    [
        ((0, 1, 2, 3, 4), (6, 8, 11, 15, 20), (6, 8, 11, 15)),
        ((0, 1, 2, 3, 4), (6, 8, 11, 15), (6, 8, 11, 15)),
        ((0, 1, 2, 3, 4), (6, 8, 11), (0, 6, 8, 11)),
        ((0, 1, 2, 3, 4), (6, 8), (0, 1, 6, 8)),
        ((0, 3, 5, 7, 9), (2, 8), (0, 2, 3, 8)),
    ],
    ids=["five-figures", "four-figures", "three-figures", "two-figures", "figures-between-the-others"],
)
def test_at_most_four_are_chosen_figures_first_and_stand_in_the_pages_order(
    others: tuple[int, ...], figures: tuple[int, ...], shown: tuple[int, ...]
) -> None:
    _assert_closest("$130.5B", {**dict.fromkeys(others, "Class B"), **dict.fromkeys(figures, "$130.5 billion")}, *shown)


@pytest.mark.parametrize(
    ("others", "figures", "shown"),
    [
        ((1, 2, 3, 4, 5), (0,), (0, 1, 2, 3)),
        ((0, 1, 2), (3,), (0, 1, 2, 3)),
        ((0, 1), (5,), (0, 1, 5)),
        ((), (1, 4, 6, 9, 12), (1, 4, 6, 9)),
    ],
    ids=["figure-first-on-the-page", "four-in-all", "three-in-all", "figures-alone"],
)
def test_where_the_pages_order_already_shows_the_figure_nothing_changes(
    others: tuple[int, ...], figures: tuple[int, ...], shown: tuple[int, ...]
) -> None:
    _assert_closest("$130.5B", {**dict.fromkeys(others, "Class B"), **dict.fromkeys(figures, "$130.5 billion")}, *shown)


# --------------------------------------------------------------------------- a figure that is not on the page


@pytest.mark.parametrize(
    ("text", "other", "on_page"),
    [
        ("$142.3B", "Class B", "$130.5 billion"),
        ("$142.3 billion", "in billion USD", "$130.5 billion"),
        ("$142.3 billion", "in billion USD", "$2,142.3 billion"),
        ("$142.3 billion", "in billion USD", "$142.35 billion"),
        ("$142.3 billion", "in billion USD", "$142 billion"),
    ],
    ids=["letter", "word", "end-of-a-longer-number", "start-of-a-longer-number", "without-its-decimals"],
)
def test_a_figure_whose_number_is_nowhere_on_the_page_changes_nothing(text: str, other: str, on_page: str) -> None:
    _assert_closest(text, {**_five(other), 7: on_page}, 0, 1, 2, 3)


# --------------------------------------------------------------------------- how many of the words still comes first


@pytest.mark.parametrize("at", [0, 10], ids=["before-them", "after-them"])
def test_passages_with_more_of_the_words_come_before_one_with_fewer_and_the_figure(at: int) -> None:
    says = {**dict.fromkeys((2, 4, 6, 8), "revenue of Class B"), at: "Revenue was $130.5 billion"}
    _assert_closest("revenue of $130.5B", says, 2, 4, 6, 8)


def test_the_figure_is_chosen_first_for_the_places_that_passages_with_more_of_the_words_leave() -> None:
    says = {
        **dict.fromkeys((0, 1, 2), "revenue of"),
        **dict.fromkeys((5, 9), "revenue of Class B"),
        12: "Revenue was $130.5 billion",
    }
    _assert_closest("revenue of $130.5B", says, 0, 5, 9, 12)


@pytest.mark.parametrize(
    ("text", "on_page"),
    [
        ("data center revenue of $130.5B", "$130.5 billion"),
        ("data center revenue of $130.5B", "Revenue was $130.5 billion"),
        ("fiscal revenue of $130.5B", "Revenue was $130.5 billion"),
    ],
    ids=["one-of-six", "two-of-six", "two-of-five"],
)
def test_a_passage_with_the_figure_and_fewer_than_half_of_the_words_is_not_shown(text: str, on_page: str) -> None:
    assert search_in(_page({7: on_page}), text) == "Not found word for word in 84,000 characters."
    _assert_closest(text, {7: on_page, 9: "fiscal data center revenue of"}, 9)


@pytest.mark.parametrize(
    ("text", "on_page"),
    [
        ("data center revenue of $130.5B", "Data center: $130.5 billion"),
        ("fiscal revenue of $130.5B", "Fiscal revenue was $130.5 billion"),
    ],
    ids=["three-of-six", "three-of-five"],
)
def test_a_passage_with_the_figure_and_half_of_the_words_is_shown(text: str, on_page: str) -> None:
    _assert_closest(text, {7: on_page}, 7)


# --------------------------------------------------------------------------- what is no figure with a unit


def test_passages_with_a_year_and_passages_with_the_other_word_are_chosen_in_the_pages_order() -> None:
    says = {**dict.fromkeys((0, 2, 4), "Rotterdam"), **dict.fromkeys((1, 3, 5), "the year 2024")}
    _assert_closest("Rotterdam 2024", says, 0, 1, 2, 3)


@pytest.mark.parametrize(
    ("text", "other", "number"),
    [
        ("Rotterdam 2024", "Rotterdam", "the year 2024"),
        ("2024 Rotterdam", "Rotterdam", "the year 2024"),
        ("Table 7 C", "Table C", "Table 7"),
        ("12 months", "months", "12 weeks"),
        ("3 metres", "metres", "3 feet"),
        ("2024 budget", "budget", "the year 2024"),
        ("20 km", "km", "20 miles"),
        ("5 tons", "tons", "5 crates"),
        ("16GB", "GB", "16 slots"),
    ],
)
def test_a_number_without_a_unit_gets_no_preference(text: str, other: str, number: str) -> None:
    _assert_closest(text, {**_five(other), 7: number}, 0, 1, 2, 3)


@pytest.mark.parametrize(
    ("text", "other", "number"),
    [
        ("Class B 2024", "Class B", "Class of 2024"),
        ("B 130.5", "Class B", "130.5 points"),
        ("B130.5", "Class B", "130.5 points"),
        ("billion 130.5", "in billion USD", "130.5 points"),
        ("2024 Class B", "Class B", "Class of 2024"),
        ("Series 2024, B", "Series B", "Series of 2024"),
        ("Table 7-B", "Table B", "Table 7"),
    ],
)
def test_a_unit_that_does_not_directly_follow_the_number_makes_no_figure(text: str, other: str, number: str) -> None:
    _assert_closest(text, {**_five(other), 7: number}, 0, 1, 2, 3)


# --------------------------------------------------------------------------- found word for word


@pytest.mark.parametrize(
    ("text", "as_wanted", "another_way"),
    [("$130.5B", "130.5 b", "$130.5 billion"), ("$130.5 billion", "130.5 Billion", "$130.5B")],
    ids=["letter-wanted", "word-wanted"],
)
@pytest.mark.parametrize(
    ("at", "shown"),
    [((7,), (7,)), ((7, 9, 13, 21, 30), (7, 9, 13, 21))],
    ids=["once", "five-times"],
)
def test_a_figure_found_word_for_word_is_shown_without_its_other_spellings(
    text: str, as_wanted: str, another_way: str, at: tuple[int, ...], shown: tuple[int, ...]
) -> None:
    page = _page({**_five(another_way), **dict.fromkeys(at, as_wanted)})
    assert search_in(page, text) == f"Found in {len(at)} passage(s) of 84,000 characters.{_passages(page, shown)}"
