"""``find_in_page`` and the numbers that touch letters: on "$130.5B" the number 130.5 stands on its own, as a whole.

The pages are made up, in lines of 100 characters that name their number (``L0012 ...``). A passage is 1,500 characters
and starts 1,200 after the one before, so on a page of 3,000 the first is lines 0 to 14 and the second lines 12 to 26.
"""

from __future__ import annotations

import timeit

import pytest

from fakes import search_in


def _lines(first: int, stop: int, says: dict[int, str] | None = None) -> str:
    """Lines ``first`` to ``stop - 1`` of a page, 100 characters each; line ``n`` says ``says[n]``."""
    told = says or {}
    return "".join(
        f"L{n:04d} {told.get(n, '')} {'lorem ipsum dolor sit amet ' * 4}"[:99] + "|" for n in range(first, stop)
    )


def _put(page: str, at: int, text: str) -> str:
    """``page`` with ``text`` written over it from character ``at``."""
    return page[:at] + text + page[at + len(text) :]


def _page_that_says(on_page: str) -> str:
    """A page of 3,000 characters whose first passage alone says ``on_page``."""
    page = _lines(0, 30, {5: on_page})
    assert len(page) == 3_000 and page.index(on_page) == 506
    return page


def _assert_found_in_the_first_passage(on_page: str, text: str) -> None:
    page = _page_that_says(on_page)
    assert search_in(page, text) == f"Found in 1 passage(s) of 3,000 characters.\n\n[...] {page[:1_500]} [...]"


# --------------------------------------------------------------------------- a number that touches letters is found


@pytest.mark.parametrize(
    ("text", "on_page"),
    [
        ("130.5", "$130.5B"),
        ("$130.5", "$130.5B"),
        ("$130.5B", "$130.5B"),
        ("130.5 B", "$130.5B"),
        ("2025", "FY2025"),
        ("FY2025", "FY 2025"),
        ("FY 2025", "FY2025"),
        ("16 GB", "16GB"),
        ("16GB", "16 GB"),
        ("3.5", "3.5x"),
        ("35", "A35"),
        ("47,312", "47,312百万円"),
        ("47312", "47,312百万円"),
        ("47,312", "USD47,312"),
        ("47312", "USD47,312"),
        ("47,312", "$47,312M"),
        ("47312", "$47,312M"),
        ("2024", "2024年"),
        ("47,312.00", "CHF47,312.00"),
    ],
)
def test_a_number_that_touches_letters_is_found(text: str, on_page: str) -> None:
    _assert_found_in_the_first_passage(on_page, text)


@pytest.mark.parametrize(
    ("text", "on_page"),
    [
        ("100", "H100GPU"),
        ("Q3 FY25", "Q3FY25"),
        ("Q3FY25", "Q3 FY 25"),
        ("130.5b", "$130.5 B"),
        ("fy 2025", "FY2025"),
        ("usd 47312", "USD47,312"),
        ("FY2025 revenue: $130.5B", "fy 2025, Revenue 130.5 b"),
    ],
)
def test_letters_on_both_sides_of_a_number_and_in_either_case_are_words_of_their_own(text: str, on_page: str) -> None:
    _assert_found_in_the_first_passage(on_page, text)


@pytest.mark.parametrize(
    ("text", "on_page"),
    [
        ("2024", "2024г."),
        ("2024", "2024년"),
        ("2024", "2024में"),
        ("2024", "ב2024"),
        ("2024", "سنة2024"),
        ("350", "350μg"),
        ("350", "é350é"),
        ("2024年", "2024 年"),
        ("売上高 47312", "売上高47,312百万円"),
    ],
    ids=["cyrillic", "hangul", "devanagari", "hebrew", "arabic", "greek", "accented", "han-in-the-text", "han-before"],
)
def test_letters_of_any_script_count_as_letters(text: str, on_page: str) -> None:
    _assert_found_in_the_first_passage(on_page, text)


@pytest.mark.parametrize(
    ("text", "on_page"), [("fiscal 2024", "fiscal_2024"), ("47312 total", "47,312_total"), ("FY_2024", "FY2024")]
)
def test_an_underscore_beside_a_number_is_punctuation(text: str, on_page: str) -> None:
    _assert_found_in_the_first_passage(on_page, text)


@pytest.mark.parametrize(("text", "page"), [("130.5", "130.5B"), ("2025", "FY2025"), ("16 GB", "16GB")])
def test_a_number_that_touches_letters_is_found_where_the_page_starts_and_ends(text: str, page: str) -> None:
    assert search_in(page, text) == f"Found in 1 passage(s) of {len(page)} characters.\n\n[...] {page} [...]"


@pytest.mark.parametrize(
    ("at", "on_page", "text", "shown"),
    [
        (1_198, "FY2024", "2024", [(0, 1_500), (1_200, 2_700)]),
        (1_198, "FY2024", "FY2024", [(0, 1_500)]),
        (1_496, "2024M", "2024", [(0, 1_500), (1_200, 2_700)]),
        (1_496, "2024M", "2024M", [(1_200, 2_700)]),
    ],
    ids=["number-starts-the-second", "letters-before-it", "number-ends-the-first", "letters-after-it"],
)
def test_a_passages_border_between_letters_and_a_number_cuts_no_word(
    at: int, on_page: str, text: str, shown: list[tuple[int, int]]
) -> None:
    page = _put(_lines(0, 30), at - 1, f" {on_page} ")
    assert len(page) == 3_000 and page.index(on_page) == at
    passages = "".join(f"\n\n[...] {page[start:stop]} [...]" for start, stop in shown)
    assert search_in(page, text) == f"Found in {len(shown)} passage(s) of 3,000 characters.{passages}"


# --------------------------------------------------------------------------- a part of a number is not


@pytest.mark.parametrize(
    ("text", "on_page"),
    [
        ("312", "47,312M"),
        ("312", "47,312百万円"),
        ("35", "3.5x"),
        ("5", "3.5x"),
        ("30.5", "$130.5B"),
        ("2024", "FY120245"),
        ("47", "USD47,312"),
        ("130", "$130.5B"),
        ("202", "2024年"),
        ("025", "FY2025"),
    ],
)
def test_a_part_of_a_number_that_touches_letters_is_not_found(text: str, on_page: str) -> None:
    assert search_in(_page_that_says(on_page), text) == "Not found word for word in 3,000 characters."


@pytest.mark.parametrize(
    ("text", "on_page"),
    [
        ("$130.5B", "$30.5B"),
        ("FY2025", "FY20251"),
        ("16GB", "116GB"),
        ("16 GB", "16GBps"),
        ("Y2025", "FY2025"),
        ("47,312M", "312M"),
    ],
)
def test_a_number_with_its_letters_is_not_found_on_a_longer_or_shorter_one(text: str, on_page: str) -> None:
    assert search_in(_page_that_says(on_page), text).startswith("Not found word for word in 3,000 characters")


@pytest.mark.parametrize(
    ("at", "on_page", "text"),
    [
        (1_198, "FY312024", "2024"),
        (1_197, "47,312M", "312"),
        (1_199, "130.5B", "30.5"),
        (1_198, "3.5x", "5"),
        (1_496, "202431M", "2024"),
        (1_498, "47,312M", "47"),
        (1_497, "130.5B", "130"),
    ],
)
def test_a_number_cut_by_a_passages_border_is_not_found_by_its_part(at: int, on_page: str, text: str) -> None:
    page = _put(_lines(0, 30), at - 1, f" {on_page} ")
    assert len(page) == 3_000 and page.index(on_page) == at
    assert search_in(page, text) == "Not found word for word in 3,000 characters."


# --------------------------------------------------------------------------- the closest passage


@pytest.mark.parametrize(
    ("text", "on_page"),
    [("$130.5B", "revenue of $130.5 billion"), ("130.5 billion", "revenue of $130.5B")],
    ids=["letters-in-the-text", "letters-on-the-page"],
)
def test_the_passage_that_states_the_number_with_another_unit_is_the_closest(text: str, on_page: str) -> None:
    says = {317: on_page}
    page = _lines(0, 840, says)
    assert len(page) == 84_000
    assert search_in(page, text) == (
        f"Not found word for word in 84,000 characters; the closest passages.\n\n[...] {_lines(312, 327, says)} [...]"
    )


def test_a_passage_that_states_a_longer_number_with_another_unit_is_not_the_closest() -> None:
    page = _lines(0, 840, {317: "revenue of $2,130.5 billion"})
    assert len(page) == 84_000
    assert search_in(page, "$130.5B") == "Not found word for word in 84,000 characters."


# --------------------------------------------------------------------------- thousands separators, dates and releases


@pytest.mark.parametrize(
    ("text", "on_page"),
    [
        ("123456", "123,456"),
        ("1234", "1,234"),
        ("2024", "May 5,2024"),
        ("12345.67", "12,345.67"),
        ("2024", "12.05.2024"),
        ("3.3", "v3.3"),
        ("1234567", "USD1,234,567M"),
        ("2024", "12.05.2024年"),
    ],
)
def test_separators_and_the_dots_of_a_date_leave_each_number_whole(text: str, on_page: str) -> None:
    _assert_found_in_the_first_passage(on_page, text)


@pytest.mark.parametrize(
    ("text", "on_page"),
    [
        ("1234567", "1234,567"),
        ("123", "1,23"),
        ("12345", "1,2345"),
        ("52024", "May 5,2024"),
        ("3.3", "v3.3.1"),
        ("1234567", "USD1234,567M"),
        ("12345", "USD1,2345M"),
        ("3.3", "3.3.1b"),
    ],
)
def test_a_comma_or_dot_that_only_separates_numbers_does_not_join_them(text: str, on_page: str) -> None:
    assert search_in(_page_that_says(on_page), text) == "Not found word for word in 3,000 characters."


# --------------------------------------------------------------------------- the time a search takes


@pytest.mark.parametrize(
    ("repeated", "text", "says"),
    [
        ("1a", "7b", "Not found word for word in "),
        ("1a", "a1", "Found in "),
        ("1.1.1a", "7b", "Not found word for word in "),
        ("1,234", "7b", "Not found word for word in "),
        ("1,234", "2341", "Found in "),
        (",234", "7b", "Not found word for word in "),
        ("1.", "7b", "Not found word for word in "),
        ("7", "7b", "Not found word for word in "),
        ("b", "7b", "Not found word for word in "),
    ],
    ids=["1a", "1a-found", "1.1.1a", "1,234", "1,234-found", "one-long-number", "dots", "digits", "letters"],
)
def test_the_time_a_search_takes_grows_with_the_page_and_not_with_its_square(
    repeated: str, text: str, says: str
) -> None:
    def seconds(chars: int) -> float:
        page = (repeated * chars)[:chars]
        result = search_in(page, text)
        assert result.startswith(says) and f" {chars:,} characters" in result
        return min(timeit.repeat(lambda: search_in(page, text), number=1, repeat=3))

    # Ten times the page takes about 10 times as long, and about 100 times if the time grows with the square. Only the
    # ratio counts, so a slow machine passes; a busy one slows some runs, hence the fastest of three. The short pages
    # come first: some patterns take hours on the longest.
    before = seconds(1_000)
    for chars in (10_000, 100_000, 1_000_000):
        now = seconds(chars)
        assert now < 30 * before
        before = now
