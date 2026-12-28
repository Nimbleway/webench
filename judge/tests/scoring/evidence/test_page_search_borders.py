"""``find_in_page`` where the page's passages meet: a text that no passage holds whole, and words at a passage's first
and last character.

The pages are made up, in lines of 100 characters that name their number (``L0012 ...``). A passage is 1,500 characters
and starts 1,200 after the one before, so on a page of 6,000 they are characters 0 to 1,499, 1,200 to 2,699, 2,400 to
3,899, 3,600 to 5,099 and 4,800 to 5,999."""

from __future__ import annotations

import pytest

from fakes import search_in


def _page(*put: tuple[int, str]) -> str:
    """A page of 6,000 characters with each text of ``put`` written over it, a space on each side, from character
    ``at``."""
    page = "".join(f"L{n:04d} {'lorem ipsum dolor sit amet ' * 4}"[:99] + "|" for n in range(60))
    for at, text in put:
        page = f"{page[: at - 1]} {text} {page[at + len(text) + 1 :]}"
        assert page[at : at + len(text)] == text
    assert len(page) == 6_000
    return page


def _found(page: str, *starts: int) -> str:
    """The result that shows the passages of ``page`` that start at ``starts``."""
    passages = "".join(f"\n\n[...] {page[start : start + 1_500]} [...]" for start in starts)
    return f"Found in {len(starts)} passage(s) of 6,000 characters.{passages}"


def _clause(length: int) -> str:
    """A clause of ``length`` characters whose words, but for "article" and its numbers, stand nowhere else."""
    articles = " ".join(f"article {n}," for n in range(100, 400))
    return f"Whereas {articles}"[: length - 9] + " hereunto"


# --------------------------------------------------------------------------- a text longer than two passages share


@pytest.mark.parametrize(
    ("at", "length", "start"),
    [
        (1_150, 400, 0),
        (2_350, 400, 1_200),
        (4_799, 302, 3_600),
        (1_199, 302, 0),
        (1_100, 1_600, 0),
        (100, 2_800, 0),
    ],
    ids=["first-to-second", "second-to-third", "fourth-to-fifth", "by-one-character", "over-1500", "over-three"],
)
def test_a_text_that_no_passage_holds_whole_is_found_in_the_passage_it_starts_in(
    at: int, length: int, start: int
) -> None:
    clause = _clause(length)
    assert len(clause) == length and (start + 1_500 < at + length) and (at < start + 1_200)
    page = _page((at, clause))
    assert search_in(page, clause) == _found(page, start)


@pytest.mark.parametrize(
    ("at", "length", "start"), [(1_199, 301, 0), (1_200, 302, 1_200)], ids=["ends-the-first", "starts-the-second"]
)
def test_a_long_text_that_just_one_passage_holds_whole_is_found_there(at: int, length: int, start: int) -> None:
    clause = _clause(length)
    assert len(clause) == length
    page = _page((at, clause))
    assert search_in(page, clause) == _found(page, start)


def test_a_text_that_no_passage_holds_whole_is_found_at_each_place_it_stands() -> None:
    clause = _clause(400)
    page = _page((1_150, clause), (3_550, clause))
    assert search_in(page, clause) == _found(page, 0, 2_400)


def test_a_long_text_no_passage_holds_whole_is_found_whatever_its_case_and_punctuation() -> None:
    clause = _clause(400)
    page = _page((1_150, clause))
    assert "article 101, article" in clause
    assert search_in(page, clause.upper().replace(",", " -")) == _found(page, 0)


@pytest.mark.parametrize(("said", "asked"), [("hereunto", "hereafter"), ("Whereas", "Because")], ids=["end", "start"])
def test_a_long_text_that_differs_in_one_word_is_not_found(said: str, asked: str) -> None:
    clause = _clause(400)
    assert clause.count(said) == 1
    result = search_in(_page((1_150, clause)), clause.replace(said, asked))
    assert result.startswith("Not found word for word in 6,000 characters")


# --------------------------------------------------------------------------- a word at a passage's border


@pytest.mark.parametrize(
    ("at", "starts"),
    [
        (1_494, (0, 1_200)),
        (1_495, (0, 1_200)),
        (1_496, (1_200,)),
        (2_695, (1_200, 2_400)),
        (2_696, (2_400,)),
        (1_201, (0, 1_200)),
        (1_200, (0, 1_200)),
        (1_199, (0,)),
        (3_600, (2_400, 3_600)),
        (3_599, (2_400,)),
    ],
    ids=[
        "ends-one-before-the-first-ends",
        "ends-where-the-first-ends",
        "ends-one-after-the-first-ended",
        "ends-where-the-second-ends",
        "ends-one-after-the-second-ended",
        "starts-one-after-the-second-starts",
        "starts-where-the-second-starts",
        "starts-one-before-the-second-starts",
        "starts-where-the-fourth-starts",
        "starts-one-before-the-fourth-starts",
    ],
)
def test_a_word_counts_in_every_passage_that_holds_it_whole(at: int, starts: tuple[int, ...]) -> None:
    page = _page((at, "zebra"))
    assert search_in(page, "zebra") == _found(page, *starts)


@pytest.mark.parametrize(
    ("at", "word"), [(1_197, "airport"), (1_496, "portable")], ids=["cut-by-the-second", "cut-by-the-first"]
)
def test_the_part_of_a_word_that_a_border_cuts_off_is_not_found(at: int, word: str) -> None:
    page = _page((at, word))
    assert "port" in (page[1_200:1_204], page[1_496:1_500])
    assert search_in(page, "port") == "Not found word for word in 6,000 characters."
