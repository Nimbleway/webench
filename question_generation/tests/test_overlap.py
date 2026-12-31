"""Overlap with earlier sets: by id, normalised text, source page and Federal Register document number."""

import json
from pathlib import Path

import pytest

from question_generation import overlap

GOV = "https://www.govinfo.gov/content/pkg/FR-2026-12-07/html/2026-12345.htm"
FEDREG = "https://www.federalregister.gov/documents/2026/12/07/2026-12345/an-invented-rule"


def row(rid: str, query: str, url: str = "", category: str = "people") -> dict[str, str]:
    return {"id": rid, "query": query, "source_url": url, "category": category}


EARLIER = [
    row("old:1", "Who leads Example Corp now?", "https://example.com/ceo"),
    row("old:2", "What changed in the invented rule?", FEDREG, "gov/legal"),
]


def kinds(found: list[overlap.Overlap]) -> dict[str, list[str]]:
    by: dict[str, list[str]] = {}
    for o in found:
        by.setdefault(o.kind, []).append(o.id)
    return by


def test_fr_document_from_federal_register_and_govinfo_urls() -> None:
    assert overlap.fr_document(FEDREG) == "2026-12345"
    assert overlap.fr_document(GOV) == "2026-12345"
    assert overlap.fr_document("https://example.com/2026-12345") is None
    assert overlap.fr_document("") is None


def test_normalised_text_ignores_case_space_punctuation_and_as_of_suffix() -> None:
    assert overlap.normalise("  WHO leads  Example corp now? ") == overlap.normalise("who leads example corp now")
    assert overlap.normalise("Who leads?\n\n(Asked as of 2026-12-01.)") == overlap.normalise("who leads")


def test_overlap_by_id() -> None:
    earlier = overlap.index(EARLIER)
    found = overlap.find(earlier, [row("old:1", "Something else entirely", "https://x.org")])
    assert kinds(found) == {"id": ["old:1"]}
    assert earlier.ids == {"old:1", "old:2"}


def test_overlap_by_text_differing_only_in_case_and_space() -> None:
    found = overlap.find(overlap.index(EARLIER), [row("new:1", "who  LEADS example corp now?", "https://x.org")])
    assert kinds(found) == {"text": ["new:1"]}


def test_overlap_by_source_url() -> None:
    found = overlap.find(overlap.index(EARLIER), [row("new:2", "A new question", "https://example.com/ceo")])
    assert kinds(found) == {"source_url": ["new:2"]}


def test_overlap_by_federal_register_document_across_hosts() -> None:
    found = overlap.find(overlap.index(EARLIER), [row("new:3", "A new rule question", GOV, "gov/legal")])
    assert kinds(found) == {"fr_document": ["new:3"]}


def test_the_other_pages_of_a_joined_question_overlap_too() -> None:
    joined = row("old", "One?", "https://example.com/a") | {"linked_urls": ["https://example.com/b", FEDREG]}
    new = [row("n1", "Two?", "https://example.com/b"), row("n2", "Three?", GOV), row("n3", "Four?", "https://e.org/")]
    assert kinds(overlap.find(overlap.index([joined]), new)) == {"source_url": ["n1"], "fr_document": ["n2"]}
    again = row("n4", "Five?", "https://example.com/c") | {"linked_urls": ["https://example.com/a"]}
    assert kinds(overlap.find(overlap.index([joined]), [again])) == {"source_url": ["n4"]}


def test_an_empty_source_url_never_overlaps() -> None:
    earlier = [row("old:9", "An old question", "")]
    assert overlap.find(overlap.index(earlier), [row("new:9", "A new question", "")]) == []


def test_no_overlap_is_empty() -> None:
    assert overlap.find(overlap.index(EARLIER), [row("new:4", "Fresh question", "https://fresh.org")]) == []


def test_duplicates_inside_the_new_set() -> None:
    rows = [
        row("a", "Same question?", "https://a.org"),
        row("b", "same QUESTION", "https://b.org"),
        row("c", "Other", GOV, "gov/legal"),
        row("d", "Another", GOV.replace("FR-2026-12-07", "FR-2026-12-08"), "gov/legal"),
    ]
    found = overlap.find(overlap.Index(), rows)
    assert kinds(found) == {"text": ["b"], "fr_document": ["d"]}


def test_read_set_takes_a_file_or_a_folder(tmp_path: Path) -> None:
    (tmp_path / "set_a").mkdir()
    (tmp_path / "set_a" / "kept.jsonl").write_text(json.dumps(EARLIER[0]) + "\n")
    (tmp_path / "set_a" / "events.jsonl").write_text(json.dumps(row("not-a-question", "x")) + "\n")
    (tmp_path / "set_a" / "tier").mkdir()
    (tmp_path / "set_a" / "tier" / "questions.jsonl").write_text(json.dumps(EARLIER[1]) + "\n")
    (tmp_path / "questions_b.json").write_text(json.dumps({"questions": [{"id": "b:1", "question": "Q?"}]}))
    rows = [*overlap.read_set(tmp_path / "set_a"), *overlap.read_set(tmp_path / "questions_b.json")]
    assert sorted(r["id"] for r in rows) == ["b:1", "old:1", "old:2"]
    assert overlap.index(rows).texts == {
        overlap.normalise(EARLIER[0]["query"]),
        overlap.normalise(EARLIER[1]["query"]),
        overlap.normalise("Q?"),
    }


def test_fr_document_needs_an_official_host_and_a_whole_number() -> None:
    assert overlap.fr_document("https://example.com/?from=govinfo.gov/2026-12345") is None
    assert overlap.fr_document("https://notgovinfo.gov/2026-12345") is None
    assert overlap.fr_document("https://www.govinfo.gov/content/pkg/x/2026-123456.htm") is None
    assert overlap.fr_document("https://www.govinfo.gov/content/pkg/x/12026-12345.htm") is None
    assert overlap.fr_document("http://[not-a-url/2026-12345") is None


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("test.jsonl", json.dumps(EARLIER[0]) + "\n"),
        ("kept.jsonl", ""),
        ("questions.json", json.dumps({"rows": [EARLIER[0]]})),
        ("questions.jsonl", json.dumps({"note": "no id, text or page"}) + "\n"),
    ],
)
def test_an_earlier_set_with_no_question_rows_is_refused(tmp_path: Path, name: str, text: str) -> None:
    (tmp_path / "set_a").mkdir()
    (tmp_path / "set_a" / name).write_text(text)
    with pytest.raises(overlap.NoQuestionRows, match="set_a"):
        overlap.read_set(tmp_path / "set_a")
