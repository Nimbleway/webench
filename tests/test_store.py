"""Run-folder IO."""

from pathlib import Path

import pytest

from tests.fixtures import SCORER, response
from webench.errors import CorruptRecord, UnknownSchemaVersion
from webench.models import Response
from webench.store import RunFolder, append_jsonl, read_jsonl


def test_partial_last_line_is_skipped(tmp_path: Path) -> None:
    good = response("q1").model_dump_json()
    path = tmp_path / "responses.jsonl"
    path.write_text(f"{good}\n{good[:20]}")  # a crash cut the last line
    assert [r.prompt_id for r in read_jsonl(path, Response)] == ["q1"]

    path.write_text(f"{good}\n{{not json\n{good}\n")
    with pytest.raises(CorruptRecord, match="line 2"):
        read_jsonl(path, Response)


def test_a_last_line_cut_inside_a_character_is_skipped(tmp_path: Path) -> None:
    good = response("q1").model_copy(update={"text": "café"}).model_dump_json().encode("utf-8")
    cut = good[: good.index("é".encode()) + 1]  # the first of é's two bytes
    path = tmp_path / "responses.jsonl"
    path.write_bytes(good + b"\n" + cut)
    assert [r.prompt_id for r in read_jsonl(path, Response)] == ["q1"]

    path.write_bytes(good + b"\n" + cut + b"\n" + good + b"\n")
    with pytest.raises(CorruptRecord, match=r"line 2: not valid JSON \(not UTF-8\)"):
        read_jsonl(path, Response)


def test_unknown_schema_version_raises(tmp_path: Path) -> None:
    path = tmp_path / "responses.jsonl"
    path.write_text(response("q1").model_dump_json().replace('"schema_version":1', '"schema_version":2') + "\n")
    with pytest.raises(UnknownSchemaVersion):
        read_jsonl(path, Response)


def test_a_missing_file_reads_as_empty(tmp_path: Path) -> None:
    assert read_jsonl(tmp_path / "nope.jsonl", Response) == []


def test_append_then_read_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "responses.jsonl"
    a, b = response("q1"), response("q2", status="vendor_error")
    append_jsonl(path, a)
    append_jsonl(path, b)
    assert read_jsonl(path, Response) == [a, b]
    assert path.read_text().count("\n") == 2


def test_verdict_files_are_one_per_scorer_version(tmp_path: Path) -> None:
    folder = RunFolder(tmp_path)
    path = folder.verdicts(SCORER)
    assert path.parent == tmp_path / "verdicts" and path.suffix == ".jsonl" and "/" not in path.name
    path.parent.mkdir()
    path.write_text("")
    folder.verdicts("other@2").write_text("")
    assert sorted(folder.scorer_versions()) == sorted([SCORER, "other@2"])


def test_append_after_a_crash_drops_the_partial_line(tmp_path: Path) -> None:
    path = tmp_path / "responses.jsonl"
    first, second = response("q1"), response("q2")
    append_jsonl(path, first)
    with path.open("a") as f:
        f.write('{"response_id": "half-writt')  # a crash mid-write
    append_jsonl(path, second)
    assert [r.prompt_id for r in read_jsonl(path, Response)] == ["q1", "q2"]


def test_append_keeps_a_whole_last_record_without_a_newline(tmp_path: Path) -> None:
    """A copied or hand-edited file can lose its last newline: the record is still read, so it isn't dropped."""
    path = tmp_path / "responses.jsonl"
    path.write_text(response("q1").model_dump_json())
    assert [r.prompt_id for r in read_jsonl(path, Response)] == ["q1"]
    append_jsonl(path, response("q2"))
    assert [r.prompt_id for r in read_jsonl(path, Response)] == ["q1", "q2"]


def test_append_to_a_file_holding_only_a_partial_line(tmp_path: Path) -> None:
    path = tmp_path / "responses.jsonl"
    path.write_text('{"response_id": "half')
    append_jsonl(path, response("q1"))
    assert [r.prompt_id for r in read_jsonl(path, Response)] == ["q1"]


def test_a_line_separator_inside_a_text_stays_in_its_record(tmp_path: Path) -> None:
    """Web text holds U+2028, U+2029 and U+0085, which JSON leaves unescaped: only a newline ends a record."""
    path = tmp_path / "responses.jsonl"
    first = response("q1").model_copy(update={"text": "one\u2028two\u2029three\x85four"})
    second = response("q2")
    append_jsonl(path, first)
    append_jsonl(path, second)
    assert read_jsonl(path, Response) == [first, second]
