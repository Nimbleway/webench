"""Which ``schema_version`` of a record ``read_json_record`` and ``read_jsonl`` read: every one its model names, or, for
a model that names none, its default version, else 1."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict

from webench.errors import CorruptRecord, UnknownSchemaVersion
from webench.store import read_json_record, read_jsonl


class OldAndNew(BaseModel):
    """Written at 2; a file without the field is from before it."""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1, 2] = 1
    name: str


class WithAGap(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[7, 9] = 9
    name: str


class NoDefault(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[3, 4]
    name: str


class NoField(BaseModel):
    name: str


class AnyIntFrom3(BaseModel):
    schema_version: int = 3
    name: str


class AnyIntNoDefault(BaseModel):
    schema_version: int
    name: str


Read = Callable[[Path, type[BaseModel]], BaseModel | None]


def only_line(path: Path, model: type[BaseModel]) -> BaseModel | None:
    (record,) = read_jsonl(path, model)
    return record


READERS = pytest.mark.parametrize(
    "read", [pytest.param(read_json_record, id="json"), pytest.param(only_line, id="jsonl")]
)


def written(path: Path, *rows: dict[str, Any]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def refusal(read: Callable[[Path, type[BaseModel]], object], path: Path, model: type[BaseModel]) -> set[int]:
    """The numbers the refusal gives beside the file it names."""
    with pytest.raises(UnknownSchemaVersion) as refused:
        read(path, model)
    message = str(refused.value)
    assert path.name in message
    return {int(number) for number in re.findall(r"\d+", message.replace(str(path), ""))}


@READERS
@pytest.mark.parametrize(
    ("model", "version"), [(OldAndNew, 1), (OldAndNew, 2), (WithAGap, 7), (WithAGap, 9), (NoDefault, 3), (NoDefault, 4)]
)
def test_a_record_is_read_at_every_version_its_model_names(
    tmp_path: Path, read: Read, model: type[BaseModel], version: int
) -> None:
    record = read(written(tmp_path / "record.json", {"schema_version": version, "name": "a"}), model)
    assert record is not None and record.model_dump() == {"schema_version": version, "name": "a"}


@READERS
@pytest.mark.parametrize(
    ("model", "found", "says"),
    [
        (OldAndNew, 0, {0, 1, 2}),
        (OldAndNew, 3, {1, 2, 3}),
        (OldAndNew, "2", {1, 2}),
        (WithAGap, 6, {6, 7, 9}),
        (WithAGap, 8, {7, 8, 9}),
        (WithAGap, 10, {7, 9, 10}),
        (NoDefault, 1, {1, 3, 4}),
        (NoDefault, 2, {2, 3, 4}),
        (NoDefault, 5, {3, 4, 5}),
    ],
)
def test_a_version_its_model_does_not_name_is_refused_with_the_file_the_version_and_those_read(
    tmp_path: Path, read: Read, model: type[BaseModel], found: object, says: set[int]
) -> None:
    """The record also has a field this code doesn't know, as a later version's would: the version is what's wrong."""
    path = written(tmp_path / "record.json", {"schema_version": found, "name": "a", "added_later": True})
    assert refusal(read, path, model) >= says


@READERS
@pytest.mark.parametrize(("model", "version"), [(OldAndNew, 1), (WithAGap, 9)])
def test_a_record_without_the_field_is_read_at_its_models_default_version(
    tmp_path: Path, read: Read, model: type[BaseModel], version: int
) -> None:
    record = read(written(tmp_path / "record.json", {"name": "a"}), model)
    assert record is not None and record.model_dump() == {"schema_version": version, "name": "a"}


def test_a_record_at_a_named_version_that_does_not_fit_its_model_is_corrupt(tmp_path: Path) -> None:
    path = written(tmp_path / "record.json", {"schema_version": 2})
    with pytest.raises(CorruptRecord, match="record.json"):
        read_json_record(path, OldAndNew)


@pytest.mark.parametrize("position", [0, 1, 2], ids=["first", "middle", "last"])
def test_one_jsonl_file_holds_records_of_every_named_version_and_is_refused_for_one_of_another(
    tmp_path: Path, position: int
) -> None:
    rows: list[dict[str, Any]] = [{"schema_version": 7, "name": "a"}, {"name": "b"}, {"schema_version": 9, "name": "c"}]
    read = read_jsonl(written(tmp_path / "records.jsonl", *rows), WithAGap)
    assert [(record.schema_version, record.name) for record in read] == [(7, "a"), (9, "b"), (9, "c")]

    rows[position] = {"schema_version": 8, "name": "d"}
    assert refusal(read_jsonl, written(tmp_path / "records.jsonl", *rows), WithAGap) >= {7, 8, 9}


@READERS
@pytest.mark.parametrize(
    ("model", "version", "refused"),
    [
        pytest.param(NoField, 1, (0, 2), id="no field"),
        pytest.param(AnyIntFrom3, 3, (1, 2, 4), id="an int, 3 by default"),
        pytest.param(AnyIntNoDefault, 1, (0, 2), id="an int, no default"),
    ],
)
def test_a_model_that_names_no_versions_is_read_at_its_default_version_else_at_1(
    tmp_path: Path, read: Read, model: type[BaseModel], version: int, refused: tuple[int, ...]
) -> None:
    record = read(written(tmp_path / "record.json", {"schema_version": version, "name": "a"}), model)
    assert record is not None and record.model_dump()["name"] == "a"
    for found in refused:
        path = written(tmp_path / "record.json", {"schema_version": found, "name": "a"})
        assert refusal(read, path, model) >= {found, version}
