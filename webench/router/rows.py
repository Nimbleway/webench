"""The labelled requests of the V1 dataset, read from the release's input files in a fetched dataset.

Rows may name people, so no error here holds a row's content: a bad row is named by file, line and field, and each
error is raised outside the ``except`` block that caught the parser's, so no exception chain carries the row either.
"""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from webench.errors import MissingTrainingInput, NoTrainingRows, UnknownTrainingLabel, UnreadableTrainingRow
from webench.hashing import pinned_bytes
from webench.models import Record
from webench.release import TrainingRowsRelease
from webench.storage import Dataset
from webench.storage.dataset import MANIFEST

TRAIN_SPLIT = "train"
ROW_SEPARATOR = b"\n"
"""JSON Lines rows end at ``\\n`` only: ``str.splitlines`` would also split a query at U+2028, U+0085 or ``\\x0c``."""


class TrainingRow(Record):
    """One labelled request. Input files carry more fields; only these are read."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    query: str
    vertical: str
    """The request's label: the method (tool) it should go to."""
    source: str
    slice: str | None = None
    split: str | None = None
    label_agreed: bool | None = None
    """For generated rows: whether a blind second labeller agreed. ``None`` when never checked."""
    source_url: str | None = None
    source_license: str | None = None


class TrainingInput(Record):
    """One input file the release names: its name, its local path, and the sha256 the dataset's manifest pins it to."""

    name: str
    path: Path
    sha256: str
    manifest: str
    """The manifest that pins it, for an error to name."""


class NumberedRow(Record):
    """A row and the file and line it was read from, so an error can name it without its content."""

    path: Path
    line: int
    row: TrainingRow


def pinned_inputs(dataset: Dataset, names: tuple[str, ...], setting: str) -> tuple[TrainingInput, ...]:
    """The files ``names`` in ``dataset``; MissingTrainingInput naming every one its manifest doesn't pin, and the
    release ``setting`` that names them."""
    pinned = {file.name: file.sha256 for file in dataset.manifest.files}
    manifest = str(dataset.root / MANIFEST)
    if missing := tuple(name for name in names if name not in pinned):
        raise MissingTrainingInput(missing, manifest, setting)
    return tuple(
        TrainingInput(name=name, path=dataset.path(name), sha256=pinned[name], manifest=manifest) for name in names
    )


def training_inputs(
    dataset: Dataset, config: TrainingRowsRelease, setting: str = "tool_table.inputs"
) -> tuple[TrainingInput, ...]:
    """The release's input files in ``dataset`` (``pinned_inputs``); ``setting`` names the release's inputs key."""
    return pinned_inputs(dataset, config.inputs, setting)


def parse_row[T: BaseModel](line: bytes, path: Path, number: int, model: type[T]) -> T:
    """The ``model`` row on ``line``, or UnreadableTrainingRow naming its field and the error's type, never its
    content."""
    try:
        return model.model_validate(json.loads(line.decode("utf-8")))
    except UnicodeDecodeError:
        field, error_type = "row", "invalid_utf8"
    except json.JSONDecodeError as e:
        field, error_type = f"column {e.colno}", "invalid_json"
    except ValidationError as e:
        first = e.errors()[0]
        field, error_type = ".".join(map(str, first["loc"])) or "row", first["type"]
    raise UnreadableTrainingRow(path=str(path), line=number, field=field, error_type=error_type)


def read_lines(training_input: TrainingInput) -> list[tuple[int, bytes]]:
    """The input's non-blank lines and their numbers, from the bytes its manifest's sha256 was checked against: read
    once."""
    path = training_input.path
    data = pinned_bytes(
        path.read_bytes(), sha256=training_input.sha256, where=str(path), pinned_by=training_input.manifest
    )
    return [(number, line) for number, line in enumerate(data.split(ROW_SEPARATOR), start=1) if line.strip()]


def _read_rows(training_input: TrainingInput) -> list[NumberedRow]:
    path = training_input.path
    return [
        NumberedRow(path=path, line=number, row=parse_row(line, path, number, TrainingRow))
        for number, line in read_lines(training_input)
    ]


def _is_benchmark_train(row: TrainingRow, config: TrainingRowsRelease) -> bool:
    return row.slice == config.benchmark_slice and row.split == TRAIN_SPLIT


def _is_agreed_extra(row: TrainingRow, config: TrainingRowsRelease) -> bool:
    return row.source in config.extra_sources and row.label_agreed is not False


def training_rows(inputs: tuple[TrainingInput, ...], config: TrainingRowsRelease) -> tuple[TrainingRow, ...]:
    """The rows a file is built from, benchmark rows first, then the extra sets', each in file order.

    That order is the order the file's keys first appear in, so it fixes its bytes. A row both benchmark
    and extra counts once, as benchmark (the original script counted it twice; V1 has none).
    NoTrainingRows when none is left; UnknownTrainingLabel when a kept row's label isn't the release's.
    """
    rows = [numbered for training_input in inputs for numbered in _read_rows(training_input)]
    benchmark = [numbered for numbered in rows if _is_benchmark_train(numbered.row, config)]
    extra = [
        numbered
        for numbered in rows
        if _is_agreed_extra(numbered.row, config) and not _is_benchmark_train(numbered.row, config)
    ]
    kept = [numbered for numbered in benchmark + extra if numbered.row.source not in config.excluded_sources]
    if not kept:
        raise NoTrainingRows()
    if bad := next((numbered for numbered in kept if numbered.row.vertical not in config.labels), None):
        raise UnknownTrainingLabel(path=str(bad.path), line=bad.line, field="vertical", labels=config.labels)
    return tuple(numbered.row for numbered in kept)
