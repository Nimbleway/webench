"""Record files: JSONL read and append, atomic writes, one-record JSON files. No locking here: one writer per file
is the caller's job (``store.locks``)."""

import json
import os
import tempfile
from pathlib import Path
from typing import BinaryIO, Literal, get_args, get_origin

from pydantic import BaseModel, ValidationError

from webench.errors import CorruptRecord, UnknownSchemaVersion

SCHEMA_VERSION = 1


def read_jsonl[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    """Every record in ``path``. Skips a partial last line; CorruptRecord for a bad line elsewhere;
    UnknownSchemaVersion for an unknown schema_version; [] when the file doesn't exist."""
    if not path.exists():
        return []
    # Split on "\n" only: ``str.splitlines`` also breaks on U+2028, U+0085 and others, which a record's text may
    # hold unescaped (web text often does), and would cut that record in two. Split as bytes, and decode each line
    # on its own: a crash can cut the last line inside a multi-byte character.
    lines = [(number, line) for number, line in enumerate(path.read_bytes().split(b"\n"), 1) if line.strip()]
    parsed = [_parsed(path, number, line, last=index == len(lines) - 1) for index, (number, line) in enumerate(lines)]
    return [_validate(data, model, f"{path}, line {number}") for number, data in parsed if data is not _PARTIAL]


_PARTIAL = object()
"""What a crash's partial last line parses to: skipped, not an error."""


def _parsed(path: Path, number: int, line: bytes, *, last: bool) -> tuple[int, object]:
    """One line's JSON, with its line number; ``_PARTIAL`` for a last line that isn't JSON (a crash cut it short).
    CorruptRecord for any other line that isn't JSON, or isn't UTF-8."""
    try:
        return number, json.loads(line.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        if last:
            return number, _PARTIAL
        reason = error.msg if isinstance(error, json.JSONDecodeError) else "not UTF-8"
        raise CorruptRecord(f"{path}, line {number}: not valid JSON ({reason})") from error


def _versions(model: type[BaseModel]) -> tuple[object, ...]:
    """The schema_versions ``model`` is read at: every one its field's Literal names. For a field that isn't a Literal,
    its default; 1 when it has none, or the model has no such field."""
    field = model.model_fields.get("schema_version")
    if field is None:
        return (SCHEMA_VERSION,)
    if get_origin(field.annotation) is Literal:
        return get_args(field.annotation)
    return (field.default if isinstance(field.default, int) else SCHEMA_VERSION,)


def _validate[M: BaseModel](data: object, model: type[M], where: str) -> M:
    if not isinstance(data, dict):
        raise CorruptRecord(f"{where}: not a JSON object")
    versions = _versions(model)
    if "schema_version" in data and (version := data["schema_version"]) not in versions:
        reads = " or ".join(str(known) for known in versions)
        raise UnknownSchemaVersion(f"{where}: schema_version {version!r}, this code reads {reads}")
    try:
        return model.model_validate(data)
    except ValidationError as error:
        raise CorruptRecord(f"{where}: not a valid {model.__name__}: {error}") from error


def append_jsonl(path: Path, record: BaseModel) -> None:
    """Append one record as one line, in one write, then flush. A partial last line left by a crash is dropped
    first: appending after it would merge both into one corrupt line that's no longer the last. A whole last record
    that only lacks its newline (``read_jsonl`` reads it) is kept, and gets one."""
    line = record.model_dump_json(by_alias=True) + "\n"
    _end_with_a_newline(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


_TAIL_CHUNK_BYTES = 64 * 1024


def _end_with_a_newline(path: Path) -> None:
    """When ``path`` doesn't end in a newline: add one after a whole last record, else truncate after the last
    newline. A missing or empty file is left as is."""
    if not path.exists():
        return
    with path.open("rb+") as handle:
        end = handle.seek(0, os.SEEK_END)
        if end == 0 or _byte_at(handle, end - 1) == b"\n":
            return
        start = _after_last_newline(handle, end)
        handle.seek(start)
        if _is_whole_record(handle.read(end - start)):
            handle.write(b"\n")  # the read left the handle at the end
            return
        handle.truncate(start)


def _is_whole_record(line: bytes) -> bool:
    """Whether a line with no newline is a record all the same: it is, when it's a JSON object."""
    try:
        return isinstance(json.loads(line.decode("utf-8")), dict)
    except ValueError:  # not UTF-8, or not JSON
        return False


def _byte_at(handle: BinaryIO, offset: int) -> bytes:
    handle.seek(offset)
    return handle.read(1)


def _after_last_newline(handle: BinaryIO, end: int) -> int:
    """The offset just past the last newline before ``end``; 0 when there is none."""
    while end > 0:
        start = max(0, end - _TAIL_CHUNK_BYTES)
        handle.seek(start)
        if (i := handle.read(end - start).rfind(b"\n")) != -1:
            return start + i + 1
        end = start
    return 0


def atomic_write(path: Path, data: bytes) -> None:
    """Write through a temp file in the same folder, then rename over ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_json_record[M: BaseModel](path: Path, model: type[M]) -> M | None:
    """The one record a JSON file holds, checked like a JSONL line; None when nothing is at ``path``. CorruptRecord when
    what is there isn't a file (a directory, a symlink to nothing): that doesn't count as nothing."""
    try:
        path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    if not path.is_file():
        raise CorruptRecord(f"{path}: not a file")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise CorruptRecord(f"{path}, line {error.lineno}: not valid JSON ({error.msg})") from error
    except UnicodeDecodeError as error:
        raise CorruptRecord(f"{path}: not UTF-8 (byte {error.start})") from error
    return _validate(data, model, str(path))


def why_not_creatable(folder: Path) -> str | None:
    """Why files can't be written at ``folder``, judged by it or its nearest existing parent; None when they can.
    Creates nothing."""
    for path in (folder, *folder.parents):
        if not os.path.lexists(path):  # unlike Path.exists, False rather than an error behind a closed folder
            continue
        if not os.path.isdir(path):
            return f"{path} is not a directory"
        return None if os.access(path, os.W_OK | os.X_OK) else f"{path} is not a writable directory"
    return None
