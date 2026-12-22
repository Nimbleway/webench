"""A command's output folder, uploaded once at its end (also when it failed).

The target's old ``index.json`` goes first, then every file, then the new ``index.json``: a reader that finds an index
knows the upload that wrote it finished, and a failed re-upload leaves none. A command that failed uploads with
``complete=False``: its files, and no index, so what it left never looks finished. The index lists each file's name,
sha256 and size, and a ``content_sha256`` over that list, so uploading the same folder twice gives the same index.
Symlinks are skipped: only the folder's own files are uploaded, or only the ``names`` given, when given.
"""

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from webench.errors import InvalidLocation, UploadOntoItself
from webench.hashing import canonical_json, sha256_hex
from webench.storage.locations import S3Location, parse_location
from webench.storage.objects import ObjectStore, s3_store
from webench.store.files import why_not_creatable

INDEX = "index.json"

Files = tuple[tuple[str, bytes], ...]
"""Each file's name (relative, with ``/``) and its bytes, sorted by name."""


def _is_own_file(folder: Path, path: Path) -> bool:
    return path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(folder.resolve())


def _named_files(folder: Path, names: tuple[str, ...]) -> Files:
    paths = {name: folder / name for name in names if name != INDEX}
    return tuple(sorted((name, path.read_bytes()) for name, path in paths.items() if _is_own_file(folder, path)))


def _files(folder: Path) -> Files:
    found = []
    for directory, _, names in os.walk(folder):  # os.walk doesn't enter symlinked directories
        for path in (Path(directory) / name for name in names):
            if path.is_file() and not path.is_symlink() and (name := path.relative_to(folder).as_posix()) != INDEX:
                found.append((name, path.read_bytes()))
    return tuple(sorted(found))


def _index(files: Files) -> bytes:
    entries = [{"name": name, "sha256": sha256_hex(data), "bytes": len(data)} for name, data in files]
    body = {"content_sha256": sha256_hex(canonical_json(entries)), "files": entries}
    return (json.dumps(body, indent=2) + "\n").encode()


def refuse_upload_onto_itself(folder: Path, target: Path) -> None:
    """UploadOntoItself when the local ``target`` is ``folder`` or inside it."""
    if target.resolve().is_relative_to(folder.resolve()):
        raise UploadOntoItself(str(folder), str(target))


@contextmanager
def uploaded_on_error(upload: Callable[[], None], what: str) -> Iterator[None]:
    """When the block raises, ``upload`` what it left, then raise its error. A failed upload is only noted on that
    error: it is the one to report."""
    try:
        yield
    except Exception as error:
        try:
            upload()
        except Exception as upload_error:
            error.add_note(f"uploading {what} also failed: {upload_error}")
        raise


def check_results_destination(folder: Path, uri: str) -> None:
    """Check a results location before starting a run, without creating anything."""
    target = parse_location(uri)
    if isinstance(target, Path):
        if (reason := why_not_creatable(target)) is not None:
            raise InvalidLocation(uri, reason)
        refuse_upload_onto_itself(folder, target)


def _upload_local(files: Files, folder: Path, target: Path, complete: bool, outdated: tuple[str, ...]) -> None:
    refuse_upload_onto_itself(folder, target)
    for name in (INDEX, *outdated):
        (target / name).unlink(missing_ok=True)
    for name, data in files:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(data)
    if complete:
        (target / INDEX).write_bytes(_index(files))


def _upload_s3(
    files: Files, location: S3Location, store: ObjectStore, complete: bool, outdated: tuple[str, ...]
) -> None:
    for name in (INDEX, *outdated):
        store.delete(location.bucket, location.key(name))
    for name, data in files:
        store.put(location.bucket, location.key(name), data)
    if complete:
        store.put(location.bucket, location.key(INDEX), _index(files))


def upload_folder(
    folder: Path,
    uri: str,
    *,
    store: ObjectStore | None = None,
    names: tuple[str, ...] | None = None,
    complete: bool = True,
    outdated: tuple[str, ...] = (),
) -> None:
    """Copy ``folder`` (only ``names`` in it, when given) to ``uri`` (a local path or s3://), the old index removed
    first and, when ``complete``, the new one written last. ``outdated`` names files of an earlier upload that go with
    its index: what they say isn't true of this one."""
    location = parse_location(uri)
    files = _files(folder) if names is None else _named_files(folder, names)
    if isinstance(location, Path):
        _upload_local(files, folder, location, complete, outdated)
        return
    _upload_s3(files, location, store or s3_store(), complete, outdated)
