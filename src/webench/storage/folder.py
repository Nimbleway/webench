"""Reading back a folder ``upload_folder`` wrote: a local folder as it is, an ``s3://`` one by its ``index.json``.

An ``s3://`` folder without an index is refused: its upload never finished. Every file the index lists is
downloaded into the cache and checked against the sha256 it gives, so what is read is what was uploaded.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from webench.errors import UploadedFileChanged, UploadedFolderNotFinished
from webench.hashing import sha256_hex
from webench.storage.locations import S3Location, parse_location
from webench.storage.objects import ObjectStore, s3_store
from webench.storage.results import INDEX


def _get(store: ObjectStore, location: S3Location, name: str) -> bytes | None:
    try:
        return store.get(location.bucket, location.key(name))
    except FileNotFoundError:
        return None


def _index_entries(data: bytes, uri: str) -> list[tuple[str, str]]:
    """(name, sha256) of every file the index lists."""
    try:
        return [(entry["name"], entry["sha256"]) for entry in json.loads(data)["files"]]
    except (ValueError, KeyError, TypeError) as error:
        raise UploadedFileChanged(f"{uri}/{INDEX}") from error


def _fetch_s3(location: S3Location, uri: str, root: Path, store: ObjectStore) -> None:
    if (index := _get(store, location, INDEX)) is None:
        raise UploadedFolderNotFinished(uri)
    for name, sha256 in _index_entries(index, uri):
        where = f"{uri.rstrip('/')}/{name}"
        local = (root / name).resolve()
        if not local.is_relative_to(root.resolve()):
            raise UploadedFileChanged(where)
        data = _get(store, location, name)
        if data is None or sha256_hex(data) != sha256:
            raise UploadedFileChanged(where)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)


@contextmanager
def fetch_folder(uri: str, *, cache: Path, store: ObjectStore | None = None) -> Iterator[Path]:
    """The folder at ``uri`` as a local path: a local one as it is; an ``s3://`` one downloaded into ``cache`` by its
    index (UploadedFolderNotFinished without one, UploadedFileChanged for a file that doesn't match it)."""
    location = parse_location(uri)
    if isinstance(location, Path):
        yield location
        return
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="download-", dir=cache) as temp:
        root = Path(temp)
        _fetch_s3(location, uri, root, store or s3_store())
        yield root
