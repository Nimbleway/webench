"""A dataset: a folder of files and the ``manifest.toml`` that pins each one (sha256, source, license).

Only files the manifest names are fetched or read, and each is checked against its sha256 before use.
"""

import os
import re
import tomllib
from pathlib import Path, PurePosixPath

from pydantic import ValidationError, field_validator

from webench.errors import DatasetFileMissing, DatasetManifestMissing, InvalidDatasetManifest, NotInManifest
from webench.hashing import pinned_bytes, pinned_file, sha256_hex
from webench.models import Record
from webench.storage.locations import S3Location, parse_location
from webench.storage.objects import ObjectStore, s3_store

MANIFEST = "manifest.toml"
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


class DatasetFile(Record):
    name: str
    sha256: str
    source: str
    license: str
    split: str | None = None
    tools: tuple[str, ...] = ()

    @field_validator("sha256")
    @classmethod
    def _lower_hex(cls, value: str) -> str:
        if not _SHA256_HEX.match(lowered := value.lower()):
            raise ValueError(f"sha256 {value!r} isn't 64 hex characters")
        return lowered


class DatasetManifest(Record):
    files: tuple[DatasetFile, ...]
    pair_tools: dict[str, str] = {}  # as a suite's [pair_tools]


class Dataset(Record):
    """A fetched dataset: its local folder, its manifest, and the manifest's own sha256 (for a run to record)."""

    root: Path
    manifest: DatasetManifest
    manifest_sha256: str

    def path(self, name: str) -> Path:
        """The local path of a file the manifest names; NotInManifest for any other."""
        if not any(file.name == name for file in self.manifest.files):
            raise NotInManifest(name, str(self.root / MANIFEST))
        return self.root / name


def _is_inside(name: str) -> bool:
    path = PurePosixPath(name)
    return bool(path.parts) and not path.is_absolute() and ".." not in path.parts and "\\" not in name


def _parse_manifest(data: bytes, where: str) -> DatasetManifest:
    try:
        manifest = DatasetManifest.model_validate(tomllib.loads(data.decode("utf-8")))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError, ValidationError) as error:
        raise InvalidDatasetManifest(where, str(error)) from error
    for file in manifest.files:
        if not _is_inside(file.name):
            raise InvalidDatasetManifest(where, f"{file.name!r} isn't a path inside the dataset folder")
    return manifest


def _checked_manifest(data: bytes, where: str, manifest_sha256: str | None) -> tuple[DatasetManifest, str]:
    """The manifest and its sha256, once it matches the sha256 the command was given (if any)."""
    if manifest_sha256 is not None:
        pinned_bytes(data, sha256=manifest_sha256.lower(), where=where, pinned_by="the manifest sha256 given")
    return _parse_manifest(data, where), sha256_hex(data)


def _fetch_local(root: Path, manifest_sha256: str | None) -> Dataset:
    manifest_path = root / MANIFEST
    if not manifest_path.is_file():
        raise DatasetManifestMissing(str(manifest_path))
    manifest, sha256 = _checked_manifest(manifest_path.read_bytes(), str(manifest_path), manifest_sha256)
    for file in manifest.files:
        path = root / file.name
        if not path.is_file():
            raise DatasetFileMissing(str(path), str(manifest_path))
        pinned_file(path, sha256=file.sha256, pinned_by=str(manifest_path))
    return Dataset(root=root, manifest=manifest, manifest_sha256=sha256)


def _get_or_none(store: ObjectStore, bucket: str, key: str) -> bytes | None:
    try:
        return store.get(bucket, key)
    except FileNotFoundError:
        return None


def _is_cached(path: Path, sha256: str) -> bool:
    return path.is_file() and sha256_hex(path.read_bytes()) == sha256


def _download(store: ObjectStore, location: S3Location, name: str, sha256: str, manifest_uri: str) -> bytes:
    key = location.key(name)
    where = f"s3://{location.bucket}/{key}"
    if (data := _get_or_none(store, location.bucket, key)) is None:
        raise DatasetFileMissing(where, manifest_uri)
    return pinned_bytes(data, sha256=sha256, where=where, pinned_by=manifest_uri)


def _fetch_s3(location: S3Location, cache: Path, store: ObjectStore, manifest_sha256: str | None) -> Dataset:
    manifest_uri = f"s3://{location.bucket}/{location.key(MANIFEST)}"
    if (data := _get_or_none(store, location.bucket, location.key(MANIFEST))) is None:
        raise DatasetManifestMissing(manifest_uri)
    root = cache / location.bucket / location.prefix
    manifest, sha256 = _checked_manifest(data, manifest_uri, manifest_sha256)
    for file in manifest.files:
        local = root / file.name
        if _is_cached(local, file.sha256):
            continue
        body = _download(store, location, file.name, file.sha256, manifest_uri)
        local.parent.mkdir(parents=True, exist_ok=True)
        part = local.with_name(f".{local.name}.{os.getpid()}.part")  # a second process never reads a half-written file
        part.write_bytes(body)
        part.replace(local)
    root.mkdir(parents=True, exist_ok=True)
    (root / MANIFEST).write_bytes(data)
    return Dataset(root=root, manifest=manifest, manifest_sha256=sha256)


def fetch_dataset(
    uri: str, *, cache: Path, manifest_sha256: str | None = None, store: ObjectStore | None = None
) -> Dataset:
    """The dataset at ``uri`` as a local folder: checked in place when local, downloaded into ``cache`` from S3.
    ``manifest_sha256``, when given, pins the manifest itself, so a changed bucket can't change a run silently."""
    location = parse_location(uri)
    if isinstance(location, Path):
        return _fetch_local(location, manifest_sha256)
    return _fetch_s3(location, cache, store or s3_store(), manifest_sha256)
