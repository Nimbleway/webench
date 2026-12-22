"""Inputs as a local path or an `s3://<bucket>/<prefix>` folder, downloaded for the length of a `with` block.

S3 needs the `s3` extra (`uv sync --extra s3`) and AWS credentials from the standard chain. No bucket is a default.
"""

import tempfile
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEME = "s3://"
DOWNLOADED = (".jsonl", ".json")
"""Only question, fit and report files are fetched from S3; pages and logs are not needed."""


def s3_client() -> Any:
    """A boto3 S3 client, or a clear error naming the extra to install."""
    try:
        import boto3
    except ImportError as ex:
        raise SystemExit("s3:// inputs need the s3 extra: uv sync --extra s3") from ex
    return boto3.client("s3")


def parse_s3(uri: str) -> tuple[str, str]:
    """(bucket, prefix ending in "/") of an s3:// folder; anything malformed is refused."""
    bucket, _, prefix = uri[len(SCHEME) :].partition("/")
    parts = prefix.strip("/").split("/")
    if not bucket or not prefix.strip("/") or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"not an s3://<bucket>/<prefix> folder: {uri}")
    return bucket, prefix.strip("/") + "/"


class KeyOutsideFolder(ValueError):
    """An S3 key would be written outside the folder it is downloaded into."""


class KeysCollide(ValueError):
    """Two S3 keys would be written to one local file, so one would replace the other."""


def inside(root: Path, rel: str) -> Path:
    """Where a key's relative path lands under root; a rooted or `..` path, which would land elsewhere, is refused."""
    dest = (root / rel).resolve()
    if not dest.is_relative_to(root.resolve()):
        raise KeyOutsideFolder(f"S3 key ending {rel!r} would be written outside the download folder")
    return dest


def file_name_key(dest: Path) -> str:
    """One value for every spelling a macOS or Windows folder holds as one file.

    Case is folded (`Kept.jsonl`, `kept.jsonl`), and so is Unicode form: `é` as one code point (NFC) or as `e` plus an
    accent (NFD) names one file on macOS.
    """
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", str(dest)).casefold())


def download(bucket: str, prefix: str, root: Path) -> None:
    """Every question, fit and report file under the prefix, at its relative path under root."""
    client = s3_client()
    pages = client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    keys = [obj["Key"] for page in pages for obj in page.get("Contents", []) if obj["Key"].endswith(DOWNLOADED)]
    # Every destination is checked before the first download, so a refused listing writes nothing.
    dests = {key: inside(root, key[len(prefix) :]) for key in keys}
    by_file: dict[str, str] = {}
    for key, dest in dests.items():
        if (first := by_file.setdefault(file_name_key(dest), key)) != key:
            raise KeysCollide(f"S3 keys {first!r} and {key!r} would both be written to {dest.name}")
    for key, dest in dests.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, key, str(dest))


@contextmanager
def local(uri: str) -> Iterator[Path]:
    """The input as a local folder or file: a path as is, an s3:// folder downloaded and removed afterwards."""
    if not uri.startswith(SCHEME):
        if "://" in uri:
            raise ValueError(f"only local paths and s3:// are read: {uri}")
        yield Path(uri)
        return
    bucket, prefix = parse_s3(uri)
    with tempfile.TemporaryDirectory(prefix="question-generation-") as tmp:
        root = Path(tmp)
        download(bucket, prefix, root)
        yield root
