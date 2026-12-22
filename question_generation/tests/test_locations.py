"""Inputs given as a local path or an s3:// prefix; S3 through a fake client, no network."""

import json
from pathlib import Path
from typing import Any

import pytest

from question_generation import locations


class FakeS3:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    def get_paginator(self, name: str) -> "FakeS3":
        assert name == "list_objects_v2"
        return self

    def paginate(self, Bucket: str, Prefix: str) -> list[dict[str, Any]]:  # noqa: N803
        return [{"Contents": [{"Key": k} for k in self.objects if k.startswith(Prefix)]}]

    def download_file(self, bucket: str, key: str, path: str) -> None:
        Path(path).write_bytes(self.objects[key])


def test_a_local_path_is_used_as_is(tmp_path: Path) -> None:
    with locations.local(str(tmp_path)) as p:
        assert p == tmp_path


def test_an_s3_prefix_is_downloaded_and_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeS3(
        {
            "sets/lift/search/kept.jsonl": json.dumps({"id": "a"}).encode() + b"\n",
            "sets/lift/search/report.json": b"{}",
            "sets/lift/search/page.html": b"<html>",
            "sets/liftx/kept.jsonl": b"",
        }
    )
    monkeypatch.setattr(locations, "s3_client", lambda: fake)
    with locations.local("s3://example-bucket/sets/lift") as p:
        assert sorted(str(f.relative_to(p)) for f in p.rglob("*") if f.is_file()) == [
            "search/kept.jsonl",
            "search/report.json",
        ]
        held = p
    assert not held.exists()


@pytest.mark.parametrize("uri", ["s3://", "s3://bucket-only", "s3://b/../x", "S3://b/x"])
def test_bad_s3_locations_are_refused(uri: str) -> None:
    with pytest.raises(ValueError), locations.local(uri):
        pass


@pytest.mark.parametrize("key", ["sets/lift//outside/kept.jsonl", "sets/lift/../outside/kept.jsonl"])
def test_a_key_that_would_land_outside_the_download_folder_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str
) -> None:
    fake = FakeS3({key: b"{}"})
    monkeypatch.setattr(locations, "s3_client", lambda: fake)
    with pytest.raises(locations.KeyOutsideFolder, match="outside"):
        locations.download("example-bucket", "sets/lift/", tmp_path)
    assert not list(tmp_path.rglob("*.jsonl"))


NFC = "sets/lift/caf\u00e9/kept.jsonl"
NFD = "sets/lift/cafe\u0301/kept.jsonl"
"""One folder name on macOS: `é` as one code point, and as `e` plus a combining accent."""


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("sets/lift/search/kept.jsonl", "sets/lift/search//kept.jsonl"),
        ("sets/lift/search/kept.jsonl", "sets/lift/search/Kept.jsonl"),
        (NFC, NFD),
        (NFD, NFC),
        ("sets/lift/CAF\u00c9/kept.jsonl", NFD),
    ],
)
def test_two_keys_that_land_on_one_file_are_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, first: str, second: str
) -> None:
    fake = FakeS3({first: b"{}", second: b"{}"})
    monkeypatch.setattr(locations, "s3_client", lambda: fake)
    with pytest.raises(locations.KeysCollide, match="(?i)kept.jsonl"):
        locations.download("example-bucket", "sets/lift/", tmp_path)
    assert not list(tmp_path.rglob("*.jsonl"))
