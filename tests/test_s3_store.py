"""S3Store turns boto3's failures into errors that say what to do, and talks to S3 with bounded timeouts."""

from pathlib import Path
from typing import Any

import boto3  # type: ignore[import-untyped]
import pytest
from botocore.exceptions import ConnectTimeoutError, NoCredentialsError  # type: ignore[import-untyped]

from tests.storage_fakes import FakeS3Client, client_error
from webench.errors import DatasetFileMissing, S3AccessDenied, S3BucketMissing, S3CredentialsMissing, S3Unreachable
from webench.storage import fetch_dataset
from webench.storage.s3 import CONNECT_TIMEOUT_S, READ_TIMEOUT_S, S3Store, s3_client


def test_a_missing_key_reads_as_a_missing_file() -> None:
    with pytest.raises(FileNotFoundError, match=r"s3://bucket/a\.jsonl"):
        S3Store(FakeS3Client()).get("bucket", "a.jsonl")


def test_a_missing_dataset_file_on_s3_is_a_dataset_file_missing(tmp_path: Path) -> None:
    manifest = b'[[files]]\nname = "a.jsonl"\nsha256 = "' + b"0" * 64 + b'"\nsource = "t"\nlicense = "CC0-1.0"\n'
    store = S3Store(FakeS3Client({("bucket", "d/manifest.toml"): manifest}))
    with pytest.raises(DatasetFileMissing, match=r"s3://bucket/d/a\.jsonl"):
        fetch_dataset("s3://bucket/d", cache=tmp_path / "cache", store=store)


def test_an_object_put_is_read_back() -> None:
    store = S3Store(FakeS3Client())
    store.put("bucket", "a.json", b"{}")
    assert store.get("bucket", "a.json") == b"{}"


@pytest.mark.parametrize(
    ("error", "expected", "says"),
    [
        (client_error("AccessDenied"), S3AccessDenied, "s3:ListBucket"),
        (client_error("403"), S3AccessDenied, "s3:GetObject"),
        (client_error("NoSuchBucket"), S3BucketMissing, "bucket"),
        (NoCredentialsError(), S3CredentialsMissing, "AWS_PROFILE"),
        (ConnectTimeoutError(endpoint_url="https://s3"), S3Unreachable, "network"),
    ],
)
def test_a_get_failure_is_a_named_error_saying_what_to_do(error: Exception, expected: type, says: str) -> None:
    with pytest.raises(expected, match=says):
        S3Store(FakeS3Client(error=error)).get("bucket", "a.jsonl")


@pytest.mark.parametrize(
    ("error", "expected"),
    [(client_error("AccessDenied", "PutObject"), S3AccessDenied), (NoCredentialsError(), S3CredentialsMissing)],
)
def test_a_put_or_delete_failure_is_a_named_error(error: Exception, expected: type) -> None:
    store = S3Store(FakeS3Client(error=error))
    with pytest.raises(expected):
        store.put("bucket", "a.json", b"{}")
    with pytest.raises(expected):
        store.delete("bucket", "index.json")


def test_any_other_s3_error_is_not_hidden() -> None:
    with pytest.raises(Exception, match="SlowDown"):
        S3Store(FakeS3Client(error=client_error("SlowDown"))).get("bucket", "a.jsonl")


def test_the_s3_client_has_bounded_connect_and_read_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    made: dict[str, Any] = {}
    monkeypatch.setattr(boto3, "client", lambda service, config: made.update(service=service, config=config))
    s3_client()
    assert made["service"] == "s3"
    assert (made["config"].connect_timeout, made["config"].read_timeout) == (CONNECT_TIMEOUT_S, READ_TIMEOUT_S)
