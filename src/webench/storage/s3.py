"""S3 through boto3: credentials from the standard AWS chain (env, profile, role), bounded timeouts, and each failure a
user can fix turned into a WebenchError that says how. Imported only when an ``s3://`` location is used."""

from collections.abc import Callable
from typing import Any

import boto3  # type: ignore[import-untyped]
from botocore.config import Config  # type: ignore[import-untyped]
from botocore.exceptions import ClientError, NoCredentialsError, ReadTimeoutError  # type: ignore[import-untyped]
from botocore.exceptions import ConnectionError as BotocoreConnectionError

from webench.errors import S3AccessDenied, S3BucketMissing, S3CredentialsMissing, S3Unreachable

CONNECT_TIMEOUT_S = 10
READ_TIMEOUT_S = 30
MAX_ATTEMPTS = 3

_MISSING_KEY_CODES = frozenset({"NoSuchKey", "404"})
_ACCESS_DENIED_CODES = frozenset({"AccessDenied", "403"})


def s3_client() -> Any:
    """A boto3 S3 client that gives up on a dead connection instead of hanging a run."""
    config = Config(
        connect_timeout=CONNECT_TIMEOUT_S,
        read_timeout=READ_TIMEOUT_S,
        retries={"max_attempts": MAX_ATTEMPTS, "mode": "standard"},
    )
    return boto3.client("s3", config=config)


def _named(error: ClientError, bucket: str, key: str) -> Exception | None:
    """The error a ClientError means here, or None for one nobody can act on (it is raised as it is)."""
    code = error.response.get("Error", {}).get("Code", "")
    uri = f"s3://{bucket}/{key}"
    if code in _MISSING_KEY_CODES:
        return FileNotFoundError(uri)
    if code in _ACCESS_DENIED_CODES:
        return S3AccessDenied(uri)
    if code == "NoSuchBucket":
        return S3BucketMissing(bucket)
    return None


def _call[T](bucket: str, key: str, action: Callable[[], T]) -> T:
    try:
        return action()
    except ClientError as error:
        if (named := _named(error, bucket, key)) is None:
            raise
        raise named from error
    except NoCredentialsError as error:
        raise S3CredentialsMissing() from error
    except (BotocoreConnectionError, ReadTimeoutError) as error:
        raise S3Unreachable(f"s3://{bucket}/{key}") from error


class S3Store:
    """The ObjectStore over a boto3 S3 client."""

    def __init__(self, client: Any) -> None:
        self._client = client

    def get(self, bucket: str, key: str) -> bytes:
        body: bytes = _call(bucket, key, lambda: self._client.get_object(Bucket=bucket, Key=key)["Body"].read())
        return body

    def put(self, bucket: str, key: str, data: bytes) -> None:
        _call(bucket, key, lambda: self._client.put_object(Bucket=bucket, Key=key, Body=data))

    def delete(self, bucket: str, key: str) -> None:
        _call(bucket, key, lambda: self._client.delete_object(Bucket=bucket, Key=key))
