"""Fakes for ``webench.storage``: an object store in memory, one whose puts fail, and a boto3 S3 client."""

from collections.abc import Callable
from typing import Any

from botocore.exceptions import ClientError  # type: ignore[import-untyped]


class MemoryStore:
    """An object store in memory. ``written`` keeps every put, and ``deleted`` every delete, in order."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.written: list[tuple[str, str]] = []
        self.deleted: list[tuple[str, str]] = []

    def get(self, bucket: str, key: str) -> bytes:
        try:
            return self.objects[(bucket, key)]
        except KeyError as error:
            raise FileNotFoundError(f"s3://{bucket}/{key}") from error

    def put(self, bucket: str, key: str, data: bytes) -> None:
        self.objects[(bucket, key)] = data
        self.written.append((bucket, key))

    def delete(self, bucket: str, key: str) -> None:
        self.objects.pop((bucket, key), None)
        self.deleted.append((bucket, key))


class PutFailsStore(MemoryStore):
    """A MemoryStore whose put of ``failing_key`` raises, as a dropped connection would mid-upload."""

    def __init__(self, failing_key: str) -> None:
        super().__init__()
        self.failing_key = failing_key

    def put(self, bucket: str, key: str, data: bytes) -> None:
        if key == self.failing_key:
            raise ConnectionError(f"s3://{bucket}/{key}")
        super().put(bucket, key, data)


def client_error(code: str, operation: str = "GetObject") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}}, operation)


class FakeS3Client:
    """The three boto3 S3 client calls S3Store makes; each raises ``error`` when one is set, else serves ``objects``."""

    def __init__(self, objects: dict[tuple[str, str], bytes] | None = None, error: Exception | None = None) -> None:
        self.objects = objects or {}
        self.error = error

    def _call(self, action: Callable[[], Any]) -> Any:
        if self.error is not None:
            raise self.error
        return action()

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        return self._call(lambda: {"Body": _Body(self._object(Bucket, Key))})  # type: ignore[no-any-return]

    def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> None:
        self._call(lambda: self.objects.__setitem__((Bucket, Key), Body))

    def delete_object(self, *, Bucket: str, Key: str) -> None:
        self._call(lambda: self.objects.pop((Bucket, Key), None))

    def _object(self, bucket: str, key: str) -> bytes:
        if (bucket, key) not in self.objects:
            raise client_error("NoSuchKey")
        return self.objects[(bucket, key)]


class _Body:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data
