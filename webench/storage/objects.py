"""What webench does with an object store, and how it gets the S3 one without importing boto3 until it is needed."""

from typing import Protocol

from webench.errors import S3Unavailable


class ObjectStore(Protocol):
    """``get`` raises FileNotFoundError for a missing object; ``delete`` of a missing object is no error."""

    def get(self, bucket: str, key: str) -> bytes: ...

    def put(self, bucket: str, key: str, data: bytes) -> None: ...

    def delete(self, bucket: str, key: str) -> None: ...


def s3_store() -> ObjectStore:
    """An S3Store, importing boto3 only now: a run with local locations never loads it."""
    try:
        from webench.storage.s3 import S3Store, s3_client
    except ImportError as error:
        raise S3Unavailable() from error
    return S3Store(s3_client())
