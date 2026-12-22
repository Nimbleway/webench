"""A location as a command takes it: a local path, or ``s3://<bucket>/<prefix>``.

Any other ``<scheme>:/`` (``s3:/b``, ``S3://b``, ``gs://b``) is refused rather than read as a local folder name, and so
is a ``.`` or ``..`` segment, which would put a downloaded file outside the cache.
"""

import re
from pathlib import Path

from webench.errors import InvalidLocation
from webench.models import Record

S3_SCHEME = "s3://"
_ANY_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]+:/")  # two characters or more, so a Windows drive isn't one
_DOT_SEGMENTS = frozenset({".", ".."})


class S3Location(Record):
    bucket: str
    prefix: str

    def key(self, name: str) -> str:
        """The object key of ``name`` under this prefix."""
        return f"{self.prefix}/{name}" if self.prefix else name


def _s3_location(uri: str) -> S3Location:
    bucket, _, prefix = uri.removeprefix(S3_SCHEME).partition("/")
    prefix = prefix.strip("/")
    if not bucket:
        raise InvalidLocation(uri, "an s3:// location needs a bucket")
    if _DOT_SEGMENTS & {bucket, *prefix.split("/")}:
        raise InvalidLocation(uri, "a . or .. segment isn't allowed in an s3:// location")
    return S3Location(bucket=bucket, prefix=prefix)


def parse_location(uri: str) -> S3Location | Path:
    """``s3://bucket/a/b`` as an S3Location; a path without a scheme as a local path; InvalidLocation otherwise."""
    if uri.startswith(S3_SCHEME):
        return _s3_location(uri)
    if _ANY_SCHEME.match(uri):
        raise InvalidLocation(uri, "only s3:// is supported as a scheme")
    return Path(uri)
