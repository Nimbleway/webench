"""One input file read from a local path or ``s3://``: the file itself, or a named file inside the folder given."""

from pathlib import Path

from webench.storage.locations import parse_location
from webench.storage.objects import ObjectStore, s3_store


def read_file(uri: str, *, name_in_folder: str, store: ObjectStore | None = None) -> tuple[str, bytes]:
    """Read a local file or .json object. A directory or S3 prefix resolves to its ``name_in_folder``."""
    location = parse_location(uri)
    if isinstance(location, Path):
        path = location / name_in_folder if location.is_dir() else location
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(str(path))
        return str(path), path.read_bytes()
    is_file = location.prefix.endswith(".json") and not uri.endswith("/")
    key = location.prefix if is_file else location.key(name_in_folder)
    return f"s3://{location.bucket}/{key}", (store or s3_store()).get(location.bucket, key)
