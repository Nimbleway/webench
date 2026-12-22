"""The public repo names no S3 bucket and no GitHub ``secrets.`` reference."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ["release.toml", "src/webench", "docs", "AGENTS.md", "README.md", ".github/workflows"]
BUCKET = re.compile(r"s3://([a-z0-9][a-z0-9.\-]*)")
SECRET = re.compile(r"\bsecrets\.")


def leaks(text: str) -> list[str]:
    buckets = [f"s3://{name}" for name in BUCKET.findall(text) if name != "bucket"]
    return buckets + SECRET.findall(text)


def public_files() -> list[Path]:
    files: list[Path] = []
    for entry in (ROOT / path for path in PUBLIC):
        assert entry.exists(), entry
        candidates = sorted(entry.rglob("*")) if entry.is_dir() else [entry]
        files += [f for f in candidates if f.is_file() and "__pycache__" not in f.parts]
    return files


def test_public_files_hold_no_literal_bucket_and_no_secrets_reference() -> None:
    files = public_files()
    assert len(files) > 5
    found = {str(f.relative_to(ROOT)): hits for f in files if (hits := leaks(f.read_text(errors="ignore")))}
    assert found == {}


@pytest.mark.parametrize(
    ("text", "flagged"),
    [
        ("s3://example-runs/x", True),
        ("s3://bucketeer/x", True),
        ("see s3://data.lake-1 for runs", True),
        ("key: ${{ secrets.NIMBLE_KEY }}", True),
        ("s3://bucket/d", False),
        ("s3://bucket", False),
        ("`s3://bucket`.", False),
        ("s3://<bucket>/<prefix>", False),
        ("s3://{bucket}/{key}", False),
        ("a location such as s3://", False),
    ],
)
def test_the_scanner_flags_real_names_and_secrets_and_passes_placeholders(text: str, flagged: bool) -> None:
    assert bool(leaks(text)) is flagged
