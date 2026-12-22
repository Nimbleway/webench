"""Small synthetic training inputs and a release for them: no real dataset rows."""

import hashlib
import json
from pathlib import Path
from typing import Any

FEATURES = ["verb", "url_target", "plural", "kw_research", "ui_action"]
LABELS = ["search", "extract", "research", "browse"]
INPUT_FILES = ["train.jsonl", "train_synthetic.jsonl"]

RELEASE_TOML = """\
[tool_table]
version = "9.9.9"
inputs = ["train.jsonl", "train_synthetic.jsonl"]
features = ["verb", "url_target", "plural", "kw_research", "ui_action"]
labels = ["search", "extract", "research", "browse"]
min_count = 2
benchmark_slice = "benchmark"
extra_sources = ["synthetic"]
excluded_sources = ["licensed_out"]

[tool_table.sources.alpha]
version = "alpha v1"

[tool_table.sources.beta]
version = "beta v2"
license = "MIT, per its card"

[tool_table.sources.synthetic]
version = "generated v1"
license = "own: generated"
"""


def row(source: str, vertical: str, query: str, **extra: Any) -> dict[str, Any]:
    base = {
        "query": query,
        "vertical": vertical,
        "source": source,
        "slice": "benchmark",
        "split": "train",
        "source_url": f"https://example.org/{source}",
        "source_license": "Apache-2.0",
    }
    return base | extra


BENCHMARK_ROWS = [
    row("alpha", "search", "What is the tallest mountain in Europe?"),
    row("alpha", "research", "Write a report comparing the top 10 electric cars"),
    row("beta", "extract", "Extract the price from https://example.org/item/42"),
    row("beta", "browse", "Go to https://example.org and click the login button"),
    row("licensed_out", "search", "Who wrote Hamlet?"),
    row("alpha", "search", "Who painted the Mona Lisa?", split="test"),
]
SYNTHETIC_ROWS = [
    row("synthetic", "research", "List all the startups that raised a series A", slice="synthetic", label_agreed=True),
    row("synthetic", "search", "When does the store open?", slice="synthetic", label_agreed=False),
    row("synthetic", "search", "How tall is the Eiffel tower?", slice="synthetic", label_agreed=None),
]
TRAINED_ROWS = 6
"""Benchmark train rows not excluded (4), plus the synthetic rows whose label check didn't disagree (2)."""


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def manifest_toml(folder: Path, names: list[str]) -> str:
    entries = [
        f'[[files]]\nname = "{name}"\nsha256 = "{hashlib.sha256((folder / name).read_bytes()).hexdigest()}"\n'
        'source = "test"\nlicense = "CC0-1.0"\n'
        for name in names
    ]
    return "\n".join(entries)


def write_manifest(folder: Path, names: list[str] = INPUT_FILES) -> Path:
    """A manifest.toml pinning ``names`` as they are now; returns the dataset folder."""
    (folder / "manifest.toml").write_text(manifest_toml(folder, names))
    return folder


def write_datasets(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    write_jsonl(folder / "train.jsonl", BENCHMARK_ROWS)
    write_jsonl(folder / "train_synthetic.jsonl", SYNTHETIC_ROWS)
    return write_manifest(folder)


def write_release(path: Path, text: str = RELEASE_TOML) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


GOLDEN_RELEASE_TOML = """\
[tool_table]
version = "0.0.1"
inputs = ["train.jsonl", "train_synthetic.jsonl"]
features = ["verb", "url_target", "plural", "kw_research", "ui_action"]
labels = ["search", "extract", "research", "browse"]
min_count = 1
benchmark_slice = "benchmark"
extra_sources = ["synthetic"]
excluded_sources = []

[tool_table.sources.zeta]
version = "zeta v1"

[tool_table.sources.alpha]
version = "alpha v1"
license = "CC0-1.0, per its card"

[tool_table.sources.synthetic]
version = "generated v1"
"""
GOLDEN_TRAIN_ROWS = [
    row("zeta", "search", "What is the capital of France?", source_url="https://zeta.example/1", source_license="Z-1"),
    row("alpha", "extract", "Extract the price from https://example.org/item/1"),
    row(
        "zeta", "research", "Write a detailed report comparing the top 10 laptops", source_url="https://zeta.example/2"
    ),
]
GOLDEN_SYNTHETIC_ROWS = [
    row("synthetic", "research", "List all companies that raised a series B", slice="synthetic", label_agreed=True),
    row("zeta", "browse", "Go to https://example.org and click the login button", source_license="Z-2"),
    row("synthetic", "search", "When does the museum open?", slice="synthetic", label_agreed=False),
]
GOLDEN_TOOL_TABLE = Path(__file__).parent / "data" / "router" / "golden_tool_table.json"
"""The exact bytes the golden rows train: zeta 3 rows, alpha and synthetic 1 each; zeta's url and licence from its
first row; a benchmark row in the second file, so input order and benchmark-before-extra both show in key order."""


def write_golden_datasets(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    write_jsonl(folder / "train.jsonl", GOLDEN_TRAIN_ROWS)
    write_jsonl(folder / "train_synthetic.jsonl", GOLDEN_SYNTHETIC_ROWS)
    return write_manifest(folder)
