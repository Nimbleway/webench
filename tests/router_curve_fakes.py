"""Invented training rows whose wording alone decides the route, and a release and dataset that measure them.

Each wording below has its own value of the tool table's first feature (``verb``: question, extract, analyze), so a
table that never saw a wording falls back to the commonest label of the rows it did see."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tests.router_fakes import FEATURES, row, write_jsonl, write_manifest, write_release
from webench.api import RouterCurveRequest, measure_router_curve
from webench.router.curve import CurvePoint, RouterCurve

Row = dict[str, Any]
Key = tuple[str, float | None, str]
"""A point's test, setting and router."""

DEPTH = """
[stage2]
version = "0.2.0"
inputs = ["train.jsonl", "train_synthetic.jsonl"]
labels = ["search", "extract", "research", "browse"]
benchmark_slice = "benchmark"
extra_sources = ["synthetic"]
excluded_sources = ["licensed_out"]
question_runs = ["first"]
test_question_runs = ["held"]
features = ["answer_type", "constraints"]
research_label = "research"
question_weight = 0.3
min_term_rows = 1
regularization_c = 4.0
max_iterations = 4000
tolerance = 0.0001
threshold = 0.5
"""


def prices(source: str, nouns: str) -> list[Row]:
    """Search questions, one per noun."""
    return [row(source, "search", f"What is the usual price of {noun}?") for noun in nouns.split()]


def pages(source: str, nouns: str) -> list[Row]:
    """Extract requests, one per noun."""
    return [row(source, "extract", f"Extract the {noun} from https://example.org/item") for noun in nouns.split()]


def reports(source: str, nouns: str) -> list[Row]:
    """Research requests, one per noun."""
    return [row(source, "research", f"Write a report on the {noun} trade") for noun in nouns.split()]


def generated(rows: list[Row], *, agreed: bool | None = True) -> list[Row]:
    """``rows`` as an extra source's, with what its label check said."""
    return [r | {"source": "synthetic", "slice": "synthetic", "label_agreed": agreed} for r in rows]


def one_of_each(source: str, nouns: str) -> list[Row]:
    """A search, an extract and a research row: any one such family teaches the table every wording."""
    first, second, third = nouns.split()
    return prices(source, first) + pages(source, second) + reports(source, third)


def curve_release(
    sources: Sequence[str],
    *,
    families: dict[str, list[str]] | None = None,
    depth: bool = False,
    min_count: int = 1,
    features: Sequence[str] = FEATURES,
    **settings: Any,
) -> str:
    settings = {"folds": 2, "draws": 2, "resamples": 20} | settings
    return "\n".join(
        [
            "[tool_table]",
            'version = "9.9.9"',
            'inputs = ["train.jsonl", "train_synthetic.jsonl"]',
            f"features = {json.dumps(list(features))}",
            'labels = ["search", "extract", "research", "browse"]',
            f"min_count = {min_count}",
            'benchmark_slice = "benchmark"',
            'extra_sources = ["synthetic"]',
            'excluded_sources = ["licensed_out"]',
            *(f'[tool_table.sources.{name}]\nversion = "v1"' for name in sources),
            DEPTH if depth else "",
            "[router_curve]",
            *(f"{name} = {json.dumps(value)}" for name, value in settings.items()),
            "[router_curve.families]",
            *(f"{name} = {json.dumps(members)}" for name, members in (families or {}).items()),
        ]
    )


def curve_request(
    folder: Path,
    rows: list[Row],
    *,
    extra_rows: Sequence[Row] = (),
    questions: Sequence[Row] = (),
    families: dict[str, list[str]] | None = None,
    **release: Any,
) -> RouterCurveRequest:
    """A dataset of ``rows`` (benchmark), ``extra_rows`` and the depth model's ``questions``, and its release."""
    data = folder / "data"
    files = {
        "train.jsonl": rows,
        "train_synthetic.jsonl": list(extra_rows),
        "v2/first/kept.jsonl": list(questions),
        "v2/held/kept.jsonl": [],
    }
    for name, content in files.items():
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(data / name, content)
    write_manifest(data, list(files))
    members = [source for sources in (families or {}).values() for source in sources]
    named = sorted({r["source"] for r in [*rows, *extra_rows]} | set(members) | {"licensed_out"})
    return RouterCurveRequest(
        datasets=str(data),
        cache=folder / "cache",
        release=write_release(folder / "release.toml", curve_release(named, families=families, **release)),
        out=folder / "reports" / "curve.json",
    )


def measure(folder: Path, rows: list[Row], **options: Any) -> RouterCurve:
    return measure_router_curve(curve_request(folder, rows, **options)).curve


def measured(curve: RouterCurve) -> set[Key]:
    return {(p.test, p.setting, p.router) for p in curve.points}


def unavailable(curve: RouterCurve) -> set[Key]:
    return {(p.test, p.setting, p.router) for p in curve.unavailable}


def point(curve: RouterCurve, test: str, setting: float | None = None, router: str = "table") -> CurvePoint:
    found = [p for p in curve.points if (p.test, p.setting, p.router) == (test, setting, router)]
    assert len(found) == 1, f"{len(found)} points for {test} {setting} {router}; measured: {measured(curve)}"
    return found[0]
