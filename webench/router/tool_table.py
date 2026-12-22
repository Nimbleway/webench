"""The tool table: counts of labelled requests by their feature values, in the JSON shape web_router ships.

``tables[n]`` maps the first ``n`` feature values, joined with ``|``, to the count of training requests per label
and their total. Keys appear in the order the training rows first reach them, and the file is ``json.dumps`` with
its default separators plus a newline, so the same rows always give the same bytes as the shipped table.
Features are web_router's own (``featurize``), so training and routing read a request the same way.
"""

import json
from collections import Counter
from datetime import date

from web_router.routing.data_driven.features import featurize

from webench.errors import UnknownTrainingSource
from webench.models import Record
from webench.release import ToolTableRelease
from webench.router.rows import TrainingRow

TOOL_TABLE_FILE = "tool_table.json"
KEY_SEPARATOR = "|"


class TrainingSource(Record):
    """One source the table was trained on, with the version and licence it was taken at."""

    name: str
    version: str
    url: str | None
    license: str | None
    examples: int


Counts = tuple[int, ...]
"""Per label, the count of requests with that label; then their total."""


class ToolTable(Record):
    version: str
    trained_at: str
    features: tuple[str, ...]
    labels: tuple[str, ...]
    min_count: int
    tables: tuple[dict[str, Counts], ...]
    sources: tuple[TrainingSource, ...]

    @property
    def requests(self) -> int:
        """How many requests trained the table: the empty key's total."""
        return self.tables[0][""][-1]

    def to_bytes(self) -> bytes:
        return (json.dumps(self.model_dump(mode="json")) + "\n").encode()


def count_tables(rows: tuple[TrainingRow, ...], config: ToolTableRelease) -> tuple[dict[str, Counts], ...]:
    """For each depth 0..len(features): per key, the count of rows per label, then the key's total."""
    tables: list[dict[str, list[int]]] = [{} for _ in range(len(config.features) + 1)]
    for row in rows:
        values = featurize(row.query, config.features)
        label = config.labels.index(row.vertical)
        for depth, table in enumerate(tables):
            counts = table.setdefault(KEY_SEPARATOR.join(values[:depth]), [0] * (len(config.labels) + 1))
            counts[label] += 1
            counts[-1] += 1
    return tuple({key: tuple(counts) for key, counts in table.items()} for table in tables)


def training_sources(rows: tuple[TrainingRow, ...], config: ToolTableRelease) -> tuple[TrainingSource, ...]:
    """One entry per source, most examples first: the release's version and licence, else its first row's.

    UnknownTrainingSource when a source has no entry in the release: its version and licence must be on record.
    """
    first: dict[str, TrainingRow] = {}
    for row in rows:
        first.setdefault(row.source, row)
    examples = Counter(row.source for row in rows)
    if unknown := tuple(sorted(set(first) - set(config.sources))):
        raise UnknownTrainingSource(unknown)
    sources = [
        TrainingSource(
            name=name,
            version=config.sources[name].version,
            url=row.source_url,
            license=config.sources[name].license or row.source_license,
            examples=examples[name],
        )
        for name, row in first.items()
    ]
    return tuple(sorted(sources, key=lambda source: (-source.examples, source.name)))


def tool_table_from_rows(rows: tuple[TrainingRow, ...], config: ToolTableRelease, trained_at: date) -> ToolTable:
    """The table ``rows`` train under ``config``, stamped ``trained_at``."""
    return ToolTable(
        version=config.version,
        trained_at=trained_at.isoformat(),
        features=config.features,
        labels=config.labels,
        min_count=config.min_count,
        tables=count_tables(rows, config),
        sources=training_sources(rows, config),
    )
