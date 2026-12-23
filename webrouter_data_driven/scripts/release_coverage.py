"""Whether the golden file's fixed requests reach every part of a release: what ``tests/test_golden.py`` holds the
shipped release to, checked before an import replaces it."""

from __future__ import annotations

from typing import Any

from webrouter_data_driven.constants import DATA_DRIVEN_TIERED
from webrouter_data_driven.stage2 import Stage2
from webrouter_data_driven.stage2_features import featurize_stage2
from webrouter_data_driven.table import ToolTable

MSG_UNCOVERED = (
    "the fixed requests do not cover the release, so its golden tests would fail ({first}); "
    "add requests to scripts/release_prompts.py"
)
UNREACHABLE = frozenset({"answer_type=none"})
"""Model weights for a value web-router's features never compute: training rows with no answer type."""


def uncovered(rows: list[list[Any]], table: ToolTable, stage2: Stage2 | None) -> list[str]:
    """What of ``table`` and ``stage2`` the golden ``rows`` never reach, or a method they route to outside
    ``DATA_DRIVEN_TIERED``; empty when they reach exactly all of it."""
    full = table.tables[-1]
    gaps = [
        f"tool table feature {name!r}: {sorted(missing)}"
        for index, name in enumerate(table.features)
        if (missing := {key.split("|")[index] for key in full} - {row[1][index] for row in rows})
    ]
    if rows_missed := set(full) - {"|".join(row[1]) for row in rows}:
        gaps.append(f"{len(rows_missed)} full rows of the tool table, the first {sorted(rows_missed)[0]!r}")
    if labels := set(table.labels) - {row[2] for row in rows}:
        gaps.append(f"tool labels {sorted(labels)}")
    if stage2 is not None:
        seen = {f"{name}={value}" for row in rows for name, value in featurize_stage2(row[0], stage2.features).items()}
        if values := set(stage2.onehot) - seen - UNREACHABLE:
            gaps.append(f"model values {sorted(values)}")
        routed = {row[5] for row in rows}
        if methods := set(DATA_DRIVEN_TIERED) - routed:
            gaps.append(f"methods {sorted(methods)}")
        if extra := routed - set(DATA_DRIVEN_TIERED):
            gaps.append(f"methods outside {sorted(DATA_DRIVEN_TIERED)}: {sorted(extra)}")
    return gaps
