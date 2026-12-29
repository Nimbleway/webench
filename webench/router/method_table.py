"""Build WebRouter's method table in release order, keeping the previous release's carried rows verbatim, and the arms
it names to try first for their tools."""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

from webrouter_data_driven.constants import DATA_DRIVEN_DATA_DIR, DATA_DRIVEN_MANIFEST_FILE
from webrouter_data_driven.errors import ReleaseError
from webrouter_data_driven.methods import METHOD_ENTRY, checked_methods, checked_rows
from webrouter_data_driven.table import read_release

from webench.config import VendorConfigs
from webench.errors import CandidateFolderUnusable, MethodTableRefused, UnreadablePreviousTable
from webench.hashing import sha256_hex
from webench.release import MethodTableRelease
from webench.router.candidate import read_candidate
from webench.router.measures import Measurements
from webench.router.modes import tiers_of

METHOD_TABLE_FILE = "method_table.json"
ABOUT = (
    "The data-driven router's method table: search, research, extract and browse backends and tiers, by measured "
    "quality (0-1, judged), mean US dollars per call and median seconds; browse rows also carry cost_p90, the 90th "
    "percentile of the cost per run, which a budget holds them to. Do not edit by hand."
)


@dataclass(frozen=True)
class PreviousTable:
    sha256: str
    rows: list[dict[str, Any]]
    first: Mapping[str, str]
    """The arm the table names to try first, by tool."""
    measured: str
    """The label WebRouter shows in its routing reasons; empty when the table has none."""


def previous_table(path: Path | None) -> PreviousTable:
    where = str(path or "webrouter-data-driven's installed method table")
    try:
        if path is None:
            entry = read_release(DATA_DRIVEN_MANIFEST_FILE)[METHOD_ENTRY]
            data = files("webrouter_data_driven").joinpath(*DATA_DRIVEN_DATA_DIR, entry["file"]).read_bytes()
            if sha256_hex(data) != entry["sha256"]:
                raise ValueError("sha256 differs from its manifest")
        else:
            data = path.read_bytes()
        table = json.loads(data)
        rows = table["rows"]
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("rows must be a list of objects")
        # The router refuses a table without a label. Nothing here reads it, so one without is no reason to refuse.
        first = checked_methods({**table, "measured": where}).first
    except (OSError, KeyError, TypeError, ValueError) as e:
        raise UnreadablePreviousTable(where, str(e)) from e
    return PreviousTable(sha256_hex(data), rows, first, str(table.get("measured") or ""))


def candidate_table(folder: Path) -> PreviousTable:
    """The table a build left in ``folder``; CandidateFolderUnusable unless it is the one candidate.json records."""
    candidate, path = read_candidate(folder), folder / METHOD_TABLE_FILE
    if candidate is None or METHOD_TABLE_FILE not in candidate.files or not path.is_file():
        raise CandidateFolderUnusable(str(folder), f"it has no {METHOD_TABLE_FILE}")
    table = previous_table(path)
    if table.sha256 != candidate.files[METHOD_TABLE_FILE]:
        raise CandidateFolderUnusable(str(folder), f"{METHOD_TABLE_FILE} changed since it was built")
    return table


@dataclass(frozen=True)
class BuiltTable:
    data: bytes
    carried: dict[str, int]
    carried_arms: tuple[str, ...]
    first_left_out: tuple[str, ...]
    """The arms the previous table names to try first for tools the release doesn't carry."""


def table_bytes(measured: str, rows: Sequence[Mapping[str, Any]], first: Mapping[str, str]) -> bytes:
    """A method table's file."""
    table: dict[str, Any] = {"_about": ABOUT, "measured": measured, "rows": rows}
    if first:
        table["first"] = first
    return (json.dumps(table, indent=2) + "\n").encode()


def method_table(
    release: MethodTableRelease, configs: VendorConfigs, measured: Measurements, previous: PreviousTable
) -> BuiltTable:
    selected = configs.select(release.arms)
    tiers = tiers_of(selected)
    rows: list[dict[str, Any]] = []
    for config in selected:
        point, tier = measured.rows[config.name], tiers[config.name]
        rows.append(
            dict(
                arm=config.name,
                method=config.tool,
                provider=tier.provider,
                effort=tier.effort,
                mode=tier.mode,
                quality=point.quality,
                cost=point.cost,
                latency=point.latency,
            )
        )
    carried = [row for row in previous.rows if row["method"] in release.carried_tools]
    counts = Counter(row["method"] for row in carried)
    if missing := set(release.carried_tools) - counts.keys():
        raise UnreadablePreviousTable("previous method table", f"no rows for {', '.join(sorted(missing))}")
    rows.extend(carried)
    try:
        checked_rows(rows)
    except ReleaseError as e:
        raise MethodTableRefused(str(e)) from e
    first: dict[str, str] = {tool: arm for tool, arm in previous.first.items() if tool in release.carried_tools}
    return BuiltTable(
        data=table_bytes(release.measured, rows, first),
        carried=dict(counts),
        carried_arms=tuple(row["arm"] for row in carried),
        first_left_out=tuple(arm for tool, arm in previous.first.items() if tool not in first),
    )
