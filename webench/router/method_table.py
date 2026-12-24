"""Build WebRouter's method table in release order, with the previous release's rows for the tools no board measures."""

import json
from collections import Counter
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

from web_router.constants_data_driven import DATA_DRIVEN_DATA_DIR, DATA_DRIVEN_MANIFEST_FILE
from web_router.exceptions import ConfigurationError
from web_router.routing.data_driven.methods import METHOD_ENTRY, checked_rows
from web_router.routing.data_driven.table import read_release

from webench.config import VendorConfigs
from webench.errors import MethodTableRefused, UnreadablePreviousTable
from webench.hashing import sha256_hex
from webench.release import MethodTableRelease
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


def previous_table(path: Path | None) -> PreviousTable:
    where = str(path or "WebRouter's installed method table")
    try:
        if path is None:
            entry = read_release(DATA_DRIVEN_MANIFEST_FILE)[METHOD_ENTRY]
            data = files("web_router").joinpath(*DATA_DRIVEN_DATA_DIR, entry["file"]).read_bytes()
            if sha256_hex(data) != entry["sha256"]:
                raise ValueError("sha256 differs from its manifest")
        else:
            data = path.read_bytes()
        rows = json.loads(data)["rows"]
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("rows must be a list of objects")
        checked_rows(rows)
    except (ConfigurationError, OSError, KeyError, TypeError, ValueError) as e:
        raise UnreadablePreviousTable(where, str(e)) from e
    return PreviousTable(sha256_hex(data), rows)


@dataclass(frozen=True)
class BuiltTable:
    data: bytes
    carried: dict[str, int]
    carried_arms: tuple[str, ...]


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
    if gone := release.carried_costs.keys() - {row["arm"] for row in carried}:
        raise UnreadablePreviousTable("previous method table", f"no rows for carried_costs' {', '.join(sorted(gone))}")
    rows.extend(row | {"cost": release.carried_costs.get(row["arm"], row["cost"])} for row in carried)
    try:
        checked_rows(rows)
    except ConfigurationError as e:
        raise MethodTableRefused(str(e)) from e
    data = (json.dumps({"_about": ABOUT, "measured": release.measured, "rows": rows}, indent=2) + "\n").encode()
    return BuiltTable(data, dict(counts), tuple(row["arm"] for row in carried))
