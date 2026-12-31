"""Build WebRouter's method table in release order, keeping the previous release's carried rows verbatim."""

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


def _all_or_none_have_arrivals(rows: list[dict[str, Any]]) -> None:
    """MethodTableRefused naming the tiers to measure again when only some of a tool's rows have arrival times: the
    router can't rank them together."""
    timed = {row["method"] for row in rows if "arrivals_s" in row}
    if untimed := [row["arm"] for row in rows if row["method"] in timed and "arrivals_s" not in row]:
        raise MethodTableRefused(
            f"the boards give no arrival times for {', '.join(untimed)}, but do for other tiers of the same tool; "
            "regenerate their boards with `webench board`"
        )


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
            | ({"arrivals_s": list(point.arrivals_s)} if point.arrivals_s else {})
        )
    _all_or_none_have_arrivals(rows)
    carried = [row for row in previous.rows if row["method"] in release.carried_tools]
    counts = Counter(row["method"] for row in carried)
    if missing := set(release.carried_tools) - counts.keys():
        raise UnreadablePreviousTable("previous method table", f"no rows for {', '.join(sorted(missing))}")
    rows.extend(carried)
    try:
        checked_rows(rows)
    except ConfigurationError as e:
        raise MethodTableRefused(str(e)) from e
    data = (json.dumps({"_about": ABOUT, "measured": release.measured, "rows": rows}, indent=2) + "\n").encode()
    return BuiltTable(data, dict(counts), tuple(row["arm"] for row in carried))
