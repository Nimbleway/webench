"""A site's ``webbench.json`` from a run's judged boards: values only.

The site file (schema_version 3) is the base. Each tool a board is given for has its rows replaced with that board's
config-level numbers and names the judge that scored them; every other tool and all the page's text are copied from
the base as they are. Rows scored by different judges never share a tool. Only aggregates
over a config are written: no prompt id, question, answer or per-prompt value reaches the file. The same boards,
base and stamp give the same bytes.
"""

import json
import re
from collections.abc import Mapping
from datetime import date
from typing import Any

from webench.config import SiteEntry, VendorConfig
from webench.errors import SiteExportRefused
from webench.metrics import Latency, VendorConfigResult
from webench.models import MEASURED_COST_SOURCES, Record, Vertical
from webench.report.board import Board
from webench.stats import Interval

SITE_SCHEMA_VERSION = 3
SCALAR_ARRAY = re.compile(r"\[\n\s*((?:[^\[\]{}\n]+,\n\s*)*[^\[\]{}\n]+)\n\s*\]")
"""A JSON array of scalars as ``json.dumps(indent=2)`` lays it out, one item per line."""


class ReleaseStamp(Record):
    """What the site's numbers come from: the routers released with them and the day the run ran."""

    webrouter: str
    tool_router: str
    data_driven_router: str
    run_date: date


class LeftOff(Record):
    """A board row, or a base row another judge scored, that the site file doesn't show, and why."""

    tool: Vertical
    name: str
    reason: str


class KeptRow(Record):
    """A row of the base file no config in vendor_configs.toml can write and the board's judge scored, copied as it
    is."""

    tool: Vertical
    name: str


class SiteExport(Record):
    content: bytes
    left_off: tuple[LeftOff, ...]
    kept: tuple[KeptRow, ...]


def _site_json(data: dict[str, Any]) -> bytes:
    """``data`` laid out as the site's own file is: two-space indent, arrays of scalars on one line, a final newline."""
    text = json.dumps(data, indent=2, ensure_ascii=False)
    joined = SCALAR_ARRAY.sub(
        lambda match: "[" + ", ".join(item.strip().rstrip(",") for item in match[1].split("\n")) + "]", text
    )
    return (joined + "\n").encode()


def _significant(value: float) -> float:
    """``value`` to 4 significant figures: a tiny cost stays above 0, a large one keeps its scale."""
    return float(f"{value:.4g}")


def _measured(result: VendorConfigResult) -> bool:
    """Every call's cost was measured; a board without the measured share (older ones) says it by its source."""
    if result.measured_cost_share is not None:
        return result.measured_cost_share == 1
    return result.cost_source in MEASURED_COST_SOURCES


def _estimate(interval: Interval) -> dict[str, Any]:
    return {"mean": round(interval.mean, 4), "ci95": [round(interval.low, 4), round(interval.high, 4)]}


class _Shown(Record):
    """A board row the site shows, with every field it needs."""

    result: VendorConfigResult
    vendor: str
    tier: str
    site: SiteEntry
    quality: Interval
    coverage: Interval
    success_rate: Interval
    latency: Latency
    board_tier: int


def _shown(result: VendorConfigResult, config: VendorConfig | None) -> _Shown | str:
    """The row as the site shows it, or why it's left off."""
    if config is None:
        return "its hash isn't in vendor_configs.toml: its params changed since the run"
    if config.site is None:
        return "no site entry in vendor_configs.toml"
    quality, coverage, success, latency = result.quality_scored, result.coverage, result.success_rate, result.latency
    if quality is None or coverage is None or result.n_answered - result.n_unscored < 1:
        return "no judged answers"
    if success is None or latency is None or result.tier_both_scored is None:
        return "no success rate, latency or tier"
    if round(latency.p50_s, 2) <= 0:
        return "median latency under 0.005 s: the site shows only positive latencies"
    if result.cost_per_query_usd is not None and result.cost_per_query_usd <= 0:
        return "cost 0: the site shows only positive costs, or none"
    return _Shown(
        result=result,
        vendor=config.vendor,
        tier=config.tier,
        site=config.site,
        quality=quality,
        coverage=coverage,
        success_rate=success,
        latency=latency,
        board_tier=result.tier_both_scored,
    )


def _row(shown: _Shown, site_tier: int) -> dict[str, Any]:
    result = shown.result
    cost = result.cost_per_query_usd
    row: dict[str, Any] = {
        "name": f"{shown.vendor}.{shown.tier}",
        "label": shown.site.label,
        "provider": shown.vendor,
        "effort": None if shown.tier == "base" else shown.tier,
        "endpoint": None,
        "is_webrouter": False,
        "n_requests": result.n_asked,
        "n_scored": result.n_answered,
        "n_judged": result.n_answered - result.n_unscored,
        "quality": _estimate(shown.quality),
        "coverage": _estimate(shown.coverage),
        "success_rate": _estimate(shown.success_rate),
        "latency": {"p50_s": round(shown.latency.p50_s, 2), "p95_s": round(shown.latency.p95_s, 2)},
        "cost": {
            "per_request_usd": None if cost is None else _significant(cost),
            "per_1k_usd": None if cost is None else _significant(1000 * cost),
        },
        "cost_source": "unknown" if cost is None else "measured" if _measured(result) else "list price",
        "tier": site_tier,
    }
    if shown.site.params is not None:
        row["params"] = shown.site.params
    return row


def _tool_rows(
    tool: Vertical,
    board: Board,
    configs: Mapping[str, VendorConfig],
    base_rows: list[dict[str, Any]],
    base_judge: str | None,
) -> tuple[list[dict[str, Any]], list[LeftOff], list[KeptRow]]:
    """The tool's rows: names already on the site in their order there, new ones after in the board's order. Tiers
    are the board's (paired over prompts both answered), renumbered from 1 over the board's rows shown. A base row
    no config with a site entry names (one webench doesn't run) is kept as it is, its tier included, when the board's
    judge scored it too, and left off when another did: their scores don't compare."""
    shown: list[_Shown] = []
    left_off: list[LeftOff] = []
    for result in board.tools[tool]:
        row = _shown(result, configs.get(result.vendor_config_hash))
        if isinstance(row, str):
            if result.tier_both_scored is not None:
                raise SiteExportRefused(
                    f"{tool}: {result.vendor_config} is tiered on the board but the site can't show it ({row}); its "
                    "rows set the other rows' tiers, so board only the configs the site shows"
                )
            left_off.append(LeftOff(tool=tool, name=result.vendor_config, reason=row))
        else:
            shown.append(row)
    tiers = sorted({row.board_tier for row in shown})
    rows = [_row(row, tiers.index(row.board_tier) + 1) for row in shown]
    written = {f"{config.vendor}.{config.tier}" for config in configs.values() if config.tool == tool and config.site}
    unwritten = [row for row in base_rows if row.get("name") not in written]
    same_judge = base_judge == board.scorer_version
    kept, dropped = (unwritten, []) if same_judge else ([], unwritten)
    reason = f"judged by {base_judge or 'an unnamed judge'}, not the board's {board.scorer_version}"
    left_off += [LeftOff(tool=tool, name=row["name"], reason=reason) for row in dropped]
    rows += kept
    position = {row.get("name"): index for index, row in enumerate(base_rows)}
    rows.sort(key=lambda row: position.get(row["name"], len(position)))
    names = [row["name"] for row in rows]
    if len(set(names)) != len(names):
        raise SiteExportRefused(f"{tool}: two shown configs share a site name; give one a variant or no site entry")
    return rows, left_off, [KeptRow(tool=tool, name=row["name"]) for row in kept]


def _checked_base(base: Any) -> dict[str, Any]:
    if not isinstance(base, dict) or base.get("schema_version") != SITE_SCHEMA_VERSION:
        found = base.get("schema_version") if isinstance(base, dict) else type(base).__name__
        raise SiteExportRefused(f"the base file's schema_version is {found}; this export writes {SITE_SCHEMA_VERSION}")
    tools = base.get("tools")
    if not isinstance(tools, list) or not all(isinstance(tool, dict) and "id" in tool for tool in tools):
        raise SiteExportRefused("the base file has no tools list of objects with an id")
    return base


def site_export(
    base: Any, boards: Mapping[Vertical, Board], configs: Mapping[str, VendorConfig], stamp: ReleaseStamp
) -> SiteExport:
    """``base`` (the parsed site file) with the boards' tools replaced, each naming its judge, and the stamp written.
    A base tool that names no judge was scored by the file's top-level ``judge``. SiteExportRefused for a
    base of another schema, a tool the base doesn't show, a board without that tool, or boards of different judges."""
    base = _checked_base(base)
    if len({board.scorer_version for board in boards.values()}) > 1:
        raise SiteExportRefused("the boards were judged by different scorer versions; judge them with one")
    if missing := sorted(set(boards) - {tool["id"] for tool in base["tools"]}):
        raise SiteExportRefused(f"the base file shows no {', '.join(missing)} tool")
    left_off: list[LeftOff] = []
    kept: list[KeptRow] = []
    tools: list[dict[str, Any]] = []
    for tool in base["tools"]:
        board = boards.get(tool["id"])
        if board is None:
            tools.append(tool)
            continue
        if tool["id"] not in board.tools:
            raise SiteExportRefused(f"the {tool['id']} board has no {tool['id']} results")
        judge = tool.get("judge", base.get("judge"))
        rows, dropped, copied = _tool_rows(tool["id"], board, configs, tool.get("providers", []), judge)
        left_off += dropped
        kept += copied
        if len(rows) == len(copied):
            raise SiteExportRefused(f"the {tool['id']} board leaves no row to show")
        n = board.n_prompts[tool["id"]]
        if n > tool.get("n", n):
            raise SiteExportRefused(
                f"the {tool['id']} board has {n} prompts and the site shows {tool['n']}: board only the site's ids"
            )
        asked = max(row["n_requests"] for row in rows)
        scored = {"judge": board.scorer_version, "n": n, "requests_left_out": max(0, n - asked), "providers": rows}
        tools.append({**tool, **scored})
    scorer = next(iter(boards.values())).scorer_version if boards else None
    out = {
        **base,
        "frozen_at": f"{stamp.run_date.isoformat()}T00:00:00+00:00",
        "tools": tools,
        "release": {
            "webrouter": stamp.webrouter,
            "tool_router": stamp.tool_router,
            "data_driven_router": stamp.data_driven_router,
            "run_date": stamp.run_date.isoformat(),
            "scorer_version": scorer,
        },
    }
    return SiteExport(content=_site_json(out), left_off=tuple(left_off), kept=tuple(kept))
