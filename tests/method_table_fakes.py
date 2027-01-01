"""Small synthetic measurements for provider builds. Config identities come from the real benchmark settings."""

import json
from pathlib import Path
from typing import Any

from tests.router_fakes import RELEASE_TOML
from webench import api
from webench.config import load_vendor_configs

ROOT = Path(__file__).resolve().parents[1]
SEARCH = "exa.search@low"
RESEARCH = "parallel.research@high"
CARRIED = {
    "arm": "example.extract@base",
    "method": "extract",
    "provider": "example",
    "effort": None,
    "mode": None,
    "quality": 0.45,
    "cost": 0.001,
    "latency": 0.25,
}


def metric(arm: str, **changes: Any) -> dict[str, Any]:
    configs = load_vendor_configs(ROOT / "vendor_configs.toml")
    hashes = {c.name: key for key, c in configs.configs.items()}
    return (
        dict(
            vendor_config=arm,
            vendor_config_hash=hashes[arm],
            n_asked=9,
            n_answered=7,
            n_vendor_error=2,
            n_our_error=0,
            n_unscored=0,
            dropped=False,
            quality=dict(mean=0.6, low=0.5, high=0.7),
            quality_scored=dict(mean=0.8, low=0.7, high=0.9),
            coverage=None,
            success_rate=None,
            latency=dict(p50_s=1.25, p95_s=3),
            answer_writer_latency=None,
            cost_per_query_usd=0.0123456,
            answer_writer_cost_per_query_usd=4,
            cost_source="estimated",
        )
        | changes
    )


def board_file(path: Path, tool: str, rows: list[dict[str, Any]], **changes: Any) -> Path:
    data = (
        dict(
            schema_version=4,
            scope="full_split",
            run_hash=path.stem,
            scorer_version="judge-1",
            split="test",
            n_prompts={tool: 10},
            job_requests={row["vendor_config"]: 0 for row in rows},
            tools={tool: rows},
            comparisons=[],
            created_at="2026-01-01T00:00:00Z",
            seed=0,
        )
        | changes
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def build_request(folder: Path, arms: tuple[str, ...] = (RESEARCH, SEARCH)) -> api.BuildMethodTableRequest:
    """A build of ``arms`` from one search board and one research board, each measuring one tier, in ``folder``."""
    release = folder / "release.toml"
    release.write_text(
        RELEASE_TOML + f'\n[method_table]\nversion = "0.2.0"\nmeasured = "WebBench"\ncarried_tools = ["extract"]\n'
        f"min_attempted_share = 0.9\nmin_judged_share = 0.9\narms = {json.dumps(arms)}\n"
    )
    search = board_file(folder / "search" / "board.json", "search", [metric(SEARCH)])
    research = board_file(folder / "research.json", "research", [metric(RESEARCH)], created_at="2026-01-03T00:00:00Z")
    previous = folder / "previous.json"
    previous.write_text(json.dumps({"rows": [CARRIED]}))
    return api.BuildMethodTableRequest(
        boards=[str(search.parent), str(research)], out=folder / "out", previous=previous, release=release
    )
