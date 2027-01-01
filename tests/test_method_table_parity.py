"""Rebuild the public aggregates only when the caller supplies the frozen site export."""

import json
import os
from datetime import datetime
from importlib.resources import files
from pathlib import Path

import pytest
from webrouter_data_driven.constants import DATA_DRIVEN_DATA_DIR

from tests.method_table_fakes import ROOT
from webench import api
from webench.config import load_vendor_configs
from webench.errors import UnreadableBoard
from webench.hashing import file_sha256, sha256_hex
from webench.release import read_release
from webench.router.measures import Measure, Measurements
from webench.router.method_table import method_table, previous_table

SITE_SHA256 = "9716fca8e03230300ccdb8a193f114667b75dc7ec51030f8ae23a97236ca6960"
SHIPPED_SHA256 = "5121eeb8c4166d12aa684926676a6b852754598b31edec3d0de2424869507b2a"
SHIPPED = files("webrouter_data_driven").joinpath(*DATA_DRIVEN_DATA_DIR, "method_table.json")
FIRECRAWL = "firecrawl.search@base"


def test_installed_method_table_is_the_pinned_reference() -> None:
    assert sha256_hex(SHIPPED.read_bytes()) == SHIPPED_SHA256


@pytest.mark.skipif(not os.environ.get("WEBENCH_SITE_DATA"), reason="WEBENCH_SITE_DATA is not set")
def test_frozen_subset_reproduces_historical_rows_but_cannot_build_a_release(tmp_path: Path) -> None:
    source = Path(os.environ["WEBENCH_SITE_DATA"])
    assert file_sha256(source) == SITE_SHA256
    site = json.loads(source.read_bytes())
    request = api.BuildMethodTableRequest(boards=[str(source)], release=ROOT / "release.toml", out=tmp_path)
    with pytest.raises(UnreadableBoard):
        api.build_method_table(ROOT, request)
    assert not (tmp_path / "candidate.json").exists()

    # The site selected 100 questions per tool after scoring. Replay its published numbers as historical aggregates.
    points = {}
    for tool in site["tools"]:
        method = tool["id"]
        if method not in {"search", "research"}:
            continue
        for provider in tool["providers"]:
            if provider["is_webrouter"] or " · agent" in provider["name"]:
                continue
            arm = provider["name"].replace(".", f".{method}@")
            points[arm] = Measure(
                provider["quality"]["mean"],
                round(provider["cost"]["per_request_usd"], 5),
                provider["latency"]["p50_s"],
                arrivals_s=None,
            )

    release = read_release(request.release).method_table
    assert release is not None
    comparable = tuple(arm for arm in release.arms if arm != FIRECRAWL)  # site measured v1, current config uses v2
    historical = release.model_copy(update={"arms": comparable})
    measurements = Measurements(points, site["judge"], datetime.fromisoformat(site["frozen_at"]).date(), [])
    built = method_table(
        historical, load_vendor_configs(ROOT / "vendor_configs.toml"), measurements, previous_table(None)
    )
    rendered, carried = built.data, built.carried
    assert (len(comparable), carried) == (32, {"extract": 11, "browse": 3})
    expected = json.loads(SHIPPED.read_bytes())
    rows = {r["arm"]: r for r in expected["rows"]}
    for arm, old, correct in [
        ("perplexity.search@low", "perplexity-fast", "perplexity-fast+fast"),
        ("perplexity.search@high", None, "fast"),
    ]:
        assert rows[arm]["mode"] == old
        rows[arm]["mode"] = correct
    expected["rows"].remove(rows[FIRECRAWL])
    assert json.loads(rendered) == expected
