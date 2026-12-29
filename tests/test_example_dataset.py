"""The repo's ``example`` suite, which new users copy for their own data: listed, plannable and licensed."""

import tomllib
from pathlib import Path
from typing import Any, Literal

import pytest

from webench import api
from webench.api import RunRequest

ROOT = Path(__file__).resolve().parents[1]
DATA_SETS = ROOT / "data_sets"


def _manifests(suite: Path) -> dict[str, dict[str, Any]]:
    """The manifests a suite file lists, by their path under ``data_sets/``."""
    names = tomllib.loads(suite.read_text())["manifests"]
    return {name: tomllib.loads((DATA_SETS / name).read_text()) for name in names}


def test_example_suite_is_listed_with_its_tools_splits_and_a_passing_sha256() -> None:
    listed = [suite for suite in api.suites(ROOT) if suite.name == "example"]
    assert len(listed) == 1, "the repo lists no suite named example"
    example = listed[0]
    assert sorted(example.tools) == ["research", "search"]
    assert example.rows_by_split == {"pick": 1, "test": 4}
    assert example.sha256_ok is True


@pytest.mark.parametrize(
    ("tool", "vendor_configs", "calls"),
    [
        ("search", ["exa.search@high"], {"exa.search@high": 2}),
        ("research", ["parallel.research@low"], {"parallel.research@low": 2}),
        (
            "research",
            ["nimble.research@low", "parallel.research@low"],
            {"nimble.research@low": 2, "parallel.research@low": 2},
        ),
    ],
)
def test_example_run_without_keys_plans_its_two_test_questions_per_vendor_config(
    tmp_path: Path, tool: Literal["search", "research"], vendor_configs: list[str], calls: dict[str, int]
) -> None:
    # An empty runs folder: a plan counts only calls still to run, so a developer's own example run would lower it.
    request = RunRequest(tool=tool, suite="example", vendor_configs=vendor_configs, runs=tmp_path)
    rows = api.plan(ROOT, request, {}).rows
    assert len(rows) == len(vendor_configs)
    assert {row.vendor_config: row.calls for row in rows} == calls


def test_every_suite_manifest_has_a_license_and_the_examples_carry_their_sources() -> None:
    suites = {path.stem: _manifests(path) for path in sorted((DATA_SETS / "suites").glob("*.toml"))}
    assert "example" in suites, "data_sets/suites/ has no example.toml"
    assert all(suites.values()), "a suite lists no manifests"
    unlicensed = [
        name
        for manifests in suites.values()
        for name, manifest in manifests.items()
        if not str(manifest.get("license", "")).strip()
    ]
    assert unlicensed == []
    example = [(manifest["tools"], manifest["license"]) for manifest in suites["example"].values()]
    assert sorted(example) == [(["research"], "Apache-2.0"), (["search"], "MIT")]
