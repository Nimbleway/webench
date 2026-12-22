"""The tool table trained from the V1 training data is byte-identical to the one WebRouter ships.

The data isn't in this repo: point WEBENCH_V1_DATASETS at a folder holding the release's input files to run it.
The folder needs no manifest: the test pins the files as they are, in a dataset folder of links to them.
"""

import os
from datetime import date
from importlib.resources import files
from pathlib import Path

import pytest

from tests.router_fakes import manifest_toml
from webench import api
from webench.hashing import file_sha256, sha256_hex
from webench.release import read_release

ROOT = Path(__file__).resolve().parents[1]
DATASETS_ENV = "WEBENCH_V1_DATASETS"
SHIPPED_TOOL_TABLE_SHA256 = "6e993a376dd4269068b3e36dcdced9474f702453238d4145b73ec2e3bb7c8170"
"""web_router's ``data/data_driven/tool_table.json`` (table 0.1.1, trained 2026-11-24)."""


def test_the_pinned_sha256_is_the_table_the_installed_web_router_ships() -> None:
    shipped = files("web_router") / "data" / "data_driven" / "tool_table.json"
    assert sha256_hex(shipped.read_bytes()) == SHIPPED_TOOL_TABLE_SHA256


def _linked_dataset(source: Path, folder: Path) -> Path:
    config = read_release(ROOT / "release.toml").tool_table
    assert config is not None
    names = list(config.inputs)
    folder.mkdir()
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).symlink_to(source / name)
    (folder / "manifest.toml").write_text(manifest_toml(folder, names))
    return folder


@pytest.mark.skipif(not os.environ.get(DATASETS_ENV), reason=f"{DATASETS_ENV} is not set")
def test_tool_table_from_v1_data_is_the_shipped_one(tmp_path: Path) -> None:
    request = api.BuildToolTableRequest(
        datasets=str(_linked_dataset(Path(os.environ[DATASETS_ENV]).resolve(), tmp_path / "datasets")),
        cache=tmp_path / "cache",
        out=tmp_path / "out",
        release=ROOT / "release.toml",
        trained_at=date(2026, 11, 24),
    )
    api.build_tool_table(ROOT, request)
    assert file_sha256(tmp_path / "out" / "tool_table.json") == SHIPPED_TOOL_TABLE_SHA256
