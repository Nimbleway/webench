"""The data-driven router against its golden file: what the training code returned for two thousand requests,
with the release's search-or-research model loaded."""

from __future__ import annotations

import gzip
import hashlib
import json
from importlib import resources
from pathlib import Path
from typing import Any

import pytest

from scripts import import_release as importer
from scripts.release_prompts import prompts
from webrouter_data_driven.constants import DATA_DRIVEN_DATA_DIR, DATA_DRIVEN_MANIFEST_FILE
from webrouter_data_driven.stage2 import shipped_stage2
from webrouter_data_driven.stage2_features import featurize_stage2
from webrouter_data_driven.table import shipped_table

GOLDEN = Path(__file__).parent / "data" / "golden.jsonl.gz"
DATA = resources.files("webrouter_data_driven").joinpath(*DATA_DRIVEN_DATA_DIR)


def _golden() -> list[list[Any]]:
    return [json.loads(line) for line in gzip.decompress(GOLDEN.read_bytes()).decode("utf-8").splitlines()]


UNREACHABLE = {"answer_type=none"}
"""Model weights for a value web-router's features never compute: training rows with no answer type."""


def test_features_table_model_and_browse_rule_agree_with_the_training_code_on_every_golden_request() -> None:
    assert not importer.differences(_golden())


def test_every_golden_row_replays_the_shipped_model() -> None:
    model = shipped_stage2()
    assert model is not None
    assert all(len(row) == importer.MODEL_ROW for row in _golden()), "run make data-driven-router with the model"
    assert {row[5] for row in _golden()} == {"search", "research", "extract", "browse"}


def test_the_golden_file_covers_every_value_the_model_weighs() -> None:
    model = shipped_stage2()
    assert model is not None
    seen = {f"{name}={value}" for row in _golden() for name, value in featurize_stage2(row[0], model.features).items()}
    assert set(model.onehot) - seen <= UNREACHABLE


def test_the_golden_file_covers_every_feature_value_and_every_full_row_of_the_table() -> None:
    table, rows = shipped_table(), _golden()
    for index in range(len(table.features)):
        in_table = {key.split("|")[index] for key in table.tables[-1]}
        assert in_table <= {row[1][index] for row in rows}
    missed = set(table.tables[-1]) - {"|".join(row[1]) for row in rows}
    assert not missed and {row[2] for row in rows} == set(table.labels)


def test_the_golden_file_was_built_from_the_current_request_list() -> None:
    assert [prompt for prompt, *_ in _golden()] == prompts(), "run make data-driven-router after changing the list"


@pytest.mark.parametrize("entry", ["stage2", "method_table"])
def test_the_manifest_names_each_shipped_release_file_by_its_checksum(entry: str) -> None:
    manifest = json.loads((DATA / DATA_DRIVEN_MANIFEST_FILE).read_text(encoding="utf-8"))
    content = (DATA / manifest[entry]["file"]).read_bytes()
    assert manifest[entry]["sha256"] == hashlib.sha256(content).hexdigest()


def test_the_manifest_names_the_shipped_table_by_its_checksum() -> None:
    manifest = json.loads((DATA / DATA_DRIVEN_MANIFEST_FILE).read_text(encoding="utf-8"))
    table = (DATA / manifest["tool_table"]["file"]).read_bytes()
    assert manifest["tool_table"]["sha256"] == hashlib.sha256(table).hexdigest()
    assert manifest["tool_table"]["requests"] == json.loads(table)["tables"][0][""][-1]
    assert shipped_table().version == manifest["version"]
