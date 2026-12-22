"""The golden replay checks the search-or-research model and the browse rule, not only the tool table."""

from __future__ import annotations

import copy
import gzip
import json
from typing import Any

import pytest

from scripts import import_release as importer
from webrouter_data_driven.table import shipped_table

GOLDEN = [json.loads(line) for line in gzip.decompress(importer.GOLDEN.read_bytes()).decode("utf-8").splitlines()]
"""What the training code itself gave each fixed request: the rows are its output, not web-router's."""
FINAL = ("research", "search", "browse", "extract")
PROMPTS = tuple(next(row[0] for row in GOLDEN if row[5] == method) for method in FINAL)
"""The first golden request the training code routed to each final method."""


def _row(prompt: str) -> list[Any]:
    """A copy of the golden row the training code wrote for ``prompt``."""
    return copy.deepcopy(next(row for row in GOLDEN if row[0] == prompt))


def test_the_replay_accepts_rows_that_match_the_model_and_the_browse_rule() -> None:
    rows = [_row(prompt) for prompt in PROMPTS]
    assert [row[5] for row in rows] == list(FINAL)
    assert importer.differences(rows) == []


def test_the_replay_flags_a_stage2_feature_value_the_training_code_computed_otherwise() -> None:
    row = _row(PROMPTS[0])
    row[3] = ["changed", *row[3][1:]]
    (line,) = importer.differences([row])
    assert "stage-2 features" in line and "changed" in line


@pytest.mark.parametrize("gap", [1e-6, -1e-3])
def test_the_replay_flags_a_model_score_off_by_more_than_the_bound(gap: float) -> None:
    row = _row(PROMPTS[1])
    row[4] += gap
    (line,) = importer.differences([row])
    assert "p_research" in line


def test_the_replay_accepts_a_score_within_the_bound() -> None:
    row = _row(PROMPTS[1])
    row[4] += importer.P_RESEARCH_BOUND / 2
    assert importer.differences([row]) == []


@pytest.mark.parametrize("prompt", PROMPTS)
def test_the_replay_flags_a_final_method_the_training_code_chose_otherwise(prompt: str) -> None:
    row = _row(prompt)
    row[5] = "search" if row[5] != "search" else "research"
    (line,) = importer.differences([row])
    assert f"-> {row[5]}" in line


def test_rows_that_replay_a_model_need_a_release_that_ships_one() -> None:
    row = _row(PROMPTS[0])
    (line,) = importer.differences([row], table=shipped_table(), stage2=None)
    assert line == importer.MSG_NO_MODEL_SHIPPED
