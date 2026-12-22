"""A candidate that says what the baseline already ships, its training date aside, needs no pilot."""

import json
from pathlib import Path

import pytest

from tests.release_run_fakes import PAIRS, Outside, ServedBaseline, attempt, golden_baseline, make_root, written
from tests.router_fakes import GOLDEN_TOOL_TABLE

DATE = b'"trained_at": "2026-11-24"'
COUNTS = b"[1, 1, 2, 1, 5]"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def reformatted_baseline() -> ServedBaseline:
    table = json.loads(GOLDEN_TOOL_TABLE.read_bytes())
    return ServedBaseline({"tool_table.json": json.dumps(table, indent=4, sort_keys=True).encode()})


@pytest.mark.parametrize(
    "baseline",
    [golden_baseline(), golden_baseline(DATE, b'"trained_at": "2027-03-01"'), reformatted_baseline()],
    ids=["another-date", "the-same-date", "another-date-and-layout"],
)
def test_a_candidate_that_differs_only_in_its_training_date_is_unchanged_and_skips_the_pilot(
    root: Path, baseline: ServedBaseline
) -> None:
    outside = Outside(baseline=baseline)
    outcome = attempt(root, outside)
    result = written(root, "release_result.json")

    assert outcome.exit_code == 0 and outcome.result.result == result["result"] == "unchanged"
    assert (outside.started, outside.scorers, outside.wheels.built) == (0, 0, [])
    assert (result["spent_usd"], result["budget_bound_usd"], result["lost"], result["not_asked"]) == (0, 0, 0, 0)
    assert (result["baseline"], result["candidate_release"]) == ("0.18.0", None)
    assert (result["failures"], result["stopped"]) == ([], None)
    assert written(root, "candidate/tool_table.json")["trained_at"] == "2027-03-01"
    assert not (root / "out" / "validation" / "stages" / "pilot" / "report.json").exists()


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (COUNTS, b"[1, 1, 3, 1, 5]"),
        (b'"version": "0.0.1"', b'"version": "0.0.2"'),
        (b'{"": [1, 1, 2, 1, 5]}', b'{"": [1, 1, 2, 1, 5], "trained_at": [0, 0, 0, 0, 0]}'),
    ],
    ids=["one-count", "version", "a-trained_at-that-isnt-top-level"],
)
def test_a_candidate_that_differs_in_anything_else_runs_the_pilot(root: Path, old: bytes, new: bytes) -> None:
    outside = Outside(baseline=golden_baseline(old, new))
    outcome = attempt(root, outside)
    assert outcome.exit_code == 0 and outcome.result.result == "passed"
    assert len(outside.asked()) == PAIRS
    assert written(root, "release_result.json")["replaced"] == ["tool_table.json"]
