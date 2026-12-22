"""Curating the top N from a screening run: ``curate``."""

import hashlib
from pathlib import Path

import pytest

from tests.fixtures import SCORER, manifest, prompt, response, verdict
from webench import api, datasets
from webench.curate import tier_spread, top_n, write_ids
from webench.errors import IdsFileWithoutIdColumn
from webench.models import Response, SuiteFile, Verdict
from webench.rules import counted_verdicts, final_responses

CONFIGS = manifest(
    "exa.research@low", "exa.research@high", "you.research@low", "you.research@high", "nimble.research@high"
).vendor_configs


def scored(prompt_id: str, vendor_config: str, quality: float) -> tuple[Response, Verdict]:
    r = response(prompt_id, vendor_config)
    return r, verdict(r, coverage=quality * 10)


def spread_of(pairs: list[tuple[Response, Verdict]], extra: list[Response] | None = None) -> dict[str, float]:
    responses = [r for r, _ in pairs] + (extra or [])
    finals = final_responses(responses)
    return tier_spread([prompt("q1")], finals, counted_verdicts([v for _, v in pairs], finals, SCORER), CONFIGS)


def test_tier_spread_per_prompt() -> None:
    spread = spread_of(
        [
            scored("q1", "exa.research@low", 0.4),
            scored("q1", "exa.research@high", 0.8),
            scored("q1", "you.research@low", 0.5),
            scored("q1", "you.research@high", 0.6),
            scored("q1", "nimble.research@high", 0.9),  # only one tier: left out
        ]
    )
    assert spread.keys() == {"q1"}
    assert abs(spread["q1"] - 0.25) < 1e-9


def test_tier_spread_counts_vendor_errors_as_zero() -> None:
    spread = spread_of(
        [scored("q1", "exa.research@low", 0.4)], extra=[response("q1", "exa.research@high", status="vendor_error")]
    )
    assert abs(spread["q1"] - (0.0 - 0.4)) < 1e-9


def test_top_n_ties_and_short_lists() -> None:
    spreads = {"c": 0.1, "b": 0.3, "a": 0.3}
    assert top_n(spreads, 2) == ["a", "b"]
    assert top_n(spreads, 5) == ["a", "b", "c"]


def test_write_ids_pins_sha256(tmp_path: Path) -> None:
    path = tmp_path / "top_ids.csv"
    digest = write_ids(path, "research", ["q2", "q1"])
    assert path.read_text() == "tool,id\nresearch,q2\nresearch,q1\n"
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()


def test_curated_ids_file_is_readable_as_a_suite_ids_file(tmp_path: Path) -> None:
    """A curated ids file is pinned by a suite, which reads ids files by an ``id`` column (as ``--ids`` does)."""
    path = tmp_path / "top.csv"
    digest = write_ids(path, "research", ["q1", "q2"])
    ids = datasets._ids_from_file(tmp_path, SuiteFile(path="top.csv", sha256=digest))
    assert ids == {"q1", "q2"}
    assert api.read_ids(path, "research") == {"q1", "q2"}


def test_an_empty_suite_ids_file_is_refused_like_an_empty_ids_flag(tmp_path: Path) -> None:
    """Read as a suite's ids file or as --ids, a file with no ``id`` column is refused: not read as keep no prompt."""
    path = tmp_path / "top.csv"
    path.write_text("")
    digest = hashlib.sha256(b"").hexdigest()
    with pytest.raises(IdsFileWithoutIdColumn, match="no id column"):
        datasets._ids_from_file(tmp_path, SuiteFile(path="top.csv", sha256=digest))
    with pytest.raises(IdsFileWithoutIdColumn, match="no id column"):
        api.read_ids(path, "research")
