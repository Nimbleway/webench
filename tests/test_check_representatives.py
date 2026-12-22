"""`webench check` on runs with variants and tier-hint tables: which config stands for a tier or a vendor follows
the config names, never the config hashes. Offline, no keys."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import SCORER, T0, manifest, prompt, response, verdict
from webench.check import CheckReport, CheckThresholds, check_of, load_check, render_check
from webench.cli import __main__ as cli
from webench.models import ManifestVendorConfig, Prompt, Response, Verdict
from webench.store import RunFolder

FULL = {"factual_accuracy": 9.0, "coverage": 9.0, "hallucination": 9.0}
MISS = {"factual_accuracy": 3.0, "coverage": 9.0, "hallucination": 9.0}
HASH_ORDERS = pytest.mark.parametrize("reverse", [False, True], ids=["hashes ascending", "hashes descending"])


def entry(name: str, params: Mapping[str, Any]) -> ManifestVendorConfig:
    head, tier = name.split("@")
    vendor, tool = head.split(".")
    return ManifestVendorConfig(vendor=vendor, tool=tool, tier=tier.split(".")[0], name=name, params=dict(params))


def hashes_of(names: Sequence[str], *, reverse: bool) -> dict[str, str]:
    """A hash per config name, rising with the order of ``names`` or falling: what a change of params does."""
    digits = "0123456789abcdef"
    ordered = list(reversed(names)) if reverse else list(names)
    return {name: digits[i + 1] * 16 for i, name in enumerate(ordered)}


def write_run(
    root: Path,
    hashes: Mapping[str, str],
    prompts: Sequence[Prompt],
    dims: Mapping[tuple[str, str], Mapping[str, float]],
    *,
    tier_hint_table: Mapping[str, list[str]] | None = None,
    params: Mapping[str, Any] | None = None,
) -> RunFolder:
    """A run folder whose configs sit under the given hashes; ``dims`` holds each (config name, prompt id) that
    answered, with its verdict's dims."""
    folder = RunFolder(root)
    root.mkdir(parents=True, exist_ok=True)
    configs = {config_hash: entry(name, params or {}) for name, config_hash in hashes.items()}
    update = {"vendor_configs": configs, "tier_hint_table": dict(tier_hint_table or {})}
    folder.manifest.write_text(manifest().model_copy(update=update).model_dump_json())
    folder.prompts.write_text("".join(p.model_dump_json(by_alias=True) + "\n" for p in prompts))
    responses: list[Response] = []
    verdicts: list[Verdict] = []
    for (name, prompt_id), scored in dims.items():
        answer = response(prompt_id).model_copy(update={"vendor_config": name, "vendor_config_hash": hashes[name]})
        responses.append(answer)
        verdicts.append(verdict(answer).model_copy(update={"dims": dict(scored)}))
    folder.responses.write_text("".join(r.model_dump_json() + "\n" for r in responses))
    path = folder.verdicts(SCORER)
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(v.model_dump_json() + "\n" for v in verdicts))
    return folder


def report_of(folder: RunFolder, thresholds: CheckThresholds | None = None) -> CheckReport:
    return check_of(load_check(folder), thresholds or CheckThresholds(min_effort_pairs=10), created_at=T0)


def named(report: CheckReport) -> dict[str, Any]:
    """Everything a check says that names no hash: the same run under other hashes must give the same."""
    return report.model_dump(
        mode="json",
        exclude={
            "health": {"__all__": {"vendor_config_hash"}},
            "effort": {"__all__": {"higher_hash", "lower_hash"}},
            "ladders": {"__all__": {"config_hashes", "variant_hashes"}},
            "quality": {"__all__": {"provider_hashes": True, "spread": {"best_config_hashes"}}},
        },
    )


QUESTIONS = [f"q{i}" for i in range(1, 13)]
LOW, FAST, HIGH, MAX = "exa.research@low", "exa.research@low.fast", "exa.research@high", "exa.research@high.max"
OTHER = "you.research@low"


def two_low_variants(root: Path, *, reverse: bool, params: Mapping[str, Any] | None = None) -> RunFolder:
    """The plain low tier meets all three correctness bars; an extra scored dimension puts its mean below high.
    Against the plain low, high wins every question; against the variant it loses every one."""
    dims: dict[tuple[str, str], Mapping[str, float]] = {}
    for q in QUESTIONS:
        dims[LOW, q] = {**FULL, "relevance": 0.0}
        dims[FAST, q] = {"factual_accuracy": 8.0, "coverage": 10.0, "hallucination": 10.0}
        dims[HIGH, q] = {"factual_accuracy": 8.5, "coverage": 8.5, "hallucination": 8.5}
        dims[OTHER, q] = FULL
    hashes = hashes_of((LOW, FAST, HIGH, OTHER), reverse=reverse)
    return write_run(root, hashes, [prompt(q) for q in QUESTIONS], dims, params=params)


@HASH_ORDERS
def test_the_plain_low_config_is_the_effort_baseline_whatever_the_hashes(tmp_path: Path, reverse: bool) -> None:
    report = report_of(two_low_variants(tmp_path, reverse=reverse))
    [effort] = report.effort
    assert (effort.lower, effort.higher) == (LOW, HIGH)
    assert (effort.pairs, effort.wins, effort.losses) == (12, 12, 0)
    assert effort.verdict == "pass"


@HASH_ORDERS
def test_the_plain_low_config_stands_for_its_vendor_in_saturation(tmp_path: Path, reverse: bool) -> None:
    [quality] = report_of(two_low_variants(tmp_path, reverse=reverse)).quality
    assert (quality.saturation.checked, quality.saturation.saturated) == (12, 12)
    assert quality.providers == {"exa": [LOW], "you": [OTHER]}


def test_a_run_with_two_low_variants_reads_the_same_under_any_hashes_and_params(tmp_path: Path) -> None:
    first = report_of(two_low_variants(tmp_path / "a", reverse=False))
    second = report_of(two_low_variants(tmp_path / "b", reverse=True, params={"effort": "other"}))
    assert named(first) == named(second)
    assert render_check(first) == render_check(second)


def high_variants(root: Path, names: Sequence[str], *, reverse: bool) -> RunFolder:
    """Low scores 50; of the high tier's configs, the one named first by the rule scores 60 and any other 30."""
    by_rule = sorted((n for n in names if "@high" in n), key=lambda n: (n != HIGH, n))
    dims: dict[tuple[str, str], Mapping[str, float]] = {}
    for q in QUESTIONS:
        dims[LOW, q] = {"coverage": 5.0}
        for name in by_rule:
            dims[name, q] = {"coverage": 6.0 if name == by_rule[0] else 3.0}
    return write_run(root, hashes_of(names, reverse=reverse), [prompt(q) for q in QUESTIONS], dims)


@HASH_ORDERS
def test_a_ladder_scores_each_tier_by_its_plain_config_and_names_it(tmp_path: Path, reverse: bool) -> None:
    report = report_of(high_variants(tmp_path, (LOW, HIGH, MAX), reverse=reverse))
    [ladder] = report.ladders
    assert ladder.scores == {"low": 0.5, "high": 0.6}
    assert ladder.configs == {"low": LOW, "high": HIGH}
    assert ladder.variants == {"high": [MAX]}
    assert ladder.ordered is True
    assert [(e.lower, e.higher, e.verdict) for e in report.effort] == [(LOW, HIGH, "pass"), (LOW, MAX, "fail")]
    markdown = render_check(report)
    assert f"{LOW} 50.0, {HIGH} 60.0" in markdown
    assert f"{MAX} (high is scored by {HIGH})" in markdown


@HASH_ORDERS
def test_a_tier_with_only_variants_is_scored_by_the_first_name(tmp_path: Path, reverse: bool) -> None:
    first, second = "exa.research@high.a", "exa.research@high.b"
    report = report_of(high_variants(tmp_path, (LOW, second, first), reverse=reverse))
    [ladder] = report.ladders
    assert ladder.configs == {"low": LOW, "high": first}
    assert ladder.variants == {"high": [second]}
    assert ladder.scores == {"low": 0.5, "high": 0.6}
    assert [e.higher for e in report.effort] == [first, second]


def test_a_low_variant_left_out_of_the_effort_check_is_named(tmp_path: Path) -> None:
    report = report_of(two_low_variants(tmp_path, reverse=False))
    [ladder] = [row for row in report.ladders if row.vendor == "exa"]
    assert ladder.variants == {"low": [FAST]}
    assert f"{FAST} (low is scored by {LOW})" in render_check(report)


NIMBLE_MEDIUM, NIMBLE_HIGH = "nimble.research@medium", "nimble.research@high"
PARALLEL_HIGH, PARALLEL_ULTRA = "parallel.research@high", "parallel.research@high.ultra2x"
TIER_HINT = {"medium": [NIMBLE_MEDIUM, PARALLEL_HIGH], "high": [NIMBLE_HIGH, PARALLEL_ULTRA]}
MEDIUM_QUESTIONS = [f"m{i}" for i in range(1, 9)]
HIGH_QUESTIONS = [f"h{i}" for i in range(1, 9)]


def tier_hint_run(root: Path, *, reverse: bool, params: Mapping[str, Any] | None = None) -> RunFolder:
    """The public use-case layout: 8 medium questions asked of nimble medium and parallel high, 8 high questions of
    nimble high and parallel ultra2x. Every medium answer is fully correct; parallel misses every high question."""
    dims: dict[tuple[str, str], Mapping[str, float]] = {}
    for q in MEDIUM_QUESTIONS:
        dims[NIMBLE_MEDIUM, q] = FULL
        dims[PARALLEL_HIGH, q] = FULL
    for q in HIGH_QUESTIONS:
        dims[NIMBLE_HIGH, q] = FULL
        dims[PARALLEL_ULTRA, q] = MISS
    prompts = [prompt(q, tier_hint="medium") for q in MEDIUM_QUESTIONS]
    prompts += [prompt(q, tier_hint="high") for q in HIGH_QUESTIONS]
    hashes = hashes_of((NIMBLE_MEDIUM, NIMBLE_HIGH, PARALLEL_HIGH, PARALLEL_ULTRA), reverse=reverse)
    return write_run(root, hashes, prompts, dims, tier_hint_table=TIER_HINT, params=params)


@HASH_ORDERS
def test_a_tier_hint_run_checks_every_answered_question_for_saturation(tmp_path: Path, reverse: bool) -> None:
    [quality] = report_of(tier_hint_run(tmp_path, reverse=reverse)).quality
    assert (quality.saturation.checked, quality.saturation.saturated) == (16, 8)
    assert quality.saturation.prompt_ids == MEDIUM_QUESTIONS
    assert quality.spread is not None and quality.spread.n == 16


@HASH_ORDERS
def test_a_tier_hint_run_names_each_vendors_config_per_tier(tmp_path: Path, reverse: bool) -> None:
    [quality] = report_of(tier_hint_run(tmp_path, reverse=reverse)).quality
    assert quality.providers == {"nimble": [NIMBLE_MEDIUM, NIMBLE_HIGH], "parallel": [PARALLEL_HIGH, PARALLEL_ULTRA]}


def test_a_tier_hint_run_reads_the_same_under_any_hashes_and_params(tmp_path: Path) -> None:
    first = report_of(tier_hint_run(tmp_path / "a", reverse=False))
    second = report_of(tier_hint_run(tmp_path / "b", reverse=True, params={"processor": "other"}))
    assert named(first) == named(second)
    assert render_check(first) == render_check(second)


def test_a_vendor_with_two_configs_of_one_hinted_tier_votes_once(tmp_path: Path) -> None:
    table = {"high": [NIMBLE_HIGH, PARALLEL_HIGH, PARALLEL_ULTRA]}
    dims = {(name, q): (MISS if name == PARALLEL_ULTRA else FULL) for name in table["high"] for q in HIGH_QUESTIONS}
    prompts = [prompt(q, tier_hint="high") for q in HIGH_QUESTIONS]
    hashes = hashes_of((PARALLEL_ULTRA, PARALLEL_HIGH, NIMBLE_HIGH), reverse=False)
    [quality] = report_of(write_run(tmp_path, hashes, prompts, dims, tier_hint_table=table)).quality
    assert quality.providers == {"nimble": [NIMBLE_HIGH], "parallel": [PARALLEL_HIGH]}
    assert (quality.saturation.checked, quality.saturation.saturated) == (8, 8)
    assert quality.noise is None and quality.friedman is None


def test_a_question_with_no_tier_hint_is_read_at_each_vendors_lowest_tier(tmp_path: Path) -> None:
    dims = {(name, "q1"): FULL for name in (NIMBLE_MEDIUM, NIMBLE_HIGH, PARALLEL_HIGH, PARALLEL_ULTRA)}
    hashes = hashes_of((NIMBLE_HIGH, NIMBLE_MEDIUM, PARALLEL_ULTRA, PARALLEL_HIGH), reverse=False)
    folder = write_run(tmp_path, hashes, [prompt("q1")], dims, tier_hint_table=TIER_HINT)
    [quality] = report_of(folder).quality
    assert quality.providers == {"nimble": [NIMBLE_MEDIUM], "parallel": [PARALLEL_HIGH]}
    assert quality.saturation.checked == 1


def test_an_ordinary_run_keeps_one_lowest_tier_config_per_vendor(tmp_path: Path) -> None:
    names = (
        "exa.research@low",
        "exa.research@high",
        "parallel.research@low",
        "you.research@medium",
        "brave.research@base",
    )
    dims = {(name, q): FULL for name in names for q in ("q1", "q2")}
    folder = write_run(tmp_path, hashes_of(names, reverse=True), [prompt("q1"), prompt("q2")], dims)
    [quality] = report_of(folder).quality
    assert quality.providers == {
        "brave": ["brave.research@base"],
        "exa": ["exa.research@low"],
        "parallel": ["parallel.research@low"],
        "you": ["you.research@medium"],
    }
    assert quality.saturation.checked == 2


@HASH_ORDERS
def test_the_cli_json_and_markdown_agree_on_a_tier_hint_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], reverse: bool
) -> None:
    folder = tier_hint_run(tmp_path / "run", reverse=reverse)
    assert cli.run(["check", "--run", str(folder.root)], root=tmp_path) == 0
    assert "gates: PASS" in capsys.readouterr().out
    written = json.loads((folder.root / "check.json").read_text())
    [quality] = written["quality"]
    assert (quality["saturation"]["checked"], quality["saturation"]["saturated"]) == (16, 8)
    assert quality["providers"]["parallel"] == [PARALLEL_HIGH, PARALLEL_ULTRA]
    markdown = (folder.root / "CHECK.md").read_text()
    assert "Saturated: 8 of 16 questions (50%; lower is better)" in markdown
    assert (
        f"Lowest-tier representatives: nimble ({NIMBLE_MEDIUM}, {NIMBLE_HIGH}), "
        f"parallel ({PARALLEL_HIGH}, {PARALLEL_ULTRA})." in markdown
    )
    assert written["effort"] == [] and "No vendor has two tiers with a question both scored." in markdown
