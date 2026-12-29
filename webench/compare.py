"""Paired comparisons: between vendor configs, and between the two sides of an agent config."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from webench.models import (
    AgentConfig,
    ManifestVendorConfig,
    Prompt,
    Record,
    Response,
    RunManifest,
    Side,
    Split,
    Verdict,
)
from webench.rules import Key, headline_quality, scored_quality, select_prompts
from webench.stats import PairedDiff, grouped_bootstrap, paired_bootstrap

Pairing = Literal["all_asked", "both_scored"]
PAIRINGS: tuple[Pairing, ...] = ("all_asked", "both_scored")  # the headline first
TIER_ORDER = ("low", "medium", "high")  # `base` has no ladder, so it's never paired


@dataclass(frozen=True)
class Scored:
    """What every comparison reads: the questions, each (question, config)'s final response, and the verdicts that
    count, by response id."""

    prompts: Sequence[Prompt]
    finals: Mapping[Key, Response]
    verdicts: Mapping[str, Verdict]


class Comparison(Record):
    a: str
    b: str
    pairing: Pairing
    diff: PairedDiff


class PooledComparison(Record):
    """Candidate against base over several pairs of agent configs at once: one diff per pair and prompt, and one draw
    per prompt."""

    pairs: list[tuple[str, str]]  # (candidate hash, base hash)
    pairing: Pairing
    diff: PairedDiff


def per_prompt_quality(
    prompts: Iterable[Prompt],
    finals: Mapping[Key, Response],
    *,
    verdicts: Mapping[str, Verdict],
    vendor_config_hash: str,
    pairing: Pairing,
    split: Split = "test",
) -> dict[str, float]:
    """prompt_id -> quality. ``all_asked``: vendor errors count 0; ``both_scored``: scored only.
    Unscored and our_error prompts are always left out."""
    value = headline_quality if pairing == "all_asked" else scored_quality
    out: dict[str, float] = {}
    for prompt in select_prompts(prompts, split=split):
        response = finals.get((prompt.id, vendor_config_hash))
        if response is not None and (quality := value(response, verdicts)) is not None:
            out[prompt.id] = quality
    return out


def _quality(scored: Scored, config_hash: str, pairing: Pairing, split: Split) -> dict[str, float]:
    return per_prompt_quality(
        scored.prompts,
        scored.finals,
        verdicts=scored.verdicts,
        vendor_config_hash=config_hash,
        pairing=pairing,
        split=split,
    )


def compare(
    a_hash: str,
    b_hash: str,
    scored: Scored,
    *,
    pairing: Pairing,
    seed: int = 0,
    resamples: int = 2000,
    split: Split = "test",
) -> Comparison:
    """a against b on the prompts both have under ``pairing``. ValueError when they share none."""
    a = _quality(scored, a_hash, pairing, split)
    b = _quality(scored, b_hash, pairing, split)
    diff = paired_bootstrap(a, b, seed=seed, resamples=resamples)
    return Comparison(a=a_hash, b=b_hash, pairing=pairing, diff=diff)


def side_pairs(configs: Mapping[str, AgentConfig], a: Side = "candidate", b: Side = "base") -> list[tuple[str, str]]:
    """(``a`` hash, ``b`` hash) for each model and budget that has exactly one agent config on each of the two sides,
    by model then budget: candidate against base by default. A model with one of them only, or several configs on
    one, is on no pair: which two to compare would be a guess."""
    by_model: dict[tuple[str, float], dict[str, list[str]]] = {}
    for config_hash, config in configs.items():
        if config.side is None:
            continue
        by_model.setdefault((config.model, config.budget_usd), {}).setdefault(config.side, []).append(config_hash)
    return [
        (sides[a][0], sides[b][0])
        for _, sides in sorted(by_model.items())
        if len(sides.get(a, ())) == 1 and len(sides.get(b, ())) == 1
    ]


def compare_pooled(
    pairs: Sequence[tuple[str, str]],
    scored: Scored,
    *,
    pairing: Pairing,
    seed: int = 0,
    resamples: int = 2000,
    split: Split = "test",
) -> PooledComparison:
    """The first of each pair against the second (candidate against base, say) over every pair at once: the mean over
    each (pair, prompt) both have. One prompt is one draw of the interval, with its diff from every pair that has it:
    a prompt's answers from several models can move together. ValueError when no pair shares a prompt."""
    diffs: dict[str, list[float]] = {}
    for candidate_hash, base_hash in pairs:
        candidate = _quality(scored, candidate_hash, pairing, split)
        base = _quality(scored, base_hash, pairing, split)
        for prompt_id in candidate.keys() & base.keys():
            diffs.setdefault(prompt_id, []).append(candidate[prompt_id] - base[prompt_id])
    diff = grouped_bootstrap(diffs, seed=seed, resamples=resamples)
    return PooledComparison(pairs=list(pairs), pairing=pairing, diff=diff)


def ladders(configs: Mapping[str, ManifestVendorConfig]) -> list[list[str]]:
    """Group config hashes by vendor and tool. Order each ladder by tier, config name and hash. Exclude base."""
    by_vendor: dict[tuple[str, str], list[str]] = {}
    for config_hash, config in sorted(configs.items(), key=lambda item: (_rank(item[1].tier), item[1].name, item[0])):
        if config.tier in TIER_ORDER:
            by_vendor.setdefault((config.vendor, config.tool), []).append(config_hash)
    return list(by_vendor.values())


def _rank(tier: str) -> int:
    return TIER_ORDER.index(tier) if tier in TIER_ORDER else len(TIER_ORDER)


def default_pairs(manifest: RunManifest) -> list[tuple[str, str]]:
    """Every tier against every other tier of the same vendor and tool (lower tier first); none across vendors,
    ``base`` alone, and none between two configs of one tier (variants, such as parallel.research@high.ultra2x):
    neither is the higher."""
    configs = manifest.vendor_configs
    return [
        (lower, higher)
        for ladder in ladders(configs)
        for i, lower in enumerate(ladder)
        for higher in ladder[i + 1 :]
        if configs[lower].tier != configs[higher].tier
    ]
