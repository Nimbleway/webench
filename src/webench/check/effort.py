"""Does effort pay: each vendor's higher tiers against its lowest, on the questions both scored."""

import statistics
from collections.abc import Mapping, Sequence
from typing import Literal

from webench.check.data import CheckData
from webench.check.health import ConfigHealth
from webench.check.stats import sign_test_p
from webench.check.thresholds import CheckThresholds
from webench.compare import ladders
from webench.models import Prompt, Record
from webench.rules import response_quality

ORDER_SLACK = 0.01  # a tier may score this much (1 point) under the tier below it and still count as ordered

EffortVerdict = Literal["pass", "not significant", "fail", "too early"]


class EffortCheck(Record):
    """``higher`` against ``lower`` on the questions both have a scored answer to: the mean gain (0-1), the wins and
    losses (ties dropped) and the exact sign test's p."""

    vendor: str
    tool: str
    higher: str
    lower: str
    higher_hash: str = ""
    lower_hash: str = ""
    pairs: int
    gain: float
    wins: int
    losses: int
    sign_test_p: float
    verdict: EffortVerdict


class LadderOrder(Record):
    """A vendor's mean score per tier, lowest tier first, and whether each tier is at least the one below it (less
    ORDER_SLACK). None when some tier has no score yet."""

    vendor: str
    tool: str
    scores: dict[str, float | None]
    configs: dict[str, str] = {}
    variants: dict[str, list[str]] = {}
    config_hashes: dict[str, str] = {}
    variant_hashes: dict[str, list[str]] = {}
    ordered: bool | None


def _scored(data: CheckData, prompts: Sequence[Prompt], config_hash: str) -> dict[str, float]:
    out = {}
    for prompt in prompts:
        verdict = data.scored(data.finals.get((prompt.id, config_hash)))
        if verdict is not None and (quality := response_quality(verdict)) is not None:
            out[prompt.id] = quality
    return out


def _verdict(gain: float, pairs: int, more_wins: bool, p: float, thresholds: CheckThresholds) -> EffortVerdict:
    """The sign test is two-sided, so a low p also comes from many losses. A significant split passes with more wins
    and fails with more losses, whatever the mean says (a few big wins can lift it over many small losses)."""
    if pairs < thresholds.min_effort_pairs:
        return "too early"
    if gain <= 0:
        return "fail"
    if p >= thresholds.effort_alpha:
        return "not significant"
    return "pass" if more_wins else "fail"


def effort_checks(data: CheckData, prompts: Sequence[Prompt], thresholds: CheckThresholds) -> list[EffortCheck]:
    """Every higher tier of each ladder (``compare.ladders``) against its lowest tier; none for a pair with no
    question both scored, or between two configs of one tier."""
    configs = data.manifest.vendor_configs
    out = []
    for ladder in ladders(configs):
        lower = ladder[0]
        low = _scored(data, prompts, lower)
        for higher in ladder[1:]:
            if configs[higher].tier == configs[lower].tier:
                continue
            high = _scored(data, prompts, higher)
            diffs = [high[i] - low[i] for i in sorted(high.keys() & low.keys())]
            if not diffs:
                continue
            gain = statistics.fmean(diffs)
            wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
            p = sign_test_p(wins, losses)
            out.append(
                EffortCheck(
                    vendor=configs[higher].vendor,
                    tool=configs[higher].tool,
                    higher=configs[higher].name,
                    lower=configs[lower].name,
                    higher_hash=higher,
                    lower_hash=lower,
                    pairs=len(diffs),
                    gain=round(gain, 6),
                    wins=wins,
                    losses=losses,
                    sign_test_p=p,
                    verdict=_verdict(gain, len(diffs), wins > losses, p, thresholds),
                )
            )
    return out


def ladder_orders(data: CheckData, health: Mapping[str, ConfigHealth]) -> list[LadderOrder]:
    """Each ladder of two tiers or more: its configs' mean scores by tier (the first config of a tier when there are
    variants) and whether they rise."""
    configs = data.manifest.vendor_configs
    out = []
    for ladder in ladders(configs):
        scores: dict[str, float | None] = {}
        representatives: dict[str, str] = {}
        variants: dict[str, list[str]] = {}
        for config_hash in ladder:
            tier = configs[config_hash].tier
            if tier in representatives:
                variants.setdefault(tier, []).append(config_hash)
                continue
            representatives[tier] = config_hash
            scores[tier] = health[config_hash].mean_score
        if len(scores) < 2:
            continue
        known = [value for value in scores.values() if value is not None]
        ordered = (
            all(round(a - b, 6) <= ORDER_SLACK for a, b in zip(known, known[1:], strict=False))
            if len(known) == len(scores)
            else None
        )
        first = configs[ladder[0]]
        out.append(
            LadderOrder(
                vendor=first.vendor,
                tool=first.tool,
                scores=scores,
                ordered=ordered,
                configs={tier: configs[h].name for tier, h in representatives.items()},
                config_hashes=representatives,
                variants={tier: [configs[h].name for h in hashes] for tier, hashes in variants.items()},
                variant_hashes=variants,
            )
        )
    return out
