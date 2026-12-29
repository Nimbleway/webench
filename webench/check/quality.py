"""Do the questions separate vendors: saturated questions, how far a measured gap may be off, the spread between
vendors, a Friedman test, and the spread judge noise alone would give.

On one question a vendor is scored at its lowest tier (a vendor with no tier ladder, at ``base``),
where a vendor_error counts 0 as on the board's headline. Spread uses each vendor's best available score instead.
"""

import itertools
import random
import statistics
from collections.abc import Collection, Mapping, Sequence

from webench.check.data import CheckData
from webench.check.stats import FriedmanResult, friedman
from webench.compare import TIER_ORDER
from webench.models import Prompt, Record
from webench.rules import fully_correct, headline_quality, response_quality
from webench.runner.plan import at_its_tier
from webench.stats import Z

FRIEDMAN_MIN_PROVIDERS = 3
FRIEDMAN_MIN_QUESTIONS = 5
NOISE_MIN_PAIRS = 10
NOISE_DRAWS = 4000
MARGIN_MIN_QUESTIONS = 30
"""Fewer give a range that luck alone can make small."""


class Saturation(Record):
    """Questions the vendors' lowest tiers got fully correct (``is_saturated``: every one that answered, or all but
    one of four or more): they can't show what effort or a vendor buys."""

    checked: int  # questions with at least two vendors' lowest tier scored or failed at the vendor
    saturated: int
    share: float | None
    prompt_ids: list[str]


class Spread(Record):
    """Best minus worst vendor per question, each at its best tier, averaged (0-1)."""

    n: int
    mean: float
    best_config_hashes: dict[str, list[str]] = {}  # revisions attaining a vendor maximum on a counted question


class GapMargin(Record):
    """How far a measured gap between two vendors may be off, each at its lowest tier: half the 95% range of the mean
    difference per question. It says what the questions can show, never who leads."""

    pairs: int  # vendor pairs with at least two questions both scored
    questions: int  # shared by the middle pair
    margin: float  # the middle pair's (0-1)


class NoiseBaseline(Record):
    """How much spread judge noise alone gives: one judging's noise from a repeat pass, drawn for ``providers``
    vendors on a question, against the spread seen at the lowest tiers."""

    repeat_pairs: int
    per_answer_sd: float
    providers: int
    noise_only_spread: float
    observed_spread: float


class ToolQuality(Record):
    """providers and provider_hashes identify the lowest eligible representatives across the selected prompts."""

    tool: str
    providers: dict[str, list[str]] = {}
    provider_hashes: dict[str, list[str]] = {}
    saturation: Saturation
    gap_margin: GapMargin | None = None
    spread: Spread | None
    friedman: FriedmanResult | None
    noise: NoiseBaseline | None


def is_saturated(marks: Sequence[bool]) -> bool | None:
    """Saturated when every vendor is fully correct (``marks``), or all but one from four vendors up (so one
    noisy verdict doesn't keep an easy question); None (not checked) under two vendors."""
    if len(marks) < 2:
        return None
    misses = sum(not ok for ok in marks)
    return misses <= (1 if len(marks) >= 4 else 0)


def representatives(data: CheckData, prompts: Sequence[Prompt], tool: str) -> dict[str, dict[str, str]]:
    """For each question, the lowest eligible tier per vendor, breaking ties by config name."""
    configs = data.manifest.vendor_configs
    order = (*TIER_ORDER, "base")
    ranked = sorted(
        (h for h, entry in configs.items() if entry.tool == tool and entry.tier in order),
        key=lambda h: (order.index(configs[h].tier), configs[h].name, h),
    )
    tier_hint = data.manifest.tier_hint_asked()
    result = {}
    for prompt in prompts:
        by_vendor: dict[str, str] = {}
        for h in ranked:
            entry = configs[h]
            if at_its_tier(prompt, entry.name, tier_hint):
                by_vendor.setdefault(entry.vendor, h)
        result[prompt.id] = by_vendor
    return result


def _mark(data: CheckData, prompt_id: str, config_hash: str) -> bool | None:
    """Whether a config got a question fully correct: False for a vendor_error, None with nothing to go by yet."""
    response = data.finals.get((prompt_id, config_hash))
    if response is not None and response.status == "vendor_error":
        return False
    verdict = data.scored(response)
    return None if verdict is None else fully_correct(verdict)


def _saturation(data: CheckData, prompts: Sequence[Prompt], lowest: Mapping[str, Mapping[str, str]]) -> Saturation:
    results = {
        prompt.id: is_saturated(
            [mark for h in lowest[prompt.id].values() if (mark := _mark(data, prompt.id, h)) is not None]
        )
        for prompt in prompts
    }
    checked = sum(result is not None for result in results.values())
    saturated = [prompt_id for prompt_id, result in results.items() if result]
    share = round(len(saturated) / checked, 6) if checked else None
    return Saturation(checked=checked, saturated=len(saturated), share=share, prompt_ids=saturated)


def _headline(data: CheckData, prompt_id: str, config_hash: str) -> float | None:
    response = data.finals.get((prompt_id, config_hash))
    return None if response is None else headline_quality(response, data.verdicts)


def _spread(data: CheckData, prompts: Sequence[Prompt], tool: str) -> Spread | None:
    configs = {h: entry for h, entry in data.manifest.vendor_configs.items() if entry.tool == tool}
    contributing: dict[str, set[str]] = {}
    spreads = []
    for prompt in prompts:
        scores = {h: value for h in configs if (value := _headline(data, prompt.id, h)) is not None}
        best: dict[str, float] = {}
        for h, score in scores.items():
            vendor = configs[h].vendor
            best[vendor] = max(best.get(vendor, score), score)
        if len(best) < 2:
            continue
        spreads.append(max(best.values()) - min(best.values()))
        for h, score in scores.items():
            vendor = configs[h].vendor
            if score == best[vendor]:
                contributing.setdefault(vendor, set()).add(h)
    if not spreads:
        return None
    return Spread(
        n=len(spreads),
        mean=round(statistics.fmean(spreads), 6),
        best_config_hashes={
            v: sorted(hashes, key=lambda h: (configs[h].name, h)) for v, hashes in sorted(contributing.items())
        },
    )


def provider_table(
    data: CheckData, prompts: Sequence[Prompt], lowest: Mapping[str, Mapping[str, str]]
) -> dict[str, dict[str, float]]:
    """question -> vendor -> its lowest tier's headline quality, for the questions with any."""
    table: dict[str, dict[str, float]] = {}
    for prompt in prompts:
        row = {v: q for v, h in lowest[prompt.id].items() if (q := _headline(data, prompt.id, h)) is not None}
        if row:
            table[prompt.id] = row
    return table


def _gap_margin(table: Mapping[str, Mapping[str, float]]) -> GapMargin | None:
    vendors = sorted({vendor for row in table.values() for vendor in row})
    margins = []
    for a, b in itertools.combinations(vendors, 2):
        gaps = [row[a] - row[b] for row in table.values() if a in row and b in row]
        if len(gaps) >= 2:
            margins.append((Z * statistics.stdev(gaps) / len(gaps) ** 0.5, len(gaps)))
    if not margins:
        return None
    margin, questions = sorted(margins)[len(margins) // 2]
    return GapMargin(pairs=len(margins), questions=questions, margin=round(margin, 6))


def _friedman(table: Mapping[str, Mapping[str, float]]) -> FriedmanResult | None:
    providers = {vendor for row in table.values() for vendor in row}
    full = sum(all(vendor in row for vendor in providers) for row in table.values())
    if len(providers) < FRIEDMAN_MIN_PROVIDERS or full < FRIEDMAN_MIN_QUESTIONS:
        return None
    return friedman(table)


def _repeat_diffs(data: CheckData, prompt_ids: Collection[str]) -> list[float]:
    """Repeat minus first quality, once per answer to ``prompt_ids`` that both passes scored (its last ok repeat)."""
    repeats = {v.response_id: v for v in data.repeat_verdicts if v.status == "ok" and v.prompt_id in prompt_ids}
    pairs = (
        (response_quality(repeat), response_quality(first))
        for response_id, repeat in repeats.items()
        if (first := data.verdicts.get(response_id)) is not None
    )
    return [a - b for a, b in pairs if a is not None and b is not None]


def noise_baseline(
    data: CheckData, table: Mapping[str, Mapping[str, float]], prompt_ids: Collection[str], *, seed: int = 0
) -> NoiseBaseline | None:
    """From a repeat judging pass of the questions ``prompt_ids``: the SD of one judging (a repeat difference holds
    two), the mean max-min of that noise drawn for k vendors, and the observed mean spread over ``table``'s
    questions with all k. None under NOISE_MIN_PAIRS repeat pairs or two vendors."""
    diffs = _repeat_diffs(data, prompt_ids)
    k = max((len(row) for row in table.values()), default=0)
    if len(diffs) < NOISE_MIN_PAIRS or k < 2:
        return None
    sd = statistics.pstdev(diffs) / 2**0.5
    rng = random.Random(seed)
    draws = ([rng.gauss(0, sd) for _ in range(k)] for _ in range(NOISE_DRAWS))
    null = statistics.fmean(max(xs) - min(xs) for xs in draws)
    observed = statistics.fmean(max(row.values()) - min(row.values()) for row in table.values() if len(row) == k)
    return NoiseBaseline(
        repeat_pairs=len(diffs),
        per_answer_sd=round(sd, 6),
        providers=k,
        noise_only_spread=round(null, 6),
        observed_spread=round(observed, 6),
    )


def tool_quality(data: CheckData, prompts: Sequence[Prompt], tool: str, *, seed: int = 0) -> ToolQuality:
    """Every question-quality signal for one tool's prompts."""
    prompts = [prompt for prompt in prompts if prompt.vertical == tool]
    lowest = representatives(data, prompts, tool)
    providers: dict[str, list[str]] = {}
    for row in lowest.values():
        for vendor, h in row.items():
            seen = providers.setdefault(vendor, [])
            if h not in seen:
                seen.append(h)
    table = provider_table(data, prompts, lowest)
    return ToolQuality(
        tool=tool,
        providers={
            v: [data.manifest.vendor_configs[h].name for h in hashes] for v, hashes in sorted(providers.items())
        },
        provider_hashes=dict(sorted(providers.items())),
        saturation=_saturation(data, prompts, lowest),
        gap_margin=_gap_margin(table),
        spread=_spread(data, prompts, tool),
        friedman=_friedman(table),
        noise=noise_baseline(data, table, {prompt.id for prompt in prompts}, seed=seed),
    )
