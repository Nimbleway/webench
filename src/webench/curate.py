"""Curating the top N prompts from a screening run.

A screening run answers and scores the suite's ``test`` prompts at each vendor's lowest and highest tier. The prompts
where tiers differ most become the curated set, pinned as an ids file; a fresh reporting run on that file is what the
board shows, so the screening numbers never reach it.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from webench.compare import ladders
from webench.hashing import sha256_hex
from webench.models import ManifestVendorConfig, Prompt, Response, Verdict, Vertical
from webench.rules import Key, headline_quality, select_prompts, settled_response


def tier_spread(
    prompts: Sequence[Prompt],
    finals: Mapping[Key, Response],
    verdicts: Mapping[str, Verdict],
    configs: Mapping[str, ManifestVendorConfig],
) -> dict[str, float]:
    """Per ``test`` prompt: the highest tier's quality minus the lowest's, averaged over vendors that have both.

    ``configs`` is run.json's ``vendor_configs``. A ``vendor_error`` counts as 0 and an unscored response is left out;
    a prompt with no such vendor is left out. The ends of a vendor's ladder (``compare.ladders``) are the lowest and
    highest tiers it was run at on that prompt.
    """
    vendor_ladders = ladders(configs)
    spread: dict[str, float] = {}
    for prompt in select_prompts(prompts, split="test"):
        diffs = [
            diff
            for ladder in vendor_ladders
            if (diff := _end_to_end(_answered(prompt.id, ladder, finals), configs, verdicts)) is not None
        ]
        if diffs:
            spread[prompt.id] = sum(diffs) / len(diffs)
    return spread


def _answered(prompt_id: str, ladder: Sequence[str], finals: Mapping[Key, Response]) -> list[Response]:
    """The ladder's settled responses to the prompt, lowest tier first."""
    return [
        response for config_hash in ladder if (response := settled_response(finals, prompt_id, config_hash)) is not None
    ]


def _end_to_end(
    ladder: Sequence[Response], configs: Mapping[str, ManifestVendorConfig], verdicts: Mapping[str, Verdict]
) -> float | None:
    """The highest tier's quality minus the lowest's; None when the ends share a tier or either is unscored."""
    if not ladder:
        return None
    lowest, highest = ladder[0], ladder[-1]
    if configs[lowest.vendor_config_hash].tier == configs[highest.vendor_config_hash].tier:
        return None
    low, high = headline_quality(lowest, verdicts), headline_quality(highest, verdicts)
    return None if low is None or high is None else high - low


def top_n(spread: Mapping[str, float], count: int) -> list[str]:
    """The ``n`` prompt ids with the largest spread, ties broken by prompt id; all of them when there are fewer."""
    return sorted(spread, key=lambda prompt_id: (-spread[prompt_id], prompt_id))[:count]


def write_ids(path: Path, tool: Vertical, prompt_ids: Sequence[str]) -> str:
    """Write a ``tool,id`` CSV (with that header) and return its sha256, for the suite to pin: the ids file format a
    suite's ``ids`` and ``--ids`` read."""
    rows = ["tool,id", *(f"{tool},{prompt_id}" for prompt_id in prompt_ids)]
    data = "".join(f"{row}\n" for row in rows).encode("utf-8")
    path.write_bytes(data)
    return sha256_hex(data)
