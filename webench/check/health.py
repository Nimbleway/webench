"""Is each config's data good: how many of its calls answered, and how many of those the judge scored."""

import statistics
from collections import Counter
from collections.abc import Iterable, Sequence

from webench.check.data import CheckData
from webench.models import Prompt, Record
from webench.rules import fully_correct, response_quality
from webench.runner.plan import at_its_tier


class ConfigHealth(Record):
    """One vendor config's calls over the checked prompts. A score is the board's quality, 0-1. Shares and means are
    rounded to 6 decimals, so a figure shown to one decimal is never rounded twice; a gate compares the counts."""

    vendor_config: str
    vendor_config_hash: str
    vendor: str
    tool: str
    tier: str
    not_asked: int  # no response at all yet (a --limit run, or one in progress)
    pending: int
    answered: int  # ok
    vendor_error: int
    our_error: int
    judged: int  # ok, with a counted verdict that scored something
    judge_errors: int  # ok, unscored, and the judge's last word on it was a failure
    unjudged: int  # ok and not judged, judge errors included
    answered_share: float | None  # answered / settled calls; None with none settled
    judged_share: float | None  # judged / answered; None with no answer
    mean_score: float | None
    fully_correct_share: float | None

    @property
    def failed(self) -> int:
        return self.vendor_error + self.our_error

    @property
    def settled(self) -> int:
        return self.answered + self.failed

    @property
    def owed(self) -> int:
        """Every call the config has to make over the checked prompts, made or not."""
        return self.settled + self.pending + self.not_asked


def config_labels(rows: Sequence[ConfigHealth]) -> dict[str, str]:
    """Use the manifest name alone unless it identifies multiple revisions in this run."""
    counts = Counter(row.vendor_config for row in rows)
    return {
        row.vendor_config_hash: (
            f"{row.vendor_config} [{row.vendor_config_hash}]" if counts[row.vendor_config] > 1 else row.vendor_config
        )
        for row in rows
    }


def _share(part: int, whole: int) -> float | None:
    return round(part / whole, 6) if whole else None


def config_health(data: CheckData, prompts: Iterable[Prompt], config_hash: str) -> ConfigHealth:
    """``config_hash``'s health over the ``prompts`` it is asked: its tool's, and with a tier-hint table, its
    tier's (as the planner and the summary count them)."""
    entry = data.manifest.vendor_configs[config_hash]
    tier_hint = data.manifest.tier_hint_asked()
    prompts = [p for p in prompts if p.vertical == entry.tool and at_its_tier(p, entry.name, tier_hint)]
    counts = dict.fromkeys(("not_asked", "pending", "ok", "vendor_error", "our_error", "judge_errors"), 0)
    scores: list[float] = []
    full: list[bool] = []
    for prompt in prompts:
        response = data.finals.get((prompt.id, config_hash))
        status = "not_asked" if response is None else response.status
        counts[status] += 1
        if response is None or status != "ok":
            continue
        if (verdict := data.scored(response)) is not None:
            scores.append(response_quality(verdict) or 0.0)
            full.append(fully_correct(verdict))
        elif response.response_id in data.judge_failed:
            counts["judge_errors"] += 1
    answered, failed = counts["ok"], counts["vendor_error"] + counts["our_error"]
    return ConfigHealth(
        vendor_config=entry.name,
        vendor_config_hash=config_hash,
        vendor=entry.vendor,
        tool=entry.tool,
        tier=entry.tier,
        not_asked=counts["not_asked"],
        pending=counts["pending"],
        answered=answered,
        vendor_error=counts["vendor_error"],
        our_error=counts["our_error"],
        judged=len(scores),
        judge_errors=counts["judge_errors"],
        unjudged=answered - len(scores),
        answered_share=_share(answered, answered + failed),
        judged_share=_share(len(scores), answered),
        mean_score=round(statistics.fmean(scores), 6) if scores else None,
        fully_correct_share=_share(sum(full), len(full)),
    )
