"""Statistical tiers: which vendor configs the board can't tell apart.

Tier 1 is the quality leader and every config it doesn't beat, paired by prompt; the rest are tiered again the same
way from their own leader. The leader beats a config when the 95% bootstrap interval of its lead is above 0: p < 0.05
two-sided, so 0.025 for the lead alone. Order inside a tier is not a rank.
"""

from collections.abc import Mapping, Sequence

from webench.stats import paired_bootstrap

TIERS_NOTE = (
    "Tier 1 is the quality leader and every config it doesn't beat, paired by prompt (it beats one when the 95% "
    "bootstrap interval of its lead is above 0); each later tier is the same from its own leader. Order inside a tier "
    "is not a rank."
)


def leader_ahead(leader: Mapping[str, float], other: Mapping[str, float], *, seed: int, resamples: int = 2000) -> bool:
    """The leader beats ``other``: the lower end of the 95% bootstrap interval of the mean per-prompt gap (leader minus
    other) is above 0. Only a lead counts; trailing is never ahead. Fewer than 2 shared prompts is never ahead: one gap
    can't be told from noise."""
    if len(leader.keys() & other.keys()) < 2:
        return False
    return paired_bootstrap(leader, other, seed=seed, resamples=resamples).ci95[0] > 0


def assign_tiers(
    ranked: Sequence[str], per_prompt: Mapping[str, Mapping[str, float]], *, seed: int, resamples: int = 2000
) -> dict[str, int]:
    """Config -> tier, for configs ``ranked`` best first; ``per_prompt`` is each one's prompt id -> quality."""
    tiers: dict[str, int] = {}
    left = list(ranked)
    tier = 0
    while left:
        tier += 1
        leader, *others = left
        tied = [
            config
            for config in others
            if not leader_ahead(per_prompt[leader], per_prompt[config], seed=seed, resamples=resamples)
        ]
        tiers.update(dict.fromkeys([leader, *tied], tier))
        left = [config for config in left if config not in tiers]
    return tiers
