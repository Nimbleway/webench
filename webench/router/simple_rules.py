"""Rules a customer could write down, as rivals to a candidate's routers in ``webench router e2e``.

Always-search and a random split are weak rivals: a router can beat both and still pick no better than "over 15 words:
research". Each rule of ``[router_e2e.rules]`` is scored like a router, and every router is set against every rule:

- ``quality``: the router's quality minus the rule's. More research can win this on its own, at a price.
- ``gain``: what the router's picks add beyond its research share, minus what the rule's add beyond its own. A policy's
  gain is its quality less a random split's at the same share. This is the one that says whether the picks are better.
"""

import random
import statistics
from collections.abc import Mapping, Sequence

from webench.release import SimpleRule
from webench.router.e2e_models import Pair, RuleComparison, Side
from webench.stats import PairedDiff, paired_bootstrap

RULE_PREFIX = "rule:"
"""Before a rule's name wherever policies are named, so no rule can be taken for a router."""


def rule_picks(rules: Mapping[str, SimpleRule], pairs: Sequence[Pair]) -> dict[str, dict[str, Side]]:
    """Each rule's side per question, by prompt id."""
    return {
        f"{RULE_PREFIX}{name}": {p.prompt_id: "research" if rule.wants_research(p.query) else "search" for p in pairs}
        for name, rule in rules.items()
    }


def compare_with_rules(
    pairs: Sequence[Pair],
    routers: Mapping[str, Mapping[str, Side]],
    rules: Mapping[str, Mapping[str, Side]],
    *,
    seed: int,
    resamples: int,
) -> tuple[RuleComparison, ...]:
    """Every router against every rule, on the same questions."""
    return tuple(
        RuleComparison(
            router=router,
            rule=rule,
            picks_that_differ=sum(routed[p.prompt_id] != ruled[p.prompt_id] for p in pairs),
            quality=paired_bootstrap(
                {p.prompt_id: p.answer(routed[p.prompt_id]).quality for p in pairs},
                {p.prompt_id: p.answer(ruled[p.prompt_id]).quality for p in pairs},
                seed=seed,
                resamples=resamples,
            ),
            gain=_gain_difference(pairs, routed, ruled, seed=seed, resamples=resamples),
        )
        for router, routed in routers.items()
        for rule, ruled in rules.items()
    )


def _gain_difference(
    pairs: Sequence[Pair], routed: Mapping[str, Side], ruled: Mapping[str, Side], *, seed: int, resamples: int
) -> PairedDiff:
    """With research's lead per question, a policy's gain is the covariance of its research picks with that lead, so
    two policies' gains differ by the covariance of where their picks differ with it."""
    n = len(pairs)
    differ = [(routed[p.prompt_id] == "research") - (ruled[p.prompt_id] == "research") for p in pairs]
    leads = [p.research.quality - p.search.quality for p in pairs]
    rows = list(zip(differ, leads, strict=True))
    rng = random.Random(seed)
    drawn = sorted(_covariance(rng.choices(rows, k=n)) for _ in range(resamples))
    ci95 = (drawn[int(0.025 * resamples)], drawn[max(0, int(0.975 * resamples) - 1)])
    return PairedDiff(
        n=n,
        mean_diff=_covariance(rows),
        ci95=ci95,
        significant=n > 1 and (ci95[0] > 0 or ci95[1] < 0),
        seed=seed,
        resamples=resamples,
    )


def _covariance(rows: Sequence[tuple[int, float]]) -> float:
    return statistics.fmean(d * lead for d, lead in rows) - statistics.fmean(d for d, _ in rows) * statistics.fmean(
        lead for _, lead in rows
    )


def beats_every_rule(comparisons: Sequence[RuleComparison], router: str) -> bool:
    """Whether the router's picks gain more than each rule's, every interval wholly above 0. No correction for several
    rules is needed: it has to beat all of them, not one."""
    gains = [c.gain for c in comparisons if c.router == router]
    return bool(gains) and all(gain.significant and gain.mean_diff > 0 for gain in gains)
