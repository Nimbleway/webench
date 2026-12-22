"""The tests behind `webench check`, in the standard library: an exact sign test, the chi-square tail and the
Friedman test."""

import math
from collections import Counter
from collections.abc import Mapping
from fractions import Fraction

from webench.models import Record


def sign_test_p(wins: int, losses: int) -> float:
    """Two-sided exact sign test: the chance of a split at least this uneven when each non-tied pair is a fair coin.
    Ties are left out before calling; 1.0 with no pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, float(Fraction(2 * tail, 2**n)))


def chi2_sf(x: float, df: int) -> float:
    """P(X >= x) for a chi-square variable with ``df`` degrees of freedom, in closed form (integer df)."""
    if df < 1:
        raise ValueError(f"df must be at least 1, got {df}")
    if x <= 0:
        return 1.0
    half = x / 2
    if df % 2 == 0:
        term, total = 1.0, 1.0
        for i in range(1, df // 2):
            term *= half / i
            total += term
        return min(1.0, math.exp(-half) * total)
    term = math.sqrt(half) / math.gamma(1.5)
    total = term if df > 1 else 0.0
    for i in range(2, (df + 1) // 2):
        term *= half / (i - 0.5)
        total += term
    return min(1.0, math.erfc(math.sqrt(half)) + math.exp(-half) * total)


class FriedmanResult(Record):
    """Do providers differ question by question? Ranks within each question (ties averaged; 1 is the lowest score),
    over the questions every provider has."""

    n: int
    providers: list[str]
    mean_rank: dict[str, float]
    statistic: float
    p: float


def _ranks(row: Mapping[str, float], providers: list[str]) -> dict[str, float]:
    values = sorted(row[provider] for provider in providers)
    out = {}
    for provider in providers:
        first = values.index(row[provider])
        last = len(values) - 1 - values[::-1].index(row[provider])
        out[provider] = (first + last) / 2 + 1
    return out


def friedman(table: Mapping[str, Mapping[str, float]]) -> FriedmanResult:
    """The Friedman statistic, corrected for ties (scores tie often: a vendor_error is 0), and its chi-square p with
    k - 1 df over ``table`` (question -> provider -> score). Rows missing a provider are left out; 0 (p 1) when every
    row is one tie. ValueError under two providers or with no full row."""
    providers = sorted({provider for row in table.values() for provider in row})
    if len(providers) < 2:
        raise ValueError(f"friedman needs at least two providers, got {providers}")
    rows = [row for row in table.values() if all(provider in row for provider in providers)]
    if not rows:
        raise ValueError("friedman needs at least one question that every provider has")
    totals = dict.fromkeys(providers, 0.0)
    for row in rows:
        for provider, rank in _ranks(row, providers).items():
            totals[provider] += rank
    n, k = len(rows), len(providers)
    uncorrected = 12 / (n * k * (k + 1)) * sum(total * total for total in totals.values()) - 3 * n * (k + 1)
    tied = sum(t**3 - t for row in rows for t in Counter(row[provider] for provider in providers).values())
    correction = 1 - tied / (n * k * (k * k - 1))
    statistic = uncorrected / correction if correction > 0 else 0.0
    return FriedmanResult(
        n=n,
        providers=providers,
        mean_rank={provider: round(totals[provider] / n, 4) for provider in providers},
        statistic=statistic,
        p=chi2_sf(statistic, k - 1),
    )
