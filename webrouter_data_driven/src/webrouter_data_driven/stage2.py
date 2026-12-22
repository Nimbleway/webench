"""The search-or-research model: when the tool table ranks search or research first, which of the two runs.

A logistic model over the request's text: word and word-pair TF-IDF weights, plus one-hot weights of the features in
:mod:`.stage2_features`, scoring the chance that the request needs research. Above the release's threshold,
research runs; at or below it, search. It is computed here from the release's weights, with no model call.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import Any

from webrouter_data_driven.constants import (
    DATA_DRIVEN_MANIFEST_FILE,
    MSG_DATA_DRIVEN_STAGE2,
    MSG_DATA_DRIVEN_STAGE2_SHAPE,
    MSG_DATA_DRIVEN_UNREADABLE,
)
from webrouter_data_driven.errors import ReleaseError
from webrouter_data_driven.stage2_features import STAGE2_FEATURES, featurize_stage2
from webrouter_data_driven.stage2_patterns import TOKEN_RE
from webrouter_data_driven.table import read_release

STAGE2_ENTRY = "stage2"
"""The manifest's entry naming the model's file."""


def words_and_pairs(text: str) -> list[str]:
    """The terms the model weighs in ``text``: its lowercased words in order, then each adjacent pair as ``word word``.

    A term repeats as often as it occurs. A builder training the model imports this to split text as routing does.
    """
    words = TOKEN_RE.findall(text.lower())
    return words + [f"{one} {two}" for one, two in pairwise(words)]


@dataclass(frozen=True)
class Stage2:
    """One release's search-or-research model."""

    features: tuple[str, ...]
    intercept: float
    onehot: Mapping[str, float]
    """``feature=value`` to its weight; a value training never saw adds nothing."""
    terms: Mapping[str, Sequence[float]]
    """A word or ``word word`` pair to its inverse document frequency and its weight."""
    threshold: float

    def p_research(self, text: str) -> float:
        """The chance, from 0 to 1, that ``text`` needs research rather than search."""
        z = self.intercept
        for name, value in featurize_stage2(text, self.features).items():
            z += self.onehot.get(f"{name}={value}", 0.0)
        grams = Counter(words_and_pairs(text))
        weights = {
            gram: (1.0 + math.log(count)) * self.terms[gram][0] for gram, count in grams.items() if gram in self.terms
        }
        norm = math.sqrt(sum(weight * weight for weight in weights.values()))
        if norm:
            z += sum(weight / norm * self.terms[gram][1] for gram, weight in weights.items())
        return 1.0 / (1.0 + math.exp(-z))

    def research(self, text: str) -> bool:
        """Whether ``text`` should run research rather than search."""
        return self.p_research(text) > self.threshold


def _number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)  # type: ignore[arg-type]


def checked_stage2(data: Mapping[str, Any]) -> Stage2:
    """Validate a model before using it, including an importer checking a staged release."""
    features, onehot, terms = data.get("features"), data.get("onehot"), data.get("terms")
    usable = (
        isinstance(features, list)
        and all(isinstance(name, str) and name in STAGE2_FEATURES for name in features)
        and isinstance(onehot, dict)
        and all(_number(weight) for weight in onehot.values())
        and isinstance(terms, dict)
        and all(isinstance(pair, list) and len(pair) == 2 and all(map(_number, pair)) for pair in terms.values())
        and _number(data.get("intercept"))
        and _number(data.get("threshold"))
    )
    if not usable:
        raise ReleaseError(MSG_DATA_DRIVEN_STAGE2.format(why=MSG_DATA_DRIVEN_STAGE2_SHAPE))
    return Stage2(tuple(features), float(data["intercept"]), onehot, terms, float(data["threshold"]))  # type: ignore[arg-type]


@lru_cache(maxsize=1)
def shipped_stage2() -> Stage2 | None:
    """The model of the release this package ships, checked once; ``None`` when the release names none."""
    try:
        named = read_release(DATA_DRIVEN_MANIFEST_FILE).get(STAGE2_ENTRY)
        if named is None:
            return None
        return checked_stage2(read_release(named["file"], sha256=named["sha256"], message=MSG_DATA_DRIVEN_STAGE2))
    except ReleaseError:  # already says what is wrong
        raise
    except (KeyError, TypeError, AttributeError, ValueError, OSError) as exc:
        why = MSG_DATA_DRIVEN_UNREADABLE.format(error=type(exc).__name__)
        raise ReleaseError(MSG_DATA_DRIVEN_STAGE2.format(why=why)) from exc
