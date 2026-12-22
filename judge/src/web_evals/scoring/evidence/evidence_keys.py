"""Evidence is content-addressed (version + question + answer + schema): an answer's key is what a caller that caches
evidence keys it by, and its question's key picks the answer's evidence provider. Both rules are frozen: changing how
a key is built moves every answer to other evidence."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Sequence
from typing import Any


def _key(*parts: Any) -> str:
    blob = json.dumps(list(parts), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


def evidence_key(version: str, question: str, answer: str, output_schema: Any) -> str:
    """The key of an answer's evidence under ``version`` (``Evidence.key``)."""
    return _key(version, question, answer, output_schema)


def question_key(version: str, question: str, output_schema: Any) -> str:
    """The key of a question (with its schema) under a version: every answer to it gets the same evidence provider."""
    return _key(version, question, output_schema)


def evidence_provider(providers: Sequence[str], key: str, exclude: Collection[str] = ()) -> str:
    """One of ``providers`` (the version's ``evidence.search_providers``) per question, from its ``question_key``:
    uniform, stable across re-runs, and the same for every answer to it, so a head-to-head comparison of two agents
    never mixes in which search index each one got.

    ``exclude`` are providers that must not check the answer: when the pick lands on one, the pick is made the same
    way among the rest, so a question whose pick isn't excluded keeps it. With none left, the pick stands.
    """
    pick = providers[int(key[:8], 16) % len(providers)]
    rest = [p for p in providers if p not in exclude]
    if pick not in exclude or not rest:
        return pick
    return rest[int(key[:8], 16) % len(rest)]
