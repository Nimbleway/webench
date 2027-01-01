"""Pick user requests worth spending question-generation money on."""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from question_generation.modes import CATEGORIES, TOOLS
from question_generation.records import Json
from question_generation.selection import read_jsonl

PRIVATE_HINTS = {
    "my",
    "me",
    "mine",
    "wife",
    "husband",
    "kid",
    "kids",
    "doctor",
    "lawyer",
    "account",
    "password",
    "email",
    "phone",
}
SUBJECTIVE_HINTS = {"best", "recommend", "should i", "worth it", "opinion", "write", "draft", "summarize"}
WEB_HINTS = {
    "current",
    "latest",
    "today",
    "this week",
    "2026",
    "price",
    "cost",
    "deadline",
    "version",
    "release",
    "compare",
    "list",
    "table",
    "near",
    "in ",
    "from ",
    "requirements",
}
STRUCTURE_HINTS = {"compare", "versus", " vs ", "list", "table", "rank", "deadline", "requirements", "price"}
SEPARATION_HINTS = {
    "local",
    "county",
    "city",
    "official",
    "registry",
    "filing",
    "release notes",
    "docs",
    "pricing",
    "permit",
    "policy",
}
EFFORT_TIER_HINTS = {
    "compare",
    "rank",
    "table",
    "requirements",
    "deadline",
    "filing",
    "release notes",
    "pricing",
    "across",
    "multiple",
    "sources",
    "changes",
}
PROFILES = ("balanced", "strict", "separation")
type Profile = Literal["balanced", "strict", "separation"]


@dataclass(frozen=True)
class ScoredRequest:
    """A request with its no-call quality estimate."""

    row: Json
    score: int
    keepable: bool
    reasons: tuple[str, ...]


class InvalidRequest(ValueError):
    """A request row cannot be used."""


def words(text: str) -> list[str]:
    """Lower-case word tokens."""

    return re.findall(r"[a-z0-9]+", text.casefold())


def has_phrase(text: str, phrases: set[str]) -> bool:
    """Whether any phrase appears as words or a substring."""

    low = f" {text.casefold()} "
    bag = set(words(text))
    return any((hint in low if " " in hint else hint in bag) for hint in phrases)


def validate(row: Json, path: Path, line: int) -> Json:
    """A request row with the fields the task generator needs."""

    missing = [key for key in ("id", "query", "tool", "category") if not isinstance(row.get(key), str) or not row[key]]
    if missing:
        raise InvalidRequest(f"{path}:{line}: needs {missing} as text")
    if row["tool"] not in TOOLS or row["category"] not in CATEGORIES:
        raise InvalidRequest(f"{path}:{line}: tool {row['tool']!r} or category {row['category']!r} is not known")
    return row


def load(path: Path) -> list[Json]:
    """Requests from JSON Lines, checked."""

    rows = [validate(row, path, n) for n, row in enumerate(read_jsonl(path), 1)]
    if len({row["id"] for row in rows}) < len(rows):
        raise InvalidRequest(f"{path}: two requests have the same id")
    return rows


def profile_settings(profile: Profile) -> tuple[int, int]:
    """(keep threshold, separation boost) for the selection idea being tested."""

    return {"balanced": (55, 0), "strict": (70, 5), "separation": (60, 15)}[profile]


def positive_rules(row: Json, query: str, tokens: list[str], separation_boost: int) -> list[tuple[bool, int, str]]:
    """Scoring rules for requests worth spending generation money on."""

    return [
        (5 <= len(tokens) <= 28, 10, "natural_length"),
        (has_phrase(query, WEB_HINTS), 15, "needs_web"),
        (has_phrase(query, STRUCTURE_HINTS), 15, "structured_answer"),
        (has_phrase(query, SEPARATION_HINTS), 15 + separation_boost, "less_indexed_or_primary_source"),
        (row["tool"] == "research" and len(tokens) >= 12, 10, "research_sized"),
        (
            row["category"] in {"shopping", "gov/legal", "coding/developer", "location/geo", "companies"},
            10 + separation_boost,
            "separating_category",
        ),
        (row["tool"] == "research" and has_phrase(query, EFFORT_TIER_HINTS), 10, "likely_effort_tier_separation"),
    ]


def penalty_rules(profile: Profile, query: str, tokens: list[str]) -> list[tuple[bool, int, str]]:
    """Scoring penalties for requests that are weak benchmark seeds."""

    return [
        (
            profile == "strict" and not has_phrase(query, WEB_HINTS | STRUCTURE_HINTS),
            -20,
            "not_obviously_live_or_structured",
        ),
        (has_phrase(query, PRIVATE_HINTS), -35, "private_or_personal"),
        (has_phrase(query, SUBJECTIVE_HINTS), -20, "subjective_or_generation"),
        (len(tokens) < 3, -25, "too_short"),
        (len(tokens) > 45, -15, "too_long"),
    ]


def score(row: Json, profile: Profile = "balanced") -> ScoredRequest:
    """Heuristic score: realistic web need, likely checkable, likely to separate providers and effort tiers."""

    query = row["query"]
    tokens = words(query)
    points = 35
    threshold, separation_boost = profile_settings(profile)
    rules = [*positive_rules(row, query, tokens, separation_boost), *penalty_rules(profile, query, tokens)]
    applied = [rule for rule in rules if rule[0]]
    points += sum(value for _, value, _ in applied)
    reasons = [reason for _, _, reason in applied]
    final = max(0, min(100, points))
    return ScoredRequest(
        row=row,
        score=final,
        keepable=final >= threshold and "private_or_personal" not in reasons,
        reasons=tuple(reasons),
    )


def request_hash(row: Json) -> str:
    """A stable private identifier for reports."""

    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:12]


def choose(scored: list[ScoredRequest], *, limit: int, per_tool: int | None, seed: int) -> list[ScoredRequest]:
    """Draw from high-scoring requests while spreading tools and categories."""

    pools: dict[tuple[str, str], list[ScoredRequest]] = defaultdict(list)
    rng = random.Random(seed)
    for item in scored:
        if item.keepable:
            pools[(item.row["tool"], item.row["category"])].append(item)
    for rows in pools.values():
        rng.shuffle(rows)
        rows.sort(key=lambda r: r.score, reverse=True)
    chosen: list[ScoredRequest] = []
    by_tool: Counter[str] = Counter()
    while len(chosen) < limit:
        progressed = False
        for key in sorted(pools, key=lambda k: (by_tool[k[0]], k[0], k[1])):
            if len(chosen) >= limit:
                break
            if per_tool is not None and by_tool[key[0]] >= per_tool:
                continue
            if pools[key]:
                item = pools[key].pop(0)
                chosen.append(item)
                by_tool[item.row["tool"]] += 1
                progressed = True
        if not progressed:
            break
    return chosen


def report(all_scored: list[ScoredRequest], chosen: list[ScoredRequest], profile: Profile = "balanced") -> Json:
    """Private-safe summary: no request text."""

    return {
        "profile": profile,
        "input": len(all_scored),
        "keepable": sum(r.keepable for r in all_scored),
        "chosen": len(chosen),
        "chosen_by_tool": dict(Counter(r.row["tool"] for r in chosen)),
        "chosen_by_category": dict(Counter(r.row["category"] for r in chosen)),
        "dropped_reasons": dict(Counter(reason for r in all_scored if not r.keepable for reason in r.reasons)),
        "chosen_scores": [
            {"id": r.row["id"], "private_hash": request_hash(r.row), "score": r.score, "reasons": list(r.reasons)}
            for r in chosen
        ],
    }
