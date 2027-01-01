"""Step 5: per-category quotas, dedupe against each other and V1, and the kept records."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

from question_generation.checking import OTHER
from question_generation.modes import (
    CATEGORIES,
    E2E_CATS,
    P1_RESEARCH,
    P1_SEARCH,
    RESEARCH_DEEP_CATS,
    ROUND1_CATS,
    SEARCH_DEEP_CATS,
    SEARCH_E2E_CATS,
    TOOLS,
    V21_CATS,
)
from question_generation.records import Candidate, Cell, Json
from question_generation.writing import STYLES, WRITERS, Exemplars

DUP_JACCARD = 0.5
"""Word-trigram Jaccard similarity at or above which two questions count as duplicates."""
PASSED = ("kept", "over_quota", "dedupe")
"""Stages a candidate reaches only after passing every check."""
EXEMPLAR_FILES = ("train.jsonl", "test.jsonl")

type Trigrams = set[tuple[str, ...]]


def norm(q: str) -> str:
    """Lowercase words separated by single spaces, punctuation dropped."""
    return re.sub(r"\W+", " ", q.lower()).strip()


def trigrams(q: str) -> Trigrams:
    """The question's word trigrams (one shorter tuple when it has under three words)."""
    w = norm(q).split()
    return {tuple(w[i : i + 3]) for i in range(max(len(w) - 2, 1))}


def jaccard(a: Trigrams, b: Trigrams) -> float:
    """Overlap over union; 0 when either side is empty."""
    return len(a & b) / len(a | b) if a and b else 0.0


def read_jsonl(path: Path) -> list[Json]:
    """Every row of a JSON Lines file."""
    with path.open() as f:
        return [json.loads(line) for line in f]


def v1_queries(v1_dir: Path) -> list[Trigrams]:
    """Trigrams of every V1 query in the folder's JSON Lines files."""
    return [trigrams(r["query"]) for f in v1_dir.glob("*.jsonl") for r in read_jsonl(f) if r.get("query")]


def exemplars(v1_dir: Path) -> Exemplars:
    """V1 train and test queries per benchmark source whose style the writer can be asked to follow."""
    by: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
    for name in EXEMPLAR_FILES:
        for r in read_jsonl(v1_dir / name):
            if r.get("source") in STYLES.get(r.get("vertical") or "", {}):
                by[r["source"]].append((r["id"], r["query"]))
    return by


def grid(tools: tuple[str, ...], cats: list[str], n: int) -> dict[Cell, int]:
    """The same target for every (tool, category)."""
    return {(t, c): n for t in tools for c in cats}


def pilot_targets() -> dict[Cell, int]:
    """The pilot: more questions in the priority-1 categories."""
    search = {("search", c): 18 if c in P1_SEARCH else 10 for c in CATEGORIES}
    return search | {("research", c): 11 if c in P1_RESEARCH else 6 for c in CATEGORIES}


TARGETS: dict[str, Callable[[], dict[Cell, int]]] = {
    "smoke": lambda: grid(TOOLS, CATEGORIES, 1),
    "pilot": pilot_targets,
    "round1": lambda: grid(TOOLS, ROUND1_CATS, 2),
    # effort design on every category, enough rows for ~50 paired questions per vendor
    "round2": lambda: grid(TOOLS, CATEGORIES, 4),
    # dress rehearsal: every category, the long-run mix, ~180 kept
    "round3": lambda: grid(("search",), CATEGORIES, 7) | grid(("research",), CATEGORIES, 5),
    # Research only, 60 kept per category: 200 pick + 400 test after the split
    "research_e2e": lambda: grid(("research",), E2E_CATS, 60),
    # Search only, 60 kept per category: 140 pick + 280 test after the split
    "search_e2e": lambda: grid(("search",), SEARCH_E2E_CATS, 60),
    # small separation-probe batches, 8 kept per category
    "research_v21": lambda: grid(("research",), V21_CATS, 8),
    "research_v22": lambda: grid(("research",), V21_CATS, 8),
    "search_v21": lambda: grid(("search",), SEARCH_E2E_CATS, 8),
    "search_deep": lambda: grid(("search",), SEARCH_DEEP_CATS, 8),
    "research_deep": lambda: grid(("research",), RESEARCH_DEEP_CATS, 8),
}
"""Kept-question target per (tool, category), per mode."""


def row(c: Candidate) -> Json:
    """The kept record: the question and its provenance, with an id hashed from its content. No gold answer."""
    w, e, chk = c["write"], c["event"], c["check"]
    rec = {
        "tool": c["tool"],
        "query": w["query"],
        "category": c["category"],
        "freshness": w.get("freshness", c["freshness"]),
        "difficulty": w.get("difficulty", c["difficulty"]),
        "reference_date": c["reference_date"],
        "source_url": e["url"],
        "event_date": e["event_date"],
        "source_feed": e["feed"],
        "method": c["method"],
        "style_source": c.get("style_source"),
        "style_exemplar_ids": c.get("style_exemplar_ids", []),
        "why_challenging": w.get("why_challenging"),
        "lever": w.get("lever"),
        "recipe": c.get("recipe"),
        "noweb_correct": chk.get("noweb_correct"),
        "writer_model": WRITERS[c["writer_family"]],
        "smart": chk.get("smart"),
        # candidates from runs before modes were recorded carry no round
        "split": c.get("round") or ("round1" if c.get("effort_design") else "pilot"),
    }
    if linked := e.get("linked_urls"):
        rec["linked_urls"] = linked
    rec["id"] = "v2:" + c["tool"] + ":" + hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:12]
    return rec | checked(c)


def checked(c: Candidate) -> Json:
    """What `webench questions ready` asks of a question: who accepted it, when its page was read, and a hash of what
    they accepted. Added after the id, which stays the one the question had without these."""
    accepted = json.dumps([c["write"]["query"], None], ensure_ascii=False)  # None: a kept row holds no answer
    return {
        "checked_by": WRITERS[OTHER[c["writer_family"]]],
        "verdict": "ok",
        "read_on": c["reference_date"],
        "checked_sha256": hashlib.sha256(accepted.encode()).hexdigest(),
    }


def smart(c: Candidate) -> int:
    """The checker's 1-5 rating, 0 when missing."""
    rating: int = c["check"].get("smart") or 0
    return rating


def fill_order(passing: list[Candidate]) -> list[Candidate]:
    """Candidates round-robin across recipe x style within each cell (round 3 compares them), best rated first."""
    rank: dict[str, int] = {}
    seen: Counter[tuple[str, str, str | None, str]] = Counter()
    for c in sorted(passing, key=lambda c: (-smart(c), c["cid"])):
        g = (c["tool"], c["category"], c.get("recipe"), c.get("style_source") or c["method"])
        rank[c["cid"]] = seen[g]
        seen[g] += 1
    return sorted(passing, key=lambda c: (rank[c["cid"]], -smart(c)))


def duplicate_of(tri: Trigrams, kept: list[Trigrams], v1: list[Trigrams]) -> str | None:
    """Why a question is a duplicate (of a kept one, or of a V1 query), or None."""
    if any(jaccard(tri, t) >= DUP_JACCARD for t in kept):
        return "near_duplicate"
    if any(jaccard(tri, t) >= DUP_JACCARD for t in v1):
        return "v1_benchmark_overlap"
    return None


def select(done: list[Candidate], tgt: dict[Cell, int], v1: list[Trigrams]) -> list[Json]:
    """Dedupe, then fill each (tool, category) quota with the highest-rated passing questions first."""
    kept: list[Json] = []
    kept_tri: list[Trigrams] = []
    filled: Counter[Cell] = Counter()
    passing = [c for c in done if c["stage"] in PASSED]
    for c in passing:
        c["stage"], c["drop"] = "kept", None
    for c in fill_order(passing):
        tri = trigrams(c["write"]["query"])
        if dup := duplicate_of(tri, kept_tri, v1):
            c["stage"], c["drop"] = "dedupe", dup
            continue
        kept_tri.append(tri)
        key = (c["tool"], c["category"])
        if filled[key] < tgt.get(key, 0):
            filled[key] += 1
            kept.append(row(c))
        else:
            c["stage"], c["drop"] = "over_quota", "over_quota"
    return kept
