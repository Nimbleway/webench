"""The run report: per-category yield, quality and go/no-go, and what the run cost."""

import datetime as dt
import statistics
from collections import Counter

from question_generation.checking import NOWEB_MODEL
from question_generation.llm import Spend
from question_generation.modes import CATEGORIES, TOOLS
from question_generation.records import Candidate, Cell, FeedStat, Json
from question_generation.selection import PASSED, smart
from question_generation.writing import WRITERS

GO_MIN_EVENTS = 20
GO_MIN_PASS_RATE = 0.25
GO_MAX_MEMORISED = 0.2
GO_MIN_SMART_MEDIAN = 4


def share(n: int, of: int) -> float | None:
    """n / of rounded to three places, None when there is nothing to divide by."""
    return round(n / of, 3) if of else None


def category_report(
    cat: str, cands: list[Candidate], kept: list[Json], tgt: dict[Cell, int], feed_stats: dict[str, FeedStat]
) -> Json:
    """One category's feeds, funnel, quality and quota fill."""
    cs = [c for c in cands if c["category"] == cat]
    written = [c for c in cs if c.get("write") and not c["write"].get("skip")]
    checked = [c for c in written if c.get("check")]
    fresh_checked = [c for c in checked if c["write"].get("freshness") == "fresh"]
    feeds_ok = {k.split(":", 1)[1]: v["available"] for k, v in feed_stats.items() if k.startswith(cat + ":")}
    ratings = [smart(c) for c in checked]
    kept_here = [c for c in cs if c["stage"] == "kept"]
    passed = sum(1 for c in cs if c["stage"] in PASSED)
    p: Json = {
        "feeds": feeds_ok,
        "usable_events": sum(feeds_ok.values()),
        "candidates": len(cs),
        "written": len(written),
        "passed": passed,
        "pass_rate": share(passed, len(cs)),
        "smart_4plus_share_kept": round(sum(1 for c in kept_here if smart(c) >= 4) / max(1, len(kept_here)), 3),
        "memorised_share_fresh": share(
            sum(1 for c in fresh_checked if c["check"].get("noweb_correct")), len(fresh_checked)
        ),
        "smart_median": statistics.median(ratings) if ratings else None,
        "category_agreement": share(sum(1 for c in checked if c["check"].get("category") == cat), len(checked)),
        "kept": {t: sum(1 for r in kept if r["category"] == cat and r["tool"] == t) for t in TOOLS},
        "target": {t: tgt.get((t, cat), 0) for t in TOOLS},
        "drops": dict(Counter(c["drop"] for c in cs if c["drop"])),
    }
    p["go"] = go(p)
    return p


def go(p: Json) -> bool:
    """Whether a category is ready to scale: enough events, enough passing, little memorised, smart enough."""
    return bool(
        p["usable_events"]
        and p["usable_events"] >= GO_MIN_EVENTS
        and (p["pass_rate"] or 0) >= GO_MIN_PASS_RATE
        and (p["memorised_share_fresh"] or 0) <= GO_MAX_MEMORISED
        and (p["smart_median"] or 0) >= GO_MIN_SMART_MEDIAN
    )


def report(
    cands: list[Candidate], kept: list[Json], tgt: dict[Cell, int], feed_stats: dict[str, FeedStat], spend: Spend
) -> Json:
    """The whole run: models, totals with cost per kept question, and every category's report."""
    per = {cat: category_report(cat, cands, kept, tgt, feed_stats) for cat in CATEGORIES}
    cost = {k: round(v, 2) for k, v in spend.usd.items()} | {"total": round(spend.total(), 2)}
    return {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "models": {"writers": WRITERS, "noweb": NOWEB_MODEL, "checker": "the writer's other family"},
        "totals": {
            "candidates": len(cands),
            "passed": sum(1 for c in cands if c["stage"] in PASSED),
            "kept": len(kept),
            "cost_usd": cost,
            "cost_per_kept_usd": round(spend.total() / max(len(kept), 1), 3),
        },
        "categories_go": sum(1 for v in per.values() if v["go"]),
        "per_category": per,
    }
