"""Categories, run modes and the per-mode recipe settings."""

MODES = (
    "smoke",
    "pilot",
    "round1",
    "round2",
    "round3",
    "research_e2e",
    "search_e2e",
    "research_v21",
    "research_v22",
    "search_v21",
    "search_deep",
    "research_deep",
)
TOOLS = ("search", "research")
CATEGORIES = [
    "people",
    "companies",
    "publications",
    "news",
    "finance/stocks",
    "macro",
    "sports",
    "weather",
    "academic/research",
    "location/geo",
    "shopping",
    "social",
    "coding/developer",
    "gov/legal",
    "personal sites",
]
P1_SEARCH = {"publications", "finance/stocks", "macro", "weather", "shopping", "social", "personal sites"}
P1_RESEARCH = P1_SEARCH | {"people", "news"}
FRESH_SHARE = {
    "weather": 0.9,
    "news": 0.8,
    "finance/stocks": 0.8,
    "sports": 0.7,
    "social": 0.7,
    "people": 0.6,
    "companies": 0.6,
    "shopping": 0.6,
    "macro": 0.5,
    "location/geo": 0.4,
    "gov/legal": 0.4,
    "coding/developer": 0.4,
    "publications": 0.3,
    "personal sites": 0.3,
    "academic/research": 0.2,
}
"""Share of a cell's candidates asked as fresh (answer is the current state) rather than evergreen."""
DIFFICULTY = [("easy", 0.2), ("medium", 0.4), ("hard", 0.4)]
DIFFICULTY_FILL = ("easy", "medium", "hard", "hard")
"""Draws that pad a cell's difficulty list when the shares round down."""
OVERSAMPLE = 2.5
"""Candidates written per kept question wanted (smoke writes exactly one each)."""
EFFORT_MODES = (
    "round1",
    "round2",
    "round3",
    "research_e2e",
    "search_e2e",
    "research_v21",
    "research_v22",
    "search_v21",
)
BALANCED_MODES = (
    "round3",
    "research_e2e",
    "search_e2e",
    "research_v21",
    "research_v22",
    "search_v21",
    "search_deep",
    "research_deep",
)
# Round 1 (effort-separation loop): only fresh, hard questions, written so that a quick search gets a stale or partial
# answer and a thorough one gets it fully right. Categories mix pilot ones where high effort beat low (sports, weather,
# publications, people, macro, gov/legal) with ones where it didn't (finance, companies, coding, news).
ROUND1_CATS = [
    "sports",
    "weather",
    "publications",
    "people",
    "macro",
    "gov/legal",
    "finance/stocks",
    "companies",
    "coding/developer",
    "news",
]
ROUND1_STYLES = {"search": ["freshqa", "browsecomp"], "research": ["deepresearch_bench", "widesearch"]}
# Round 3 (dress rehearsal): the long-run freshness and difficulty mix, with controlled comparisons. Search splits
# 50/50 between the effort recipe and a long-tail recipe (rounds 1-2: effort design didn't move Search; vendors
# differed most on long-tail categories). webwalkerqa is out (86% saturated on the pilot).
ROUND3_STYLES = {
    "search": ["simpleqa_verified", "browsecomp", "freshqa", "hle"],
    "research": ["widesearch", "deepresearch_bench", "deepsearchqa"],
}
# Research v2.1 (separation loop, 2026-11-19): the first judged research_e2e answers showed effort pays on hard
# questions built on complete lists or linked pages, in the WideSearch / DeepSearchQA styles; newest-vs-stale and
# primary-exact questions, easy and medium ones, and the gov/legal, news and finance categories were aced by every
# vendor's low tier.
V21_CATS = ["academic/research", "location/geo", "companies", "coding/developer", "people", "shopping", "weather"]
V21_STYLES: list[str | None] = ["widesearch", "deepsearchqa"]
# Search v2.1: the same breadth / linked-pages recipe on the Search categories, BrowseComp-style or free.
SEARCH_V21_STYLES: list[str | None] = [None, "browsecomp"]
# Deep sources: press releases, recalls and release notes are on top of every index, so an assistant's own search
# settles what is asked of them. These modes read long public documents whole, for figures a search result doesn't show,
# and ask as people type: short, without a benchmark's style.
SEARCH_DEEP_CATS = ["academic/research", "gov/legal"]
RESEARCH_DEEP_CATS = ["gov/legal"]
# Research end to end (DATASHEET "Categories: keep the ones that separate"): the 10 Research categories that separate.
E2E_CATS = [
    "weather",
    "academic/research",
    "location/geo",
    "gov/legal",
    "shopping",
    "news",
    "people",
    "finance/stocks",
    "coding/developer",
    "companies",
]
# Research styles weighted toward the ones least often aced in round 3 (WideSearch 6%, DeepResearch Bench 13%).
E2E_STYLES: list[str | None] = [
    "widesearch",
    "widesearch",
    "deepresearch_bench",
    "deepresearch_bench",
    "deepsearchqa",
    None,
]
# Search end to end (DATASHEET "Better Search questions"): only the 7 categories where answers are hard to find, every
# question built on a less-indexed source or on linked pages; no FreshQA style (78% aced in round 3).
SEARCH_E2E_CATS = [
    "weather",
    "location/geo",
    "people",
    "publications",
    "academic/research",
    "coding/developer",
    "personal sites",
]
SEARCH_E2E_STYLES: list[str | None] = [None, "simpleqa_verified", "browsecomp", "hle"]
BALANCED_STYLE_PICKS: dict[str, list[str | None]] = {
    "research_e2e": E2E_STYLES,
    "search_e2e": SEARCH_E2E_STYLES,
    "research_v21": V21_STYLES,
    "research_v22": V21_STYLES,
    "search_v21": SEARCH_V21_STYLES,
    "search_deep": [None],
    "research_deep": [None],
}
"""Style draws per balanced mode; round 3 draws evenly from None and its own styles."""
PROBE_RECIPES = {
    "research_v21": "breadth",
    "search_v21": "breadth",
    "research_v22": "depth",
    "search_deep": "full_text",
    "research_deep": "joined",
}
"""Separation probes: every candidate hard, with this recipe unless its event names another."""
SEARCH_RECIPE_MIX = {"search_e2e": ["longtail", "linked"]}
"""Search recipes alternated in a balanced mode; other balanced modes mix effort and long tail."""
DEFAULT_SEARCH_RECIPE_MIX = ["effort", "longtail"]
