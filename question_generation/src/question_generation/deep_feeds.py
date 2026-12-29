"""Feeds for the deep modes: long public documents whose tables search engines show little of, alone or joined.

Each event names its recipe, so its pages are read far past their opening, and a joined one also lists the other pages
its question needs. Only the deep modes read these feeds: the other modes' seeded draws depend on the list in `feeds`.
"""

import re
from collections import defaultdict
from collections.abc import Callable
from functools import partial

import httpx

from question_generation.feeds import Feed, arxiv, event, govinfo_url, since
from question_generation.records import Event, Json

FULL_TEXT_CATS = ("cs.CL", "cs.SE", "cs.CR", "eess.SP", "cond-mat.mtrl-sci", "econ.GN")
"""arXiv fields whose papers report their results in tables that others compare against."""
FR_API = "https://www.federalregister.gov/api/v1/documents.json"
FR_FIELDS = ["title", "document_number", "publication_date", "page_length", "abstract"]
FR_DAYS = 90
"""Look-back in days, longer than an ordinary feed's: one product's trade notices are weeks apart."""
RULE_PAGES = range(4, 9)
"""Printed pages of the rules taken: shorter ones seldom have a table, longer ones don't fit in DEEP_PAGE_CHARS."""
ROUTINE = re.compile(r"Airworthiness|Airspace|Safety Zone|Air Plan|Implementation Plan|Correction")
"""Frequent rules of a fixed form that few people look a figure up in."""
RATES = re.compile(r"\b(Final|Preliminary)\b.*\b(Determination|Results)\b")
NO_RATES = re.compile(r"Postponement|Rescission of|Sunset|Circumvention|Changed Circumstances|Court|Panel|No Shipments")
"""Trade notices that set no duty rates."""
MAX_JOINED = 4
"""The most pages one question may need."""


def arxiv_full_text(c: httpx.Client, category: str, feed: str) -> list[Event]:
    """The newest arXiv papers, each at its full text instead of its abstract page. A few have none and drop later."""
    papers = arxiv(c, category, feed, FULL_TEXT_CATS)
    for p in papers:
        p["url"], p["recipe"] = p["url"].replace("/abs/", "/html/"), "full_text"
    return papers


def fr_documents(c: httpx.Client, **conditions: str) -> list[Json]:
    """The look-back's Federal Register documents that meet the API's conditions, newest first."""
    params: dict[str, str | int | list[str]] = {"per_page": 1000, "order": "newest", "fields[]": FR_FIELDS}
    params |= {"conditions[publication_date][gte]": since(FR_DAYS).isoformat()}
    r = c.get(FR_API, params=params | {f"conditions[{name}][]": value for name, value in conditions.items()})
    r.raise_for_status()
    documents: list[Json] = r.json()["results"]
    return documents


def fr_event(category: str, feed: str, recipe: str, docs: list[Json]) -> Event:
    """One event for the first document, joined with the others."""
    first = docs[0]
    ev = event(category, feed, first["title"], govinfo_url(first), first["publication_date"], first["abstract"] or "")
    ev["recipe"], ev["linked_urls"] = recipe, [govinfo_url(d) for d in docs[1:]]
    return ev


def rule_details(c: httpx.Client, category: str, feed: str) -> list[Event]:
    """Final rules long enough to carry a schedule of fees, limits, quotas or dates."""
    rules = [d for d in fr_documents(c, type="RULE") if d["page_length"] in RULE_PAGES]
    return [fr_event(category, feed, "full_text", [d]) for d in rules if not ROUTINE.search(d["title"])]


def product(title: str) -> str:
    """What a trade notice is about, the same in each country's notice: titles vary in case and in a first "Certain"."""
    return re.split(r",? from ", title.casefold().removeprefix("certain "), maxsplit=1)[0]


def trade_rates(c: httpx.Client, category: str, feed: str, wanted: Callable[[int], bool]) -> list[Event]:
    """Import duty rates per company on one product, from its newest notices: one per country and kind of duty.

    `wanted` picks the products by how many notices they have.
    """
    by_product: defaultdict[str, list[Json]] = defaultdict(list)
    for d in fr_documents(c, type="NOTICE", agencies="international-trade-administration"):
        if RATES.search(d["title"]) and not NO_RATES.search(d["title"]):
            by_product[product(d["title"])].append(d)
    return [fr_event(category, feed, "joined", ds[:MAX_JOINED]) for ds in by_product.values() if wanted(len(ds))]


FEEDS_BY_MODE = {
    "search_deep": [
        Feed("academic/research", "arxiv_full_text", arxiv_full_text),
        Feed("gov/legal", "federal_register_rule_details", rule_details),
        Feed("gov/legal", "federal_register_trade_pairs", partial(trade_rates, wanted=lambda n: n == 2)),
    ],
    "research_deep": [Feed("gov/legal", "federal_register_trade_rates", partial(trade_rates, wanted=lambda n: n > 2))],
}
"""Two notices make a Search question and three or more a Research one, so one day's builds share no page."""
