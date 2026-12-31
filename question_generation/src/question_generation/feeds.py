"""Step 1: dated changes from free, public, primary feeds (DATASHEET "V2 dataset plan").

One small adapter per feed, each called as `fetch(client, category, feed_name)` and returning events. `page_text` is
set only when the feed itself is the page (a JSON record whose `url` is the record's own public address). No
benchmarked vendor's search or index is called here.
"""

import datetime as dt
import html
import json
import os
import random
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from functools import partial
from typing import Any

import feedparser
import httpx

from question_generation.records import Event, FeedStat, Json

UA = "Mozilla/5.0 (compatible; WebBenchResearch/0.1; +https://github.com/Nimbleway)"
TODAY = dt.date.today()
WINDOW_DAYS = 14
"""Default look-back for a feed, in days."""
TIMEOUT_S = 30
RETRIES = 4
RETRY_BACKOFF_S = 2
SUMMARY_CHARS, TITLE_CHARS = 600, 300
SMALLWEB_FEEDS, SMALLWEB_PER_FEED = 60, 2
SMALLWEB_SEED = 7

type Entry = Mapping[str, Any]
type Keep = Callable[[Entry], bool]
type Fetch = Callable[[httpx.Client, str, str], list[Event]]

_DATE_PARSERS: list[Callable[[str], dt.date]] = [
    lambda x: dt.datetime.fromisoformat(x.replace("Z", "+00:00")).date(),
    lambda x: parsedate_to_datetime(x).date(),
    lambda x: dt.datetime.strptime(x[:10], "%Y-%m-%d").date(),
    lambda x: dt.datetime.strptime(x[:8], "%Y%m%d").date(),
]


@dataclass(frozen=True)
class Feed:
    """One feed: its category, its name in events and stats, and how to fetch it."""

    category: str
    name: str
    fetch: Fetch
    sec: bool = False
    """SEC EDGAR asks automated clients to declare a contact in the User-Agent, so it runs only with SEC_USER_AGENT."""


def since(days: int = WINDOW_DAYS) -> dt.date:
    """The first date inside a look-back of `days`."""
    return TODAY - dt.timedelta(days=days)


def parse_date(s: str | None) -> str | None:
    """An ISO date from any of the date formats feeds use, or None."""
    if not s:
        return None
    for parse in _DATE_PARSERS:
        try:
            return parse(s.strip()).isoformat()
        except (ValueError, TypeError):
            continue
    return None


def clean(s: str | None, n: int = SUMMARY_CHARS) -> str:
    """Plain text: tags stripped, entities decoded, whitespace collapsed, cut to `n` characters."""
    s = re.sub(r"<[^>]+>", " ", html.unescape(s or ""))
    return re.sub(r"\s+", " ", s).strip()[:n]


def event(
    category: str, feed: str, title: str, url: str, date: str | None, summary: str = "", page_text: str | None = None
) -> Event:
    """An event with its title and summary cleaned."""
    ev: Event = {
        "category": category,
        "feed": feed,
        "title": clean(title, TITLE_CHARS),
        "url": url,
        "event_date": date,
        "summary": clean(summary),
    }
    if page_text:
        ev["page_text"] = page_text
    return ev


def rss(
    c: httpx.Client, category: str, feed: str, url: str, keep: Keep | None = None, days: int = WINDOW_DAYS
) -> list[Event]:
    """Entries of an RSS or Atom feed dated inside the window (undated ones are kept)."""
    r = c.get(url)
    r.raise_for_status()
    out = []
    for e in feedparser.parse(r.content).entries:
        d = parse_date(e.get("published") or e.get("updated") or e.get("dc_date"))
        if d and d < since(days).isoformat():
            continue
        if keep and not keep(e):
            continue
        out.append(event(category, feed, e.get("title", ""), e.get("link", ""), d, e.get("summary", "")))
    return out


def words(*ws: str) -> Keep:
    """Keep entries whose title or summary has a word starting with one of `ws`."""
    rx = re.compile(r"\b(" + "|".join(ws) + r")", re.I)
    return lambda e: bool(rx.search(e.get("title", "") + " " + e.get("summary", "")))


def sec_fulltext(c: httpx.Client, category: str, feed: str, phrase: str) -> list[Event]:
    """8-K filings in the window whose text has `phrase`, from EDGAR full-text search."""
    r = c.get(
        "https://efts.sec.gov/LATEST/search-index",
        params={
            "q": f'"{phrase}"',
            "forms": "8-K",
            "dateRange": "custom",
            "startdt": since().isoformat(),
            "enddt": TODAY.isoformat(),
        },
    )
    r.raise_for_status()
    out = []
    for h in r.json().get("hits", {}).get("hits", []):
        s = h["_source"]
        adsh, fname = h["_id"].split(":", 1)
        cik = s["ciks"][0].lstrip("0")
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{adsh.replace('-', '')}/{fname}"
        title = f"{s['display_names'][0]}: 8-K {phrase}"
        out.append(event(category, feed, title, url, s.get("file_date"), ", ".join(s.get("items", []))))
    return out


def crossref(c: httpx.Client, category: str, feed: str) -> list[Event]:
    """Journal articles registered with Crossref in the window, newest first."""
    filt = f"from-created-date:{since().isoformat()},type:journal-article"
    r = c.get("https://api.crossref.org/works", params={"filter": filt, "sort": "created", "order": "desc", "rows": 40})
    r.raise_for_status()
    out = []
    for w in r.json()["message"]["items"]:
        if not w.get("title") or not w.get("URL"):
            continue
        d = "-".join(f"{x:02d}" for x in w["created"]["date-parts"][0])
        summ = f"{w.get('container-title', [''])[0]}; publisher {w.get('publisher', '')}"
        out.append(event(category, feed, w["title"][0], w["URL"], parse_date(d), summ))
    return out


def wiki_current_events(c: httpx.Client, category: str, feed: str) -> list[Event]:
    """Items from Wikipedia's Current events portal for the last seven days, each linked to its cited source."""
    out = []
    for k in range(1, 8):
        day = TODAY - dt.timedelta(days=k)
        page = f"Portal:Current_events/{day.year}_{day.strftime('%B')}_{day.day}"
        params = {"action": "parse", "page": page, "prop": "text", "format": "json"}
        r = c.get("https://en.wikipedia.org/w/api.php", params=params)
        if r.status_code != 200 or "parse" not in r.json():
            continue
        out += wiki_items(r.json()["parse"]["text"]["*"], category, feed, day)
    return out


def wiki_items(text: str, category: str, feed: str, day: dt.date) -> list[Event]:
    """The substantial list items of one Current events page; each points at the last link it cites."""
    out = []
    for li in re.findall(r"<li>(.*?)</li>", text, flags=re.S):
        t = clean(li, 400)
        links = re.findall(r'href="(https?://[^"]+)"', li)
        if len(t) > 80 and links:
            out.append(event(category, feed, t[:200], links[-1], day.isoformat(), t))
    return out


def get_retry(c: httpx.Client, url: str, tries: int = RETRIES) -> httpx.Response:
    """GET, retried with growing waits while the server answers 5xx (api.weather.gov often does)."""
    for k in range(tries):
        r = c.get(url)
        if r.status_code < 500:
            return r
        time.sleep(RETRY_BACKOFF_S * (k + 1))
    return r


def nws_climate(c: httpx.Client, category: str, feed: str, n: int = 30) -> list[Event]:
    """NWS daily climate reports (CLI), one per office. The text comes from the API; the URL is the product page."""
    r = get_retry(c, "https://api.weather.gov/products/types/CLI")
    r.raise_for_status()
    out: list[Event] = []
    seen: set[str] = set()
    for p in r.json()["@graph"]:
        if len(out) >= n:
            break
        office = p.get("issuingOffice", "")
        if office in seen:
            continue
        seen.add(office)
        pr = get_retry(c, p["@id"])
        if pr.status_code == 200 and (ev := climate_event(pr.json().get("productText", ""), p, category, feed)):
            out.append(ev)
    return out


def climate_event(text: str, product: Json, category: str, feed: str) -> Event | None:
    """An event for one CLI product's text, or None when the text names no CLI station."""
    m = re.search(r"\bCLI([A-Z0-9]{3})\b", text)
    if not m:
        return None
    office = product.get("issuingOffice", "")
    url = f"https://forecast.weather.gov/product.php?site={office[1:]}&product=CLI&issuedby={m.group(1)}"
    lines = (ln.strip() for ln in text.splitlines() if "CLIMATE REPORT" in ln or "CLIMATE SUMMARY" in ln)
    title = next(lines, "NWS daily climate report")
    summary = "Daily climate summary: temperatures, records, precipitation, departures from normal"
    date = parse_date(product.get("issuanceTime"))
    return event(category, feed, f"{title} ({m.group(1)})", url, date, summary, text[:6000])


def nws_alerts(c: httpx.Client, category: str, feed: str) -> list[Event]:
    """Active severe and extreme NWS alerts; the alert record is the page."""
    r = get_retry(c, "https://api.weather.gov/alerts/active?status=actual&message_type=alert")
    r.raise_for_status()
    out = []
    for f in r.json()["features"]:
        p = f["properties"]
        if p.get("severity") not in ("Severe", "Extreme"):
            continue
        parts = (p.get("headline"), p.get("areaDesc"), p.get("description"), p.get("instruction"))
        text = "\n".join(x for x in parts if x)
        title = f"{p['event']}: {p.get('areaDesc', '')[:120]}"
        out.append(event(category, feed, title, p["@id"], parse_date(p.get("sent")), p.get("headline", ""), text))
    return out


ARXIV_CATS = ("cs.CL", "astro-ph.EP", "q-bio.NC", "econ.GN")


def arxiv(c: httpx.Client, category: str, feed: str, cats: tuple[str, ...] = ARXIV_CATS) -> list[Event]:
    """The newest submissions in a few arXiv categories."""
    out = []
    for cat in cats:
        params: dict[str, str | int] = {"search_query": f"cat:{cat}", "sortBy": "submittedDate", "max_results": 8}
        r = c.get("http://export.arxiv.org/api/query", params=params)
        for e in feedparser.parse(r.content).entries:
            out.append(event(category, feed, e.title, e.link, parse_date(e.get("published")), e.get("summary", "")))
    return out


def biorxiv(c: httpx.Client, category: str, feed: str) -> list[Event]:
    """bioRxiv preprints posted in the last seven days."""
    r = c.get(f"https://api.biorxiv.org/details/biorxiv/{since(7).isoformat()}/{TODAY.isoformat()}/0")
    r.raise_for_status()
    return [
        event(
            category,
            feed,
            p["title"],
            f"https://www.biorxiv.org/content/{p['doi']}v{p['version']}",
            parse_date(p["date"]),
            p.get("abstract", ""),
        )
        for p in r.json().get("collection", [])[:40]
    ]


def socrata(
    c: httpx.Client, category: str, feed: str, base: str, order: str, title: Callable[[Json], str]
) -> list[Event]:
    """Rows of a Socrata open-data table dated in the last 30 days; each row is its own page."""
    params: dict[str, str | int] = {
        "$limit": 40,
        "$order": f"{order} DESC",
        "$where": f"{order} >= '{since(30).isoformat()}'",
    }
    r = c.get(f"{base}.json", params=params)
    r.raise_for_status()
    out = []
    for row in r.json():
        rid = row.get(":id") or row.get("id") or row.get("license_id") or row.get("ttxid")
        url = f"{base}.json?{'id' if 'license_id' not in row else 'license_id'}={rid}" if rid else base
        out.append(
            event(category, feed, title(row), url, parse_date(row.get(order)), "", json.dumps(row, indent=1)[:4000])
        )
    return out


def cpsc(c: httpx.Client, category: str, feed: str) -> list[Event]:
    """CPSC product recalls in the window."""
    params = {"format": "json", "RecallDateStart": since().isoformat()}
    r = c.get("https://www.saferproducts.gov/RestWebServices/Recall", params=params)
    r.raise_for_status()
    return [
        event(category, feed, x["Title"], x["URL"], parse_date(x["RecallDate"]), x.get("Description", ""))
        for x in r.json()
    ]


def mastodon(c: httpx.Client, category: str, feed: str) -> list[Event]:
    """Trending English (or unlabelled) posts on mastodon.social."""
    r = c.get("https://mastodon.social/api/v1/trends/statuses", params={"limit": 40})
    r.raise_for_status()
    return [
        event(
            category,
            feed,
            f"@{s['account']['acct']}: {clean(s['content'], 120)}",
            s["url"],
            parse_date(s["created_at"]),
            clean(s["content"]),
        )
        for s in r.json()
        if s.get("language") in (None, "en")
    ]


GH_REPOS = [
    "python/cpython",
    "nodejs/node",
    "golang/go",
    "rust-lang/rust",
    "microsoft/TypeScript",
    "facebook/react",
    "vercel/next.js",
    "pytorch/pytorch",
    "huggingface/transformers",
    "langchain-ai/langchain",
    "kubernetes/kubernetes",
    "docker/compose",
    "astral-sh/uv",
    "astral-sh/ruff",
    "pandas-dev/pandas",
    "numpy/numpy",
    "fastapi/fastapi",
    "vitejs/vite",
    "denoland/deno",
    "oven-sh/bun",
]


def gh_releases(c: httpx.Client, category: str, feed: str) -> list[Event]:
    """Releases from the last 30 days of a fixed list of popular repositories."""
    out = []
    for repo in GH_REPOS:
        try:
            out += rss(c, category, feed, f"https://github.com/{repo}/releases.atom", days=30)
        except Exception:  # one repo's broken feed must not drop the others
            continue
    return out


def nvd(c: httpx.Client, category: str, feed: str) -> list[Event]:
    """Critical CVEs published in the window."""
    params: dict[str, str | int] = {
        "resultsPerPage": 40,
        "pubStartDate": f"{since().isoformat()}T00:00:00.000",
        "pubEndDate": f"{TODAY.isoformat()}T23:59:59.000",
        "cvssV3Severity": "CRITICAL",
    }
    r = c.get("https://services.nvd.nist.gov/rest/json/cves/2.0", params=params)
    r.raise_for_status()
    out = []
    for v in r.json().get("vulnerabilities", []):
        cve = v["cve"]
        desc = next((d["value"] for d in cve["descriptions"] if d["lang"] == "en"), "")
        url = f"https://nvd.nist.gov/vuln/detail/{cve['id']}"
        out.append(event(category, feed, f"{cve['id']}: {desc[:120]}", url, parse_date(cve["published"]), desc))
    return out


def federal_register(c: httpx.Client, category: str, feed: str, doc_type: str) -> list[Event]:
    """Federal Register documents of one type published in the window, each at its GovInfo page."""
    params: dict[str, str | int] = {
        "per_page": 40,
        "order": "newest",
        "conditions[type][]": doc_type,
        "conditions[publication_date][gte]": since().isoformat(),
    }
    r = c.get("https://www.federalregister.gov/api/v1/documents.json", params=params)
    r.raise_for_status()
    # federalregister.gov document pages answer automated fetches with a CAPTCHA, so the writer would skip every one.
    # GovInfo (the Government Publishing Office) serves the same official document as plain HTML.
    return [
        event(category, feed, d["title"], govinfo_url(d), d["publication_date"], d.get("abstract") or "")
        for d in r.json()["results"]
    ]


def govinfo_url(doc: Json) -> str:
    """The GovInfo HTML page of a Federal Register document."""
    return f"https://www.govinfo.gov/content/pkg/FR-{doc['publication_date']}/html/{doc['document_number']}.htm"


def smallweb(c: httpx.Client, category: str, feed: str) -> list[Event]:
    """Two recent posts from each of a seeded sample of Kagi Small Web personal sites."""
    r = c.get("https://raw.githubusercontent.com/kagisearch/smallweb/main/smallweb.txt")
    r.raise_for_status()
    sites = [x.strip() for x in r.text.splitlines() if x.strip().startswith("http")]
    random.Random(SMALLWEB_SEED).shuffle(sites)
    out = []
    for site in sites[:SMALLWEB_FEEDS]:
        try:
            out += rss(c, category, feed, site, days=30)[:SMALLWEB_PER_FEED]
        except Exception:  # most small sites' feeds are flaky; skip the broken ones
            continue
    return out


BUSINESSWIRE = "https://feed.businesswire.com/rss/home/?rss=G1QFDERJXkJeEFtRVQ=="
PRNEWSWIRE = "https://www.prnewswire.com/rss/news-releases-list.rss"
PRN_PERSONNEL = "https://www.prnewswire.com/rss/general-business-latest-news/personnel-announcements-list.rss"
PRN_EARNINGS = "https://www.prnewswire.com/rss/financial-services-latest-news/earnings-list.rss"
SEC_CURRENT_8K = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&count=40&output=atom"
FDA_RECALLS = "https://www.fda.gov/about-fda/contact-fda/stay-informed/rss-feeds/recalls/rss.xml"
CHICAGO_LICENSES = "https://data.cityofchicago.org/resource/r5kz-chrr"
SF_BUSINESSES = "https://data.sfgov.org/resource/g8m3-pdis"


def _chicago_title(r: Json) -> str:
    return f"New Chicago business license: {r.get('doing_business_as_name', '')}, {r.get('address', '')}"


def _sf_title(r: Json) -> str:
    return f"New San Francisco business location: {r.get('dba_name', '')}, {r.get('full_business_address', '')}"


APPOINTMENTS = words("appoint", "names", "chief executive", "CEO", "CFO", "board", "president")
DEALS = words("acquir", "merger", "launch", "funding", "raises")
EARNINGS = words("results", "earnings", "dividend", "quarter")

FEEDS = [
    Feed("people", "sec_8k_item_5.02", partial(sec_fulltext, phrase="Item 5.02"), sec=True),
    Feed("people", "prnewswire_personnel", partial(rss, url=PRN_PERSONNEL)),
    Feed("people", "businesswire_appointments", partial(rss, url=BUSINESSWIRE, keep=APPOINTMENTS)),
    Feed("companies", "sec_8k_current", partial(rss, url=SEC_CURRENT_8K), sec=True),
    Feed("companies", "techcrunch", partial(rss, url="https://techcrunch.com/feed/")),
    Feed("companies", "prnewswire_deals", partial(rss, url=PRNEWSWIRE, keep=DEALS)),
    Feed("publications", "crossref", crossref),
    Feed("publications", "nature_news", partial(rss, url="https://www.nature.com/nature.rss")),
    Feed("news", "wikipedia_current_events", wiki_current_events),
    Feed("news", "bbc_world", partial(rss, url="https://feeds.bbci.co.uk/news/world/rss.xml")),
    Feed("finance/stocks", "sec_8k_item_2.02", partial(sec_fulltext, phrase="Item 2.02"), sec=True),
    Feed("finance/stocks", "prnewswire_earnings", partial(rss, url=PRN_EARNINGS)),
    Feed("finance/stocks", "businesswire_earnings", partial(rss, url=BUSINESSWIRE, keep=EARNINGS)),
    Feed("macro", "federal_reserve", partial(rss, url="https://www.federalreserve.gov/feeds/press_all.xml", days=30)),
    Feed("macro", "ecb", partial(rss, url="https://www.ecb.europa.eu/rss/press.html", days=30)),
    Feed("macro", "bea_releases", partial(rss, url="https://apps.bea.gov/rss/rss.xml", days=30)),
    Feed("sports", "bbc_sport", partial(rss, url="https://feeds.bbci.co.uk/sport/rss.xml", days=7)),
    Feed("sports", "espn", partial(rss, url="https://www.espn.com/espn/rss/news", days=7)),
    Feed("weather", "nws_daily_climate_report", nws_climate),
    Feed("weather", "nws_alerts", nws_alerts),
    Feed("academic/research", "arxiv", arxiv),
    Feed("academic/research", "biorxiv", biorxiv),
    Feed(
        "location/geo",
        "chicago_business_licenses",
        partial(socrata, base=CHICAGO_LICENSES, order="license_start_date", title=_chicago_title),
    ),
    Feed(
        "location/geo",
        "sf_registered_businesses",
        partial(socrata, base=SF_BUSINESSES, order="location_start_date", title=_sf_title),
    ),
    Feed("shopping", "cpsc_recalls", cpsc),
    Feed("shopping", "fda_recalls", partial(rss, url=FDA_RECALLS)),
    Feed("social", "mastodon_trends", mastodon),
    Feed("social", "youtube_official_blog", partial(rss, url="https://blog.youtube/rss/", days=30)),
    Feed("social", "bluesky_blog", partial(rss, url="https://bsky.social/about/rss.xml", days=60)),
    Feed("coding/developer", "github_releases", gh_releases),
    Feed("coding/developer", "nvd_cve", nvd),
    Feed("coding/developer", "pypi_updates", partial(rss, url="https://pypi.org/rss/updates.xml")),
    Feed("gov/legal", "federal_register_rule", partial(federal_register, doc_type="RULE")),
    Feed("gov/legal", "federal_register_presdocu", partial(federal_register, doc_type="PRESDOCU")),
    Feed("personal sites", "kagi_smallweb", smallweb),
]
"""Every feed, in the order they are read (the order the seeded shuffles consume the random stream)."""


def fetch_feed(feed: Feed, c: httpx.Client, sec_agent: str | None) -> list[Event]:
    """One feed's events that have a URL; SEC feeds use their own client that declares the contact."""
    if feed.sec and sec_agent:
        with httpx.Client(headers={"User-Agent": sec_agent}, timeout=TIMEOUT_S, follow_redirects=True) as sc:
            return [e for e in feed.fetch(sc, feed.category, feed.name) if e["url"]]
    return [e for e in feed.fetch(c, feed.category, feed.name) if e["url"]]


def unique_by_url(events: list[Event]) -> list[Event]:
    """Events with repeated URLs dropped, the first one kept."""
    first: dict[str, Event] = {}
    for e in events:
        first.setdefault(e["url"], e)
    return list(first.values())


def discover(
    per_feed: int = 10, seed: int = 7, feeds: list[Feed] = FEEDS, client: httpx.Client | None = None
) -> tuple[list[Event], dict[str, FeedStat]]:
    """Up to `per_feed` random events from every feed, and per-feed stats keyed `category:feed`."""
    rng = random.Random(seed)
    sec_agent = os.environ.get("SEC_USER_AGENT")
    events: list[Event] = []
    stats: dict[str, FeedStat] = {}
    with client or httpx.Client(headers={"User-Agent": UA}, timeout=TIMEOUT_S, follow_redirects=True) as c:
        for feed in (f for f in feeds if sec_agent or not f.sec):
            try:
                got, err = fetch_feed(feed, c, sec_agent), None
            except Exception as e:  # one broken feed must not stop the others
                got, err = [], f"{type(e).__name__}: {str(e)[:120]}"
            uniq = unique_by_url(got)
            rng.shuffle(uniq)
            events += uniq[:per_feed]
            stats[f"{feed.category}:{feed.name}"] = {
                "available": len(uniq),
                "taken": min(per_feed, len(uniq)),
                "error": err,
            }
    return events, stats
