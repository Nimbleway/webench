"""The five steps end to end, and a re-selection over finished runs that makes no calls."""

import asyncio
import datetime as dt
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from question_generation import deep_feeds, feeds
from question_generation.checking import check, drop_reason, noweb
from question_generation.llm import LLM, Asker, Spend
from question_generation.overlap import fr_document
from question_generation.pages import MIN_PAGE_CHARS, fetch_pages, urls_of, urls_of_row, with_feed_text
from question_generation.planning import plan
from question_generation.records import Candidate, Cell, Event, Json
from question_generation.report import report
from question_generation.selection import TARGETS, Trigrams, exemplars, read_jsonl, select, v1_queries
from question_generation.writing import Exemplars, style_block, style_examples, write

ERROR_CHARS = 120


@dataclass
class Options:
    """One build run's settings, as the CLI gives them."""

    mode: str
    out: Path
    v1_data: Path | None = None
    per_feed: int = 10
    seed: int = 7
    concurrency: int = 12
    categories: list[str] | None = None
    per_cat: int | None = None
    exclude_runs: list[Path] = field(default_factory=list)


def dropped(cand: Candidate, stage: str, reason: str | None) -> Candidate:
    """The candidate marked as stopped (or, with no reason, kept) at `stage`."""
    cand["stage"], cand["drop"] = stage, reason
    return cand


async def build_one(llm: Asker, cand: Candidate, page: str, examples_by_style: Exemplars) -> Candidate:
    """Write one candidate's question from its page, then check it; the result says where it stopped and why."""
    out = cand.copy()
    out["stage"], out["drop"] = None, None
    if len(page) < MIN_PAGE_CHARS:
        return dropped(out, "fetch", "page_too_short")
    examples = style_examples(out, examples_by_style) if out["style_source"] else []
    if out["style_source"]:
        out["style_exemplar_ids"] = [i for i, _ in examples]
    try:
        w = await write(llm, out, page, style_block(out, examples))
    except Exception as ex:  # a failed or unparsable call drops this candidate, not the run
        return dropped(out, "write", f"error: {str(ex)[:ERROR_CHARS]}")
    out["write"] = w
    if w.get("skip") or not w.get("query"):
        return dropped(out, "write", "writer_skipped")
    try:
        answer = await noweb(llm, out, w["query"])
        verdict = await check(llm, out, w, answer, page)
    except Exception as ex:  # as above
        return dropped(out, "check", f"error: {str(ex)[:ERROR_CHARS]}")
    out["noweb_answer"], out["check"] = answer, verdict
    reason = drop_reason(out, w, verdict)
    return dropped(out, "check" if reason else "kept", reason)


def write_jsonl(path: Path, rows: list[Any]) -> None:
    """Rows as JSON Lines."""
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def candidate_record(c: Candidate) -> Json:
    """A candidate as stored: its event last and without the page text (that can be long and is re-fetchable)."""
    rec: Json = {k: v for k, v in c.items() if k != "event"}
    return rec | {"event": {k: v for k, v in c["event"].items() if k != "page_text"}}


def targets(opts: Options) -> dict[Cell, int]:
    """The mode's quotas, scaled to --per-cat and limited to --categories."""
    tgt = TARGETS[opts.mode]()
    if opts.per_cat:
        tgt = dict.fromkeys(tgt, opts.per_cat)
    if opts.categories:
        tgt = {k: v for k, v in tgt.items() if k[1] in opts.categories}
    return tgt


def usable_events(events: list[Event], opts: Options) -> list[Event]:
    """Events minus pages earlier runs already used, limited to --categories."""
    if opts.exclude_runs:
        used = {url for d in opts.exclude_runs for r in read_jsonl(d / "kept.jsonl") for url in urls_of_row(r)}
        # Older runs stored a Federal Register document's federalregister.gov URL and the feed now gives its GovInfo
        # one, so the document number is compared too; otherwise the page is written again and `merge` refuses it.
        used_documents = {doc for url in used if (doc := fr_document(url))}
        n0 = len(events)
        events = [e for e in events if not any(url in used or fr_document(url) in used_documents for url in urls_of(e))]
        print(f"[1b] left out {n0 - len(events)} events whose pages earlier runs used", flush=True)
    if opts.categories:
        events = [e for e in events if e["category"] in opts.categories]
    return events


def v1_inputs(v1_data: Path | None) -> tuple[list[Trigrams], Exemplars]:
    """V1 query trigrams for dedupe and style exemplars; both empty without a V1 data folder."""
    return (v1_queries(v1_data), exemplars(v1_data)) if v1_data else ([], {})


async def candidates_and_pages(
    opts: Options, events: list[Event], tgt: dict[Cell, int], rng: random.Random
) -> tuple[list[Candidate], dict[str, str]]:
    """Plan the candidates and fetch the pages they need (step 2)."""
    cands = plan(events, tgt, opts.mode, rng, dt.date.today().isoformat())
    urls = sorted({url for c in cands if "page_text" not in c["event"] for url in urls_of(c["event"])})
    got = await fetch_pages(urls)
    pages = with_feed_text(got.text, events)
    fetched = sum(1 for u in urls if len(pages.get(u, "")) >= MIN_PAGE_CHARS)
    print(f"[2] {len(cands)} candidates; fetched {fetched}/{len(urls)} pages", flush=True)
    if got.refused:
        print(f"[2] left out {len(got.refused)} pages because of their sites' robots.txt", flush=True)
    return cands, pages


async def run(opts: Options) -> Json:
    """Find changes, fetch pages, write, check, select; writes events, candidates, kept rows and the report."""
    opts.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    read = deep_feeds.FEEDS_BY_MODE.get(opts.mode, feeds.FEEDS)
    events, feed_stats = feeds.discover(per_feed=opts.per_feed, seed=opts.seed, feeds=read)
    write_jsonl(opts.out / "events.jsonl", events)
    (opts.out / "feed_stats.json").write_text(json.dumps(feed_stats, indent=1))
    n_ok = sum(1 for v in feed_stats.values() if v["available"])
    print(f"[1] {len(events)} events from {n_ok}/{len(feed_stats)} feeds", flush=True)
    tgt = targets(opts)
    cands, pages = await candidates_and_pages(opts, usable_events(events, opts), tgt, random.Random(opts.seed))
    v1, examples = v1_inputs(opts.v1_data)
    spend = Spend()
    llm = LLM(spend, opts.concurrency)
    done = await asyncio.gather(*(build_one(llm, c, pages.get(c["event"]["url"], ""), examples) for c in cands))
    print(f"[3-4] written and checked; spend so far ${spend.total():.2f}", flush=True)
    kept = select(list(done), tgt, v1)
    write_jsonl(opts.out / "candidates.jsonl", [candidate_record(c) for c in done])
    write_jsonl(opts.out / "kept.jsonl", kept)
    rep = report(list(done), kept, tgt, feed_stats, spend) | {"runtime_s": round(time.time() - t0)}
    (opts.out / "report.json").write_text(json.dumps(rep, indent=1))
    return rep


def reselect(dirs: list[Path], out: Path, v1_data: Path | None) -> Json:
    """Merge candidates from several runs and select again against the pilot quotas; no model calls.

    A later run that re-ran a category replaces that category's candidates from earlier runs.
    """
    by_dir = {d: cast(list[Candidate], read_jsonl(d / "candidates.jsonl")) for d in dirs}
    last = {c["category"]: d for d in dirs for c in by_dir[d]}
    done = [c for d in dirs for c in by_dir[d] if last[c["category"]] == d]
    stats = {k: v for d in dirs for k, v in json.loads((d / "feed_stats.json").read_text()).items()}
    tgt = TARGETS["pilot"]()
    kept = select(done, tgt, v1_inputs(v1_data)[0])
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "candidates_final.jsonl", done)
    write_jsonl(out / "kept.jsonl", kept)
    spend = Spend()
    for d in dirs:
        for k, v in json.loads((d / "report.json").read_text())["totals"]["cost_usd"].items():
            if k != "total":
                spend.usd[k] += v
    rep = report(done, kept, tgt, stats, spend)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    return rep
