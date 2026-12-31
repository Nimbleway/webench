"""Step 3: the write prompt, its style and recipe blocks, and the writer call."""

import random
from collections.abc import Mapping

from question_generation.llm import Asker, parse_json
from question_generation.records import Candidate, Json

WRITERS = {"anthropic": "claude-sonnet-5-5", "openai": "gpt-6.1-sol"}
"""The writer model per family; candidates alternate between them, and the other family checks."""
EXEMPLARS_PER_PROMPT = 3
EXEMPLAR_CHARS = 400

type Exemplars = dict[str, list[tuple[str, str]]]
"""Public-benchmark (id, query) pairs per style source, shown to the writer as style examples."""

# Augmentation: new questions in the style of well-known benchmarks, built on fresh pages. Styles favour the V1 sources
# that separated vendors most (WebWalkerQA, DeepSearchQA, WideSearch); WebCode is Exa's own set, so it is out.
STYLES = {
    "search": {
        "simpleqa_verified": "SimpleQA: a short, single, unambiguous factual question with one indisputable answer",
        "freshqa": "FreshQA: a question whose answer changes over time (fast-changing facts), sometimes with a false premise to correct",
        "webwalkerqa": "WebWalkerQA: an answer found by navigating two or three pages deep inside one organisation's website",
        "browsecomp": "BrowseComp: a hard, persistent fact-finding question: several intersecting constraints describe one entity, "
        "the short answer is easy to verify but hard to find",
        "hle": "Humanity's Last Exam (with search): an expert-level question whose short answer needs specialist knowledge plus "
        "a current source",
    },
    "research": {
        "deepsearchqa": "DeepSearchQA: multi-step search with several constraints, combining facts from several pages",
        "widesearch": "WideSearch: collect a complete set or table of many items, each with several attributes",
        "deepresearch_bench": "DeepResearch Bench: an analytical research question needing synthesis and a reasoned judgement",
    },
}
STYLE_BLOCK = """
Style: write it in the style and challenge type of {desc}. Examples from that public benchmark (STYLE ONLY: do not copy or
paraphrase them, and don't reuse their entities; your question must be built from the page below):
{examples}
"""
EFFORT_BLOCK = """
Effort design (most important): a quick, shallow search must get this wrong or incomplete, and a thorough search must
get it fully right. Use at least one of:
- the newest value (days old) where an older value is still widely published, so a stale index gives the old value;
- an exact figure or detail that only the primary source states (aggregators round it or omit it);
- two or three linked facts that live on different pages and must be combined;
- a complete list where a shallow search finds only some of the items.
Still one realistic need, not a puzzle. Say in why_challenging which of these it uses.
"""
LONGTAIL_BLOCK = """
Provider-separating design (most important): the answer must live on a specific, less-indexed source, not on a page
every aggregator copies: a small organisation's own site, a local or regional authority, a niche database or registry,
a deep page or PDF, or a regional-language page. A popular entity's headline fact is too easy; ask for the detail only
that kind of source carries.
Still one realistic need, not a puzzle.
"""
LINKED_BLOCK = """
Provider-separating design (most important): the answer must combine two facts that live on different, linked pages
(for example an organisation's page and the document or profile it links to), so one search result can't answer it.
Prefer less-indexed sources over pages every aggregator copies. Still one realistic need, not a puzzle.
"""
BREADTH_BLOCK = """
Effort design (most important): the answer is wide or multi-hop, so a quick search returns only part of it and a thorough
one gets all of it. Use one of:
- a complete set or table (roughly 6-20 items, each with one or two attributes) whose members are spread over several
  pages, so no single page or snippet lists them all;
- two or three linked facts on different pages that must be combined (one page names the entity, another holds the
  detail asked for).
A fresh value alone or one exact figure from one page is not enough: a quick search already finds those.
Still one realistic professional need, not a puzzle. Say in why_challenging how a quick search would fall short.
"""
DEPTH_BLOCK = """
Effort design (most important): the full answer takes many searches, so a quick search returns only a fraction of it
and a thorough one gets nearly all of it. Use one of:
- a complete table of 15-30 items with 2-3 attributes each (for example name, date and figure), where the items are
  spread over many pages and no single page, list or snippet covers more than a third of them;
- a chain of three hops: fact A (on one page) identifies B, B's page identifies C, and the question asks about C.
A fresh value or one exact figure is not enough: a quick search already finds those.
Still one realistic professional need, not a puzzle, and checkable on the web. Say in why_challenging how a quick
search would fall short.
"""
SHORT_ASK = """- Write it as people type it into a search box: about 12 words and never more than 25, mostly keywords, without saying
  why you ask. A short list is best: 3 to 8 entries, each with its figure.
- The text below must settle the whole answer, every entry and figure of it. Name the method, product, country, year or
  rule that keeps the question inside that text, so no other document could add an entry.
- Ask about companies, products, methods and public bodies. Never about a private person, an author or an address.
Where these lines and the rules above differ, follow these lines.
"""
FULL_TEXT_BLOCK = f"""
Deep-document design (most important): the answer stands in the body of a long document, in a results table, a schedule
of fees or limits, or an annex, where the few lines a search engine shows of it don't reach.
- Ask for what someone in that field would open the document for, to compare or decide: one measure for several named
  methods or products, the limit or fee for each class, the values before and after.
- Never ask for what its title, abstract or summary says, or what a press release about it would say.
{SHORT_ASK}"""
JOINED_BLOCK = f"""
Joined-pages design (most important): the text below holds several linked public documents, each under its address.
- The answer must take a part from at least two of them, for example each company's rate from each country's notice, so
  whoever finds only one page has only part of the answer.
- Ask for what someone who works with these documents would put side by side, not for a puzzle.
{SHORT_ASK}"""
RECIPE_BLOCKS = {
    "longtail": LONGTAIL_BLOCK,
    "linked": LINKED_BLOCK,
    "breadth": BREADTH_BLOCK,
    "depth": DEPTH_BLOCK,
    "full_text": FULL_TEXT_BLOCK,
    "joined": JOINED_BLOCK,
}
"""The block an effort-designed candidate's recipe adds; any other recipe gets EFFORT_BLOCK."""
LEVERS = "newest_vs_stale|primary_exact|linked_pages|complete_list|long_tail_source|none"

WRITE_PROMPT = """You write one question for WebBench, a benchmark that compares web search and research tools.
Good questions are CHALLENGING BUT SMART: a real person would ask them, they need the live web (not memory),
and more effort pays off, so a stronger tool or a higher effort tier should answer them better.

Write a {tool} question.
- search: ONE question a real person would type or ask, at most 25 words, asking for one thing. Its answer is a specific
  fact, figure, name, date or short list. No multi-part questions.
- research: a task a professional would hand to a research agent, 1-3 sentences. It needs several sources: a comparison,
  a set or table, a synthesis, or reconciling figures that differ between sources. Its result is still checkable on the web.

Target category: {category}. Target freshness: {freshness}. Target difficulty: {difficulty}. Reference date: {reference_date}.
- fresh: the correct answer is the current state as of the reference date, ideally something that changed recently while
  an older value is still published elsewhere (a stale index then gives the old value).
- evergreen: the answer is stable; build it from lasting facts on the page (who, what, where, history, specifications).
- easy: one lookup of a well-known fact. medium: one specific lookup on a less-known entity, or with a constraint.
  hard: an extra hop, a constraint, a set, or evidence that is scattered or very recent.

Rules:
- Never state or imply the answer, or the new value, in the question. A premise may name the organisation and the role,
  not the change ("who now leads finance at X?", not "since Y became CFO of X...").
- It must make sense as of the reference date; anchor time naturally where needed ("as of this week", "in November 2026").
- The page below must support the premise and at least the key part of the answer.
- Public figures and organisations only. English. Don't mention "the page", "the article" or "the source".
- Ask what someone who cares about this topic would actually want to know, not minutiae only this page would mention
  (no "what weight / which figure in the appendix" trivia).
- If the page can't support a good question for this category, set "skip": true.
{style}
The change it is built from: {title} ({event_date}) {url}
Page text:
<<<
{page}
>>>

Reply with JSON only: {{"query": "...", "freshness": "fresh|evergreen", "difficulty": "easy|medium|hard",
"why_challenging": "one sentence", "lever": "{levers}", "skip": false, "skip_reason": ""}}
lever: the main thing that makes a quick search fail (pick one)."""


def style_examples(cand: Candidate, exemplars: Exemplars) -> list[tuple[str, str]]:
    """Up to three exemplars of the candidate's style, drawn with the candidate id as the seed."""
    pool = exemplars.get(cand["style_source"] or "") or []
    return random.Random(cand["cid"]).sample(pool, min(EXEMPLARS_PER_PROMPT, len(pool)))


def style_block(cand: Candidate, examples: list[tuple[str, str]], designs: Mapping[str, str] = RECIPE_BLOCKS) -> str:
    """The style block (when the candidate has a style) and its recipe's lines from `designs` (when it is
    effort-designed)."""
    block = ""
    if cand["style_source"]:
        shown = "\n".join(f"- {q[:EXEMPLAR_CHARS]}" for _, q in examples) or "(no examples: follow the description)"
        block = STYLE_BLOCK.format(desc=STYLES[cand["tool"]][cand["style_source"]], examples=shown)
    if cand["effort_design"]:
        block += designs.get(cand["recipe"] or "", EFFORT_BLOCK)
    return block


def write_prompt(cand: Candidate, page: str, style: str) -> str:
    """The full writer prompt for one candidate and its page."""
    e = cand["event"]
    return WRITE_PROMPT.format(
        tool=cand["tool"],
        category=cand["category"],
        freshness=cand["freshness"],
        difficulty=cand["difficulty"],
        reference_date=cand["reference_date"],
        title=e["title"],
        event_date=e["event_date"],
        url=e["url"],
        page=page,
        style=style,
        levers=LEVERS,
    )


async def write(llm: Asker, cand: Candidate, page: str, style: str) -> Json:
    """The writer's parsed reply: the question, its freshness, difficulty, lever, or a skip."""
    family = cand["writer_family"]
    return parse_json(await llm.ask(family, WRITERS[family], write_prompt(cand, page, style), "write"))
