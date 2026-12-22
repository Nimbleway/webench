"""What the search-or-research model (:mod:`.stage2`) reads in a request's text, each a short string.

Like :mod:`.features`, every feature is a regular expression or a count over the text, copied from the code the
model was trained with; the expressions live in :mod:`.stage2_patterns` and :mod:`.patterns`. The model names the
features it reads, and a release naming one this version cannot compute is refused.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from webrouter_data_driven import stage2_patterns as p
from webrouter_data_driven.features import plural, ui_action, url_target, verb
from webrouter_data_driven.patterns import PLURAL_RE, VERB_RE, WH_RE


def _yes(pattern: object, text: str) -> str:
    return "yes" if pattern.search(text) else "no"  # type: ignore[attr-defined]


def url(text: str) -> str:
    """Where the page is in the text: the whole text is a URL (``bare``), a URL in it (``in_query``), or none."""
    if p.BARE_URL_RE.match(text):
        return "bare"
    return "in_query" if p.URL_RE.search(text) else "none"


def has_url(text: str) -> str:
    return "no" if url(text) == "none" else "yes"


def time_span(text: str) -> str:
    """No year, one year, or a span of years."""
    if p.YEAR_RANGE_RE.search(text) or len(set(p.YEARS_RE.findall(text))) >= 2:
        return "range"
    return "year" if p.YEAR_RE.search(text) else "none"


def fanout(text: str) -> str:
    """Many items wanted, and whether one page holds them: from a URL or not."""
    if not (PLURAL_RE.search(text) or p.COLLECTION_RE.search(text)):
        return "one"
    return "many_no_url" if url(text) == "none" else "many_url"


def output(text: str) -> str:
    """What comes back: a report, a table, named fields, or a plain answer."""
    for name, pattern in (("report", p.REPORT_RE), ("table", p.TABLE_RE), ("fields", p.FIELDS_RE)):
        if pattern.search(text):
            return name
    return "answer"


def verb_any(text: str) -> str:
    """Like :func:`~.features.verb`, but the first clause anywhere in the text that opens with an instruction."""
    first = verb(text)
    if first != "other":
        return first
    clauses = [(clause or "").strip() for clause in p.CLAUSE_RE.split(text)]
    for clause in clauses:
        if len(clause.split()) >= 2:
            for name, pattern in VERB_RE:
                if pattern.match(clause):
                    return name
    return "question" if any(WH_RE.match(clause) for clause in clauses) else "other"


def question_type(text: str) -> str:
    """For a question: a single fact (``factoid``) or an explanation (``explanatory``); ``none`` otherwise."""
    if p.EXPLAIN_RE.match(text):
        return "explanatory"
    return "factoid" if WH_RE.match(text) or text.rstrip().endswith("?") else "none"


def kw_vertical(text: str) -> str:
    """The one vertical whose keywords appear, ``none``, or ``mixed`` when several do."""
    hits = [vertical for vertical, pattern in p.KEYWORD_RE.items() if pattern.search(text)]
    return hits[0] if len(hits) == 1 else "none" if not hits else "mixed"


def length(text: str) -> str:
    words = len(text.split())
    return "short" if words <= 12 else "medium" if words <= 40 else "long"


def multi_part(text: str) -> str:
    """More than one thing asked: several questions or sentences."""
    parts = len([part for part in p.SENTENCE_SPLIT_RE.split(text) if len(part.split()) > 2])
    return "yes" if text.count("?") >= 2 or parts >= 3 else "no"


def domain_mention(text: str) -> str:
    """A site named by its domain, with no full URL."""
    return "yes" if p.DOMAIN_RE.search(text) and "http" not in text else "no"


def entities(text: str) -> str:
    """Named things and numbers mentioned: how specific the request is."""
    found = len(p.CAP_RE.findall(text)) + len(p.NUM_RE.findall(text))
    return "0" if found == 0 else "1-2" if found <= 2 else "3-5" if found <= 5 else "6+"


def topic(text: str) -> str:
    return next((name for name, pattern in p.TOPIC_RE if pattern.search(text)), "other")


def answer_type(text: str) -> str:
    """The shape of the answer: an explanation, a list, a number, a date, a named thing, yes or no."""
    for name, pattern in (
        ("explanation", p.ANSWER_EXPLAIN_RE),
        ("list", p.LIST_RE),
        ("number", p.NUMBER_RE),
        ("date", p.DATE_RE),
        ("entity", p.ENTITY_RE),
    ):
        if pattern.search(text):
            return name
    return "yes_no" if p.YESNO_RE.match(text) else "other"


def constraints(text: str) -> str:
    found = len(p.CONSTRAINT_RE.findall(text))
    return "0" if found == 0 else "1" if found == 1 else "2+"


def n_fields(text: str) -> str:
    """How many fields the longest list of asked-for fields names."""
    best = 0
    for found in p.FIELD_LIST_RE.finditer(text):
        best = max(best, len(p.FIELD_SPLIT_RE.split(found.group(1) or found.group(2) or "")))
    return "0" if best <= 1 else "2" if best == 2 else "3+"


def sentences(text: str) -> str:
    found = len([part for part in p.SENTENCE_END_RE.split(text.strip()) if len(part.split()) > 2])
    return "1" if found <= 1 else "2" if found == 2 else "3+"


def words(text: str) -> str:
    found = len(text.split())
    return "<15" if found < 15 else "<30" if found < 30 else "<60" if found < 60 else "60+"


def _match(pattern: object) -> Callable[[str], str]:
    return lambda text: _yes(pattern, text)


STAGE2_FEATURES: dict[str, Callable[[str], str]] = {
    "url": url,
    "has_url": has_url,
    "url_target": url_target,
    "page_ref": _match(p.PAGE_REF_RE),
    "site_ref": _match(p.SITE_REF_RE),
    "ui_action": ui_action,
    "commerce": _match(p.COMMERCE_RE),
    "fresh": _match(p.FRESH_RE),
    "time_span": time_span,
    "plural": plural,
    "fanout": fanout,
    "output": output,
    "verb": verb,
    "question_type": question_type,
    **{f"kw_{vertical}": _match(pattern) for vertical, pattern in p.KEYWORD_RE.items()},
    "kw_vertical": kw_vertical,
    "length": length,
    "multi_part": multi_part,
    "verb_any": verb_any,
    "conversational": _match(p.CONVERSATIONAL_RE),
    "task_steps": _match(p.STEPS_RE),
    "topic": topic,
    "answer_type": answer_type,
    "constraints": constraints,
    "source_req": _match(p.SOURCE_REQ_RE),
    "domain_mention": domain_mention,
    "recency": _match(p.RECENT_RE),
    "entities": entities,
    "n_fields": n_fields,
    "date_range": _match(p.DATE_RANGE_RE),
    "table_ask": _match(p.TABLE_ASK_RE),
    "each_every": _match(p.EACH_EVERY_RE),
    "hops": lambda text: str(min(len(p.HOP_RE.findall(text)), 2)),
    "single_fact": lambda text: _yes(p.SINGLE_FACT_RE, text.strip()),
    "sentences": sentences,
    "words": words,
}
"""Every feature the model may name, by the name it uses."""


def featurize_stage2(text: str, names: Sequence[str]) -> dict[str, str]:
    """``text``'s value for each feature in ``names``."""
    return {name: STAGE2_FEATURES[name](text) for name in names}
