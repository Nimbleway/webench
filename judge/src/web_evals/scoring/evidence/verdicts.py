"""What the verifier's report may claim: its verdicts checked against the URLs the answer gives, the pages the
blocklist withholds and the pages the verifier's own web calls saw."""

from __future__ import annotations

import re
import string
from typing import Any

from web_evals.clients.evidence.blocklist import is_blocked
from web_evals.scoring.evidence.evidence_report import ReportCitation, ReportHallucination, ReportVerification

# A URL in a text: up to whitespace, a quote or a closing bracket other than ``)``, which a URL may hold
# (``/wiki/Python_(programming_language)``); ``_trimmed`` drops what follows it in prose.
_URL = re.compile(r"(?:https?://|www\.)[^\s<>\"'`\]}]+")
_TRAILING = ".,;:!?"
_LABEL = r"[a-z0-9]+(?:(?:-+|_)[a-z0-9]+)*"
_TOP_LABEL = r"[a-z][a-z0-9-]*[a-z0-9]"
_HOST = rf"(?:{_LABEL}\.)+{_TOP_LABEL}"
_FOREIGN = r"[^\W\d_\x00-\x7f]"  # a letter outside ASCII
_PATH = r"(?:[a-z0-9_.%!$&+=:@/?#-]|~(?!~))*"
# A link in prose (group 1), with or without a scheme, whatever text touches it. It is read as ASCII, since the words
# of a language without spaces may touch it; a host in another script counts only where no ASCII host is found. A host
# without a scheme never starts inside another one: that would name another site, and take quadratic time.
_LINK = re.compile(
    rf"""
    (?: (?<![a-z0-9@]) (?<![a-z0-9][._-]) (?<!--) (?:[0-9]+\.)*  # a list number is no part of the host
      | (?=https?://|{_FOREIGN}) )
    ( (?: https?:// (?:[a-z0-9_.%:+-]+@)? (?: {_HOST} | \w[\w.-]* )
        | (?![0-9]{{1,2}}\.|[0-9]+\.[0-9])  # "1.Gold" is a list number and a word, "163.com" a host
          (?: {_HOST} | (?:{_LABEL}|{_FOREIGN})\.(?>{_TOP_LABEL}|{_FOREIGN}{{2,}})(?!\.\w) ) )
      (?: \.?(?::[0-9]+)?[/?#]{_PATH} )? )
    (?: [\w*%~-]+[/?&=#]{_PATH} )*  # a path going on after "*" or another script: an address in it is no link
    """,
    re.IGNORECASE | re.VERBOSE,
)
def _trimmed(url: str) -> str:
    """``url`` without trailing punctuation or a ``)`` it doesn't open (``(see https://a.example/x).``)."""
    while True:
        url = url.rstrip(_TRAILING)
        if url.endswith(")") and url.count(")") > url.count("("):
            url = url[:-1]
            continue
        return url


def url_key(url: str) -> str:
    """``url`` normalised for comparison: no scheme, ``www.``, fragment or trailing slash; the host lowercase, the rest
    as written (paths and ids are case-sensitive on many hosts)."""
    u = str(url or "").strip().split("#")[0]
    for prefix in ("https://", "http://"):
        if u[: len(prefix)].lower() == prefix:
            u = u[len(prefix) :]
            break
    host, sep, rest = u.partition("/")
    host, qsep, query = host.partition("?")
    u = host.lower() + qsep + query + sep + rest
    return u.removeprefix("www.").rstrip("/")


def urls_in(text: str) -> set[str]:
    """The normalised URLs (``url_key``) in ``text`` (an answer, a search result, a page), JSON-escaped slashes
    included."""
    return {url_key(_trimmed(m.group())) for m in _URL.finditer(text.replace("\\/", "/"))}


def checked_verification(
    verification: ReportVerification,
    *,
    answer: str,
    seen: set[str],
    opened: set[str],
    web_calls: bool,
    answer_cited_only: bool,
) -> ReportVerification:
    """The verifier's report with every rule here applied, in order: what rests on a blocked page taken out
    (``withhold_blocked``), verdicts on pages its web calls never ``seen`` or ``opened``, or every verdict when it made
    no ``web_calls`` at all, made unclear (``flag_unseen_evidence``), then, when the version counts only the answer's
    own citations (``answer_cited_only``), checks of other URLs moved aside (``split_citation_checks``)."""
    checked = flag_unseen_evidence(withhold_blocked(verification), seen, opened, web_calls=web_calls)
    return split_citation_checks(checked, answer) if answer_cited_only else checked


def split_citation_checks(verification: ReportVerification, answer: str) -> ReportVerification:
    """Keep as citation checks only URLs the answer itself gives; move the rest to
    ``independent_checks``. A verifier that looks up a source the answer names but never links
    must not make that page count as the answer's citation (answers with every URL
    removed still scored 9-10 on sources_cited)."""
    given = urls_in(answer)
    kept: list[ReportCitation] = []
    moved: list[ReportCitation] = []
    for check in verification.citation_checks:
        key = url_key(check.url)
        (kept if key and key in given else moved).append(check)
    update: dict[str, Any] = {"citation_checks": kept}
    if moved:
        update["independent_checks"] = moved
    return verification.model_copy(update=update)


def _links_in(value: Any) -> list[str]:
    """The links (``_LINK``) anywhere in ``value``'s text, read with JSON-escaped slashes and line breaks as plain
    ones and any other backslash as a slash, as ``is_blocked`` reads it."""
    if isinstance(value, dict):
        value = list(value.items())
    if isinstance(value, list | tuple):
        return [link for part in value for link in _links_in(part)]
    text = _unescaped(str(value))
    if "." not in text and "://" not in text:
        return []
    return [link for match in _LINK.finditer(text) if (link := _read_link(match[1]))]


def _unescaped(text: str) -> str:
    """Read JSON-ish backslash spellings in verifier prose without regex backtracking on long runs."""
    if "\\" not in text:
        return text
    pieces: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] != "\\":
            pieces.append(text[i])
            i += 1
            continue
        j = i
        while j < n and text[j] == "\\":
            j += 1
        if text[j : j + 5].casefold() == "u002f":
            pieces.append("/")
            i = j + 5
        elif j < n and text[j] == "/":
            pieces.append("/")
            i = j + 1
        elif j < n and text[j] in "nrt":
            pieces.append("\n")
            i = j + 1
        else:
            pieces.append(" ")
            i = j
    return "".join(pieces)


def _read_link(text: str) -> str | None:
    """A link candidate from prose, or ``None`` for file names and status text that only look like bare hosts."""
    link = text.rstrip(string.punctuation)
    if re.match(r"https?://|www\.", link, re.IGNORECASE) or any(mark in link for mark in "/?#"):
        return link
    if is_blocked(link):
        return link
    return None


def _rests_on_blocked(item: Any) -> bool:
    """Whether a finding or a summary rests on a blocked page: the links in its ``evidence_url`` decide when it gives
    any, else every link it names."""
    found = item.model_dump() if isinstance(item, ReportHallucination) else item
    evidence = found.get("evidence_url") if isinstance(found, dict) else None
    links = _links_in(evidence) if evidence is not None else []
    if not links:
        links = _links_in(found)
    return bool(links) and all(is_blocked(link) for link in links)


def withhold_blocked(verification: ReportVerification) -> ReportVerification:
    """Take out of the verdicts what rests on a page the blocklist keeps the verifier from reading.

    A citation check of a blocked URL moves to ``blocked_citations``: it is neither support nor a failure, so the
    citation counts as one the verifier did not check, as if past its budget of cited URLs. A hallucination, a missed
    item or a wrongly included one that rests on a blocked page moves to its own ``blocked_`` list: a page the verifier
    could not read can't show what the answer made up or left out. One that names a blocked page but gives another as
    its evidence stays. A summary naming a blocked page moves to ``blocked_summary``. (Claims judged on a blocked URL
    turn unverifiable in ``flag_unseen_evidence``: the verifier never saw it.)"""
    checks = verification.citation_checks
    update: dict[str, Any] = {}
    if blocked_citations := [c for c in checks if is_blocked(c.url)]:
        update["citation_checks"] = [c for c in checks if not is_blocked(c.url)]
        update["blocked_citations"] = blocked_citations
    for key in ("hallucinations", "missed_items", "wrongly_included_items"):
        items = getattr(verification, key)
        if blocked := [item for item in items if _rests_on_blocked(item)]:
            update[key] = [item for item in items if not _rests_on_blocked(item)]
            update[f"blocked_{key}"] = blocked
    if _rests_on_blocked(verification.summary):
        update["summary"], update["blocked_summary"] = None, verification.summary
    return verification.model_copy(update=update)


def flag_unseen_evidence(
    verification: ReportVerification, seen: set[str], opened: set[str], *, web_calls: bool
) -> ReportVerification:
    """Verdicts the verifier's own web calls can't back are not evidence. A claim judged supported or contradicted on
    an ``evidence_url`` it never searched up or opened becomes ``unverifiable`` (``verifier_verdict`` keeps what it
    said); a citation check of a page it never opened becomes unclear (``supports: None``). With no ``web_calls`` at
    all, every such claim becomes ``unverifiable``, with an evidence URL or without: nothing was looked up."""
    claims = []
    for claim in verification.claims:
        url = claim.evidence_url
        unseen = not web_calls or bool(url and url_key(url) not in seen)
        if claim.verdict in ("supported", "contradicted") and unseen:
            claim = claim.model_copy(
                update={"verdict": "unverifiable", "verifier_verdict": claim.verdict, "evidence_url_unseen": True}
            )
        claims.append(claim)
    checks = []
    for check in verification.citation_checks:
        if check.supports is not None and url_key(check.url) not in opened:
            check = check.model_copy(update={"supports": None, "verifier_supports": check.supports, "unopened": True})
        checks.append(check)
    return verification.model_copy(update={"claims": claims, "citation_checks": checks})
