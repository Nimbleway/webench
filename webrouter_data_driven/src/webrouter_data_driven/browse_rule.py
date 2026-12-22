"""The browse rule: when the tool table's extract should be browse, for a router built with ``browse=True``.

The table sends a request to extract whenever its URL is not a site's root. That misroutes a request to find
something by using a site, from its root or a section ("open https://cpsc.gov/Recalls and find the recall for X").
The rule turns extract into browse when the request has a find or look-up intent, asks to use the site's search,
filters or menu, or words an action on the page, and its URL is a site's root or a short section path. A leaf
page (a long slug, an id, ``.html``) and a file (``.pdf``, ``.xlsx``) stay extract.
"""

from __future__ import annotations

from webrouter_data_driven import stage2_patterns as p
from webrouter_data_driven.patterns import ROOT_PATH_RE, UI_ACTION_RE


def url_scope(text: str) -> str:
    """Where the text's URL points: ``none``, ``site`` (its root), ``section``, ``page`` or ``file``."""
    found = p.OVR_URL_RE.search(text)
    if not found:
        return "none"
    path, query = (found.group("path") or "").rstrip(".,)"), found.group("query") or ""
    if p.OVR_FILE_RE.search(path) or p.OVR_FILE_RE.search(query):
        return "file"
    if ROOT_PATH_RE.match(path):
        return "site"
    segments = [segment for segment in path.strip("/").split("/") if segment]
    last = segments[-1] if segments else ""
    leaf = (
        p.OVR_LEAF_EXT_RE.search(last)
        or len(p.OVR_SEPARATORS_RE.findall(last)) >= 3
        or p.OVR_LONG_NUMBER_RE.search(path)
        or len(segments) >= 4
        or bool(query)
    )
    return "page" if leaf else "section"


def browse_rule(text: str, url: str | None = None) -> bool:
    """Whether the table's extract should be browse: find something by using a site, from its root or a section.

    ``url`` is the page browse would start from, when the caller screened the text's URLs: its scope is read
    instead of the text's first URL, so a URL the call may not read never decides it.
    """
    intent = (p.OVR_NAV_RE.search(text) and p.OVR_SITE_CUE_RE.search(text)) or p.OVR_USE_SITE_RE.search(text)
    return bool(intent or UI_ACTION_RE.search(text)) and url_scope(url or text) in ("site", "section")
