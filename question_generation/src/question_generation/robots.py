"""What a site's robots.txt lets this package read, and how fast (RFC 9309).

The standard library's reader takes the first rule that matches and no ``*`` or ``$`` in a path, so it would open pages
a site closes.
"""

import re
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

import httpx

AGENT = "webbenchresearch"
"""Our name in ``feeds.UA``, as a robots.txt would write it."""
NO_ACCESS = frozenset({401, 403, 429})
"""Answers that refuse us the rules themselves; any other 4xx says the site has none."""


@dataclass(frozen=True)
class Robots:
    rules: tuple[tuple[str, bool], ...] = ()
    """Each path pattern, and whether it opens or closes the pages it matches."""
    delay_s: float = 0.0
    """The seconds to leave between two pages."""

    def allows(self, url: str) -> bool:
        """The longest matching pattern decides, an opening one before a closing one of the same length."""
        parts = urlsplit(url)
        path = unquote((parts.path or "/") + (f"?{parts.query}" if parts.query else ""))
        matching = [(len(pattern), opens) for pattern, opens in self.rules if _matches(pattern, path)]
        return max(matching)[1] if matching else True


CLOSED = Robots(rules=(("/", False),))


def _matches(pattern: str, path: str) -> bool:
    pieces = [re.escape(piece) for piece in re.split(r"\*+", pattern.removesuffix("$"))]
    return re.match(".*".join(pieces) + ("$" if pattern.endswith("$") else ""), path, re.DOTALL) is not None


def parse(text: str) -> Robots:
    """The rules of every group that names us, else of every group for ``*``."""
    rules: dict[str, list[tuple[str, bool]]] = {AGENT: [], "*": []}
    delays = {AGENT: 0.0, "*": 0.0}
    named: set[str] = set()
    group: list[str] = []
    naming = False
    for line in text.lstrip("\ufeff").splitlines():
        field, _, value = (part.strip() for part in line.split("#")[0].partition(":"))
        field = field.lower()
        if field == "user-agent":
            group = [*group, value.lower()] if naming else [value.lower()]
            named.update(group)
            naming = True
            continue
        if field in ("allow", "disallow", "crawl-delay"):
            naming = False
        for agent in rules.keys() & set(group):
            if field in ("allow", "disallow") and value:
                rules[agent].append((unquote(value), field == "allow"))
            elif field == "crawl-delay" and re.fullmatch(r"\d+(\.\d+)?", value):
                delays[agent] = float(value)
    ours = AGENT if AGENT in named else "*"
    return Robots(rules=tuple(rules[ours]), delay_s=delays[ours])


def read(response: httpx.Response) -> Robots:
    """The rules a site answered with: open when it has none, closed when it doesn't let us see them."""
    if response.is_success:
        return parse(response.text)
    return Robots() if response.is_client_error and response.status_code not in NO_ACCESS else CLOSED
