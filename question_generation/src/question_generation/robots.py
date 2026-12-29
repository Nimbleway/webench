"""What a site's robots.txt lets this package read, and how fast (RFC 9309).

The standard library's reader takes the first rule that matches and no ``*`` or ``$`` in a path, so it would open pages
a site closes.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

import httpx

AGENT = "webbenchresearch"
"""Our name in ``feeds.UA``, as a robots.txt would write it."""
PATHS = frozenset({"allow", "disallow"})
RULES = PATHS | {"crawl-delay"}
"""The fields that end a list of agents. Any other, such as ``sitemap``, belongs to no group."""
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
        matching = [(len(unquote(pattern)), opens) for pattern, opens in self.rules if _matches(pattern, path)]
        return max(matching)[1] if matching else True


CLOSED = Robots(rules=(("/", False),))


def _matches(pattern: str, path: str) -> bool:
    """Whether the pattern fits the path from its start. ``%24`` and ``%2A`` are the characters, not an end or a star.

    No regular expression: one made from a pattern with many stars can take hours on a path that doesn't fit.
    """
    first, *later = (unquote(piece) for piece in pattern.removesuffix("$").split("*"))
    if not path.startswith(first):
        return False
    end = len(first)
    for piece in later:
        start = path.find(piece, end)
        if start < 0:
            return False
        end = start + len(piece)
    if not pattern.endswith("$"):
        return True
    return path.endswith(later[-1]) if later else end == len(path)


def _rules(text: str) -> Iterator[tuple[tuple[str, ...], str, str]]:
    """Each line's field and value, with the agents its group names."""
    group: tuple[str, ...] = ()
    naming = False
    for line in text.lstrip("\ufeff").splitlines():
        field, _, value = (part.strip() for part in line.split("#")[0].partition(":"))
        field = field.lower()
        if field == "user-agent":
            agent = value.lower().partition("/")[0].rstrip()  # a name may carry a version
            group = (*group, agent) if naming else (agent,)
        naming = field == "user-agent" or (naming and field not in RULES)
        yield group, field, value


def parse(text: str) -> Robots:
    """The rules of every group that names us, else of every group for ``*``."""
    lines = list(_rules(text))
    agent = AGENT if any(AGENT in group for group, _, _ in lines) else "*"
    ours = [(field, value) for group, field, value in lines if agent in group]
    delays = [float(value) for field, value in ours if field == "crawl-delay" and re.fullmatch(r"\d+(\.\d+)?", value)]
    return Robots(
        rules=tuple((value, field == "allow") for field, value in ours if field in PATHS and value),
        delay_s=max(delays, default=0.0),
    )


def read(response: httpx.Response) -> Robots:
    """The rules a site answered with: open when it has none, closed when it doesn't let us see them."""
    if response.is_success:
        return parse(response.text)
    return Robots() if response.is_client_error and response.status_code not in NO_ACCESS else CLOSED
