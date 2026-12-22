"""Reading search results out of a direct vendor's JSON body: every direct vendor's response is a list of rows,
somewhere in the body, each with a title, a URL and some text."""

from typing import Any

from webench.vendors.models import SearchResult
from webench.vendors.ports import HttpResponse

Found = tuple[HttpResponse, list[SearchResult]]
"""The HTTP response, and the results read from it."""


def rows_at(body: Any, *path: str) -> list[dict[str, Any]]:
    """The JSON objects in the list at ``path`` (keys, outermost first); none when the body has no list there."""
    node = body
    for key in path:
        node = node.get(key) if isinstance(node, dict) else None
    return [row for row in node if isinstance(row, dict)] if isinstance(node, list) else []


def search_results(rows: list[dict[str, Any]], url: str, *content: str) -> list[SearchResult]:
    """Each row as a ``SearchResult``: its ``title``, its ``url`` field, and the first non-empty ``content`` field."""
    return [
        SearchResult(
            title=row.get("title") or "",
            url=row.get(url) or "",
            content=next((text for field in content if (text := row.get(field))), ""),
        )
        for row in rows
    ]
