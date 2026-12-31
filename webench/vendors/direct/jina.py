"""Jina's search API (``s.jina.ai``), asked for JSON without page content."""

from urllib.parse import quote_plus

from webench.vendors.direct.parsing import Found, rows_at, search_results
from webench.vendors.ports import HttpClient

KEYS = ("JINA_API_KEY",)


async def search(query: str, max_results: int, env: dict[str, str], http: HttpClient) -> Found:
    response = await http.get(
        f"https://s.jina.ai/?q={quote_plus(query)}",
        headers={
            "Authorization": f"Bearer {env['JINA_API_KEY']}",
            "Accept": "application/json",
            "X-Respond-With": "no-content",
        },
    )
    response.raise_for_status()
    return response, search_results(rows_at(response.json(), "data"), "url", "description", "content", date="date")
