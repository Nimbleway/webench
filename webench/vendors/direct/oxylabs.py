"""Oxylabs' realtime API, with its parsed Google search source."""

from webench.vendors.direct.parsing import Found, rows_at, search_results
from webench.vendors.ports import HttpClient

KEYS = ("OXYLABS_USERNAME", "OXYLABS_PASSWORD")


async def search(query: str, max_results: int, env: dict[str, str], http: HttpClient) -> Found:
    response = await http.post(
        "https://realtime.oxylabs.io/v1/queries",
        json={"source": "google_search", "query": query, "parse": True},
        auth=(env["OXYLABS_USERNAME"], env["OXYLABS_PASSWORD"]),
    )
    response.raise_for_status()
    first = (rows_at(response.json(), "results") or [{}])[0]
    return response, search_results(rows_at(first, "content", "results", "organic"), "url", "desc")
