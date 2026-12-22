"""Bright Data's request API, fetching Google's results page as JSON."""

from urllib.parse import quote_plus

from webench.vendors.direct.parsing import Found, rows_at, search_results
from webench.vendors.ports import HttpClient

KEYS = ("BRIGHTDATA_API_TOKEN", "BRIGHTDATA_ZONE")


async def search(query: str, max_results: int, env: dict[str, str], http: HttpClient) -> Found:
    google = f"https://www.google.com/search?q={quote_plus(query)}&num={max_results}&brd_json=1"
    response = await http.post(
        "https://api.brightdata.com/request",
        json={"zone": env["BRIGHTDATA_ZONE"], "format": "raw", "url": google},
        headers={"Authorization": f"Bearer {env['BRIGHTDATA_API_TOKEN']}"},
    )
    response.raise_for_status()
    return response, search_results(rows_at(response.json(), "organic"), "link", "description")
