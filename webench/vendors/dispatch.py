"""Exactly one search, through WebRouter or (on ``config.DIRECT_SEARCH``) direct HTTP. Research submits a job
instead (``webrouter.submit_research``), so the runner can record it before waiting."""

from webench.config import DIRECT_SEARCH, VendorConfig
from webench.models import ResultsAs
from webench.vendors.models import VendorOutput
from webench.vendors.ports import HttpClient, Router
from webench.vendors.prices import PriceFor


async def search_vendor(
    config: VendorConfig,
    query: str,
    *,
    router: Router,
    http: HttpClient,
    price_for: PriceFor,
    results_as: ResultsAs = "page_starts",
) -> VendorOutput:
    """Exactly one search: WebRouter, or ``direct`` on firecrawl, jina, brightdata and oxylabs. With ``results_as``
    ``server_reply``, the output also holds the server's reply with its results."""
    from webench.vendors import direct, webrouter

    if config.vendor in DIRECT_SEARCH:
        found = await direct.search(config, query, http=http, price_for=price_for)
        return await webrouter.with_server_reply(found, query, results_as)
    return await webrouter.search(config, query, router, results_as)
