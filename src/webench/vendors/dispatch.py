"""Exactly one search, through WebRouter or (on ``config.DIRECT_SEARCH``) direct HTTP. Research submits a job
instead (``webrouter.submit_research``), so the runner can record it before waiting."""

from webench.config import DIRECT_SEARCH, VendorConfig
from webench.vendors.models import VendorOutput
from webench.vendors.ports import HttpClient, Router
from webench.vendors.prices import PriceFor


async def search_vendor(
    config: VendorConfig, query: str, *, router: Router, http: HttpClient, price_for: PriceFor
) -> VendorOutput:
    """Exactly one search: WebRouter, or ``direct`` on firecrawl, jina, brightdata and oxylabs."""
    from webench.vendors import direct, webrouter

    if config.vendor in DIRECT_SEARCH:
        return await direct.search(config, query, http=http, price_for=price_for)
    return await webrouter.search(config, query, router)
