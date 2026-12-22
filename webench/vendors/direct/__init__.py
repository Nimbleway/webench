"""Search on the vendors WebRouter can't search yet, over HTTP; each moves to WebRouter once it serves them.

One module per vendor holds its request and its key names. ``raw`` is the response JSON,
and the cost is the config's own ``price_usd``, else WebRouter's list price, marked ``estimated`` (``None`` when
neither has one).
"""

import os
import time
from collections.abc import Awaitable, Callable, Mapping
from types import MappingProxyType

from webench.config import VendorConfig
from webench.vendors.direct import brightdata, firecrawl, jina, oxylabs
from webench.vendors.direct.parsing import Found
from webench.vendors.errors import VendorFailure
from webench.vendors.models import VendorOutput
from webench.vendors.ports import HttpClient
from webench.vendors.prices import PriceFor

Request = Callable[[str, int, dict[str, str], HttpClient], Awaitable[Found]]
"""``(query, max results, the vendor's env values, http) -> Found``: one direct vendor's search."""

REQUESTS: Mapping[str, Request] = MappingProxyType(
    {"firecrawl": firecrawl.search, "jina": jina.search, "brightdata": brightdata.search, "oxylabs": oxylabs.search}
)
KEYS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"firecrawl": firecrawl.KEYS, "jina": jina.KEYS, "brightdata": brightdata.KEYS, "oxylabs": oxylabs.KEYS}
)
"""The env names each direct vendor's request reads, all of them needed."""

_DEFAULT_MAX_RESULTS = 10

__all__ = ["KEYS", "REQUESTS", "Request", "search"]


def _env(vendor: str) -> dict[str, str]:
    if missing := [name for name in KEYS[vendor] if not os.environ.get(name)]:
        raise VendorFailure("ours", "config", message=f"{vendor}: {', '.join(missing)} isn't set")
    return {name: os.environ[name] for name in KEYS[vendor]}


async def search(config: VendorConfig, query: str, *, http: HttpClient, price_for: PriceFor) -> VendorOutput:
    """One search on a direct vendor, its results cut to ``max_results``. VendorFailure when it isn't one, or when
    its keys aren't set."""
    if (request := REQUESTS.get(config.vendor)) is None:
        raise VendorFailure("ours", "config", message=f"{config.vendor} isn't a direct search vendor")
    max_results = int(config.params.get("max_results", _DEFAULT_MAX_RESULTS))
    started = time.monotonic()
    response, results = await request(query, max_results, _env(config.vendor), http)
    latency = time.monotonic() - started
    cost = config.price_usd if config.price_usd is not None else price_for(config)
    return VendorOutput(
        vendor=config.vendor,
        tool="search",
        results=results[:max_results],
        raw=response.json(),
        cost_usd=cost,
        cost_source="estimated" if cost is not None else None,
        latency_s=latency,
    )
