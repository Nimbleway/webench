"""One async call per vendor and tool, returning one ``VendorOutput`` shape.

Through WebRouter for every vendor it serves; direct HTTP only for search on ``config.DIRECT_SEARCH``.
"""

from webench.vendors.dispatch import search_vendor
from webench.vendors.models import SearchResult, VendorOutput
from webench.vendors.ports import HttpClient, HttpResponse, ResearchJob, Router
from webench.vendors.prices import PriceFor, price_for

__all__ = [
    "HttpClient",
    "HttpResponse",
    "PriceFor",
    "ResearchJob",
    "Router",
    "SearchResult",
    "VendorOutput",
    "price_for",
    "search_vendor",
]
