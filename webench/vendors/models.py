"""What one vendor call returns, in one shape for every vendor."""

from typing import Any

from pydantic import Field

from webench.models import CostSource, Record, Vertical


class SearchResult(Record):
    """One page a search returned."""

    title: str
    url: str
    content: str


class VendorOutput(Record):
    """What one vendor call returned, in one shape for every vendor."""

    vendor: str
    tool: Vertical
    results: list[SearchResult] = Field(default_factory=list)
    response: str | None = None
    citations: list[str] = Field(default_factory=list)
    raw: Any = None
    cost_usd: float | None = None
    cost_source: CostSource | None = None
    latency_s: float
    request_id: str | None = None
    server_reply: str | None = None
    """What WebRouter's MCP server replies with these results, when the run's answer writer reads that."""
