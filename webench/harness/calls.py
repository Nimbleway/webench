"""One web call as the harness proxy logs it, read back by the session that ran it. Free of the MCP library, so
reading a run's calls doesn't import it."""

from typing import Any

from pydantic import Field

from webench.models import Record

NOT_OFFERED = "not offered"  # the error of a call to a tool the proxy doesn't serve: never sent


class CallRecord(Record):
    """One call the agent made, as the proxy logs it."""

    tool: str
    args: dict[str, Any]
    price_usd: float | None = 0.0  # None: not known (raised after it was sent, or a job started unpriced)
    how: str | None = None
    flagged: bool = False
    provider: str | None = None
    method: str | None = None
    mode: str | None = None
    job_id: str | None = None
    handle: str | None = None  # a WebRouter job's handle, on its start and its settlement
    seconds: float = 0.0
    started: float | None = None  # when it was sent, on ``time.monotonic``, which every process of a machine shares
    error: str | None = None  # the call never got a result: refused as not offered, or the upstream raised
    is_error: bool = False  # the upstream answered with an error result
    refused: bool = False  # over the budget: not sent
    would_cost_usd: float | None = None  # a refused call's price
    dropped_args: list[str] = Field(default_factory=list)
    spent_usd: float = 0.0  # the question's web spend after this call
    attempts: list[dict[str, Any]] | None = None  # WebRouter's attempts at the call, as its decision lists them
    call_id: str | None = None  # the same on a sent call's two records; None on a call never sent
    result_chars: int | None = None  # of the text the agent was given; None in logs from before it was counted
    markup_chars: int | None = None  # of those, images and link addresses in Markdown
    in_flight: bool = False  # logged before the call was sent: what it counts as if no record with its result follows
