"""How long each question took a vendor: what a router needs to know which answers come within a time limit."""

import math
from collections.abc import Sequence

from webench.models import Response


def arrivals(asked: Sequence[Response]) -> tuple[float | None, ...] | None:
    """How many seconds each of ``asked`` took the vendor, in rising order; None, last, for one it never answered."""
    if not asked:
        return None
    seconds = sorted(
        sum(step.latency_s for step in answer.steps if step.kind == "vendor") if answer.status == "ok" else math.inf
        for answer in asked
    )
    return tuple(None if math.isinf(took) else round(took, 2) for took in seconds)
