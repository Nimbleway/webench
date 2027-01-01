"""What filled the model's context: the tokens each web result added, by what the call was for."""

import math
from collections.abc import Sequence
from typing import Literal

from webench.explain.models import ExplainAnswer, ExplainCall
from webench.models import Record

TokenKind = Literal["search", "page", "paging", "polling", "other"]
PAGE_METHODS = frozenset({"extract", "browse"})


class NewTokens(Record):
    """Result tokens per answer, over the answers whose every call has a count. A result counts once, when it arrives,
    not again each time the model rereads it. The kinds add up to ``total``."""

    answers: int
    left_out: int  # answers with a result of unknown size
    search: float
    page: float
    paging: float
    polling: float  # a finished job's result included, when a status check returned it
    other: float  # research and other methods, and what failed or refused calls returned
    markup: float | None  # None: some page's markup wasn't counted, so it is still in the kinds above
    total: float


def _kind(call: ExplainCall) -> TokenKind:
    if call.role == "page":
        return "paging"
    if call.role == "poll":
        return "polling"
    if call.status != "ok":
        return "other"
    ran = call.method or call.tool
    if ran == "search":
        return "search"
    return "page" if ran in PAGE_METHODS else "other"


def is_page_text(call: ExplainCall) -> bool:
    """Its result is the text of a page, where link and image markup is worth counting."""
    return _kind(call) in ("page", "paging")


def new_tokens(answers: Sequence[ExplainAnswer]) -> NewTokens | None:
    """None when no answer with a web call has every result counted."""
    counted = [answer for answer in answers if all(call.result_tokens is not None for call in answer.calls)]
    calls = [call for answer in counted for call in answer.calls]
    if not calls:
        return None
    split_markup = all(call.markup_tokens is not None for call in calls if is_page_text(call))
    sums: dict[TokenKind, list[int]] = {"search": [], "page": [], "paging": [], "polling": [], "other": []}
    for call in calls:
        markup = (call.markup_tokens or 0) if split_markup else 0
        sums[_kind(call)].append((call.result_tokens or 0) - markup)
    n = len(counted)
    return NewTokens(
        answers=n,
        left_out=len(answers) - n,
        search=sum(sums["search"]) / n,
        page=sum(sums["page"]) / n,
        paging=sum(sums["paging"]) / n,
        polling=sum(sums["polling"]) / n,
        other=sum(sums["other"]) / n,
        markup=math.fsum(call.markup_tokens or 0 for call in calls) / n if split_markup else None,
        total=math.fsum(call.result_tokens or 0 for call in calls) / n,
    )
