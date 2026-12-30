"""Which mode of a search backend sends the request a benchmark measured it with.

A measured search ran as ``search(query, max_results=10, search_depth=<depth>, effort=<effort>)``, or with no
``search_depth`` for a backend measured without one. A backend's mode is the candidate a router is shown, so a
measured row ships under the mode whose request body matches that call's: :func:`measured_mode` finds it. The release
importer names modes with it. webench's method-table builder has its own copy (``webench/router/modes.py``); a test of
webench holds the two to the same answers.
"""

from __future__ import annotations

from typing import Any

from web_router.exceptions import WebRouterError
from web_router.providers._pinning import pinned_for, pinned_request
from web_router.types import SearchRequest

MEASURED: dict[str, Any] = {"query": "q", "max_results": 10}
"""What every measured search shared, besides its depth and effort."""

MEASURED_DEPTH = "fast"
"""The depth a row was measured at unless its ``call`` names another."""


def measured_body(provider: Any, depth: str | None, effort: str | None) -> Any:
    """What ``provider`` sends for the measured call at ``depth`` and ``effort``, in its own pin if it has one;
    ``None`` when it builds no payload, as an SDK-backed backend that implements only ``_search`` does, or refuses
    the measured effort, as a call would. The depth is not validated: a backend measured at a depth it ignores, such
    as Linkup, is still matched by its tier alone."""
    build = getattr(provider, "_build_payload", None)
    if build is None:
        return None
    try:
        provider.validate(pinned_for(provider, SearchRequest(**{**MEASURED, "effort": effort})))
        return build(pinned_for(provider, SearchRequest(**{**MEASURED, "search_depth": depth, "effort": effort})))
    except WebRouterError:
        return None


def mode_body(provider: Any, mode: str | None) -> Any:
    """What ``provider`` sends at ``mode``, its default (or its own pin) for none; ``None`` when it builds no payload,
    or refuses the mode as a call would -- the pin itself, or a field the pin sets that it does not accept, such as
    Linkup's ``search_depth``."""
    build = getattr(provider, "_build_payload", None)
    if build is None:
        return None
    try:
        request = pinned_for(provider, SearchRequest(**MEASURED))
        moded = pinned_request(provider, request, mode) if mode else request
        provider.validate(moded)
        return build(moded)
    except WebRouterError:
        return None


def canonical_mode(provider: Any, mode: str | None) -> str | None:
    """The spelling a router is shown ``mode`` under: ``None`` for none, or for one that sends the default's body."""
    if not mode or mode_body(provider, mode) == mode_body(provider, None):
        return None
    return str(pinned_request(provider, SearchRequest(**MEASURED), mode).mode)


def measured_mode(provider: Any, effort: str | None, depth: str | None = MEASURED_DEPTH) -> tuple[bool, str | None]:
    """Whether a mode of ``provider`` sends what the call measured at ``effort`` and ``depth`` sent, and which.

    The mode is ``None`` for the backend's default, otherwise its canonical spelling, the one a router is shown. Each
    candidate is validated as a call in it would be, so a tier at a depth the backend does not accept gives way to the
    tier alone, and an effort the backend takes as a pin is one too. A backend already pinned (``exa:exa-instant``)
    offers only itself: a chain does not expand its modes. ``(False, None)`` means no mode sends the measured request,
    so the measurement cannot be run as measured -- also when the backend builds no payload to compare, or refuses
    the measured call.
    """
    want = measured_body(provider, depth, effort)
    if want is None:
        return False, None
    if getattr(provider, "pinned", None):
        return (True, None) if mode_body(provider, None) == want else (False, None)
    tiers = getattr(provider, "tiers", ())
    at_depth = (f"{tier}+{depth}" for tier in tiers) if depth else ()
    # the default first, so a mode that sends it is never shown beside it; the effort pin last, so a declared tier
    # names the same request where there is one
    for mode in (None, depth, *at_depth, *tiers, effort):
        if mode_body(provider, mode) == want:
            return True, canonical_mode(provider, mode)
    return False, None
