"""WebRouter's list price for one vendor call, read from the price table it ships (no network call)."""

from collections.abc import Callable
from typing import Protocol

from webench.config import SEARCH_BACKED_RESEARCH, VendorConfig

PRICE_MODE_PARAMS = ("effort", "search_depth")
"""The params WebRouter's price table keys a call by (its ``mode``), in the order they're looked up."""


class PriceRow(Protocol):
    """A row of WebRouter's price table (``web_router.prices.Price``), as far as webench reads it."""

    @property
    def estimate_usd(self) -> float | None: ...


PriceRowOf = Callable[[str, str, str | None], PriceRow | None]
"""``(vendor, tool, mode) -> row``: ``web_router.prices.price``; ``mode=None`` is the call that sets no mode."""

PriceFor = Callable[[VendorConfig], float | None]
"""``price_for`` as a seam: one call's USD list price, for vendors that don't report a cost."""


def price_for(config: VendorConfig, row_of: PriceRowOf | None = None) -> float | None:
    """WebRouter's list price for one call of ``config``, or ``None`` when its table has no fixed one.

    The row is the first of ``price_modes`` that the table lists, so a tier is priced as its own effort or depth
    (Parallel research high is not low's price). When the table lists none of them, the vendor's own price doesn't
    vary by those params, and the call that sets no mode is the row.

    Research by search (``SEARCH_BACKED_RESEARCH``) calls the vendor's search, so its row is a search's.

    A config's own ``price_usd`` isn't read here: callers that honour it (``webrouter._cost``, the dry run) read it
    first.
    """
    if row_of is None:
        from web_router import prices

        row_of = prices.price
    method = _method(config)
    rows = (row_of(config.vendor, method, mode) for mode in price_modes(config))
    row = next((found for found in rows if found is not None), None) or row_of(config.vendor, method, None)
    return None if row is None else row.estimate_usd


def _method(config: VendorConfig) -> str:
    """The WebRouter method a call of ``config`` runs (and is priced as): its tool, but search for research by
    search."""
    return "search" if config.tool == "research" and config.vendor in SEARCH_BACKED_RESEARCH else config.tool


def price_modes(config: VendorConfig) -> list[str]:
    """The modes to look ``config`` up under in WebRouter's price table, most specific first.

    WebRouter sends some vendors' ``effort`` under the vendor's own name for it, and its table lists that call as
    ``<vendor>-<name>``: Perplexity search ``effort="low"`` goes out as ``search_type="fast"``, priced under
    ``perplexity-fast`` at $1 per 1K, not the default call's $5; Exa's deep search ``effort="max"`` as ``type="deep"``,
    under ``exa-deep``. So that name comes first, then each ``PRICE_MODE_PARAMS`` value as given.
    """
    names = _effort_names().get((config.vendor, _method(config)), {})
    renamed = names.get(str(config.params.get("effort")))
    given = [str(config.params[name]) for name in PRICE_MODE_PARAMS if name in config.params]
    return ([f"{config.vendor}-{renamed}"] if renamed else []) + given


def _effort_names() -> dict[tuple[str, str], dict[str, str | None]]:
    """``(vendor, tool) -> {effort: the name WebRouter sends it as}``, from WebRouter's constants (imported lazily)."""
    from web_router.constants_exa import EXA_TYPE_BY_EFFORT
    from web_router.constants_linkup import LINKUP_DEPTH_BY_EFFORT
    from web_router.constants_perplexity import PERPLEXITY_SEARCH_TYPE_BY_EFFORT

    return {
        ("perplexity", "search"): dict(PERPLEXITY_SEARCH_TYPE_BY_EFFORT.items()),
        ("linkup", "search"): dict(LINKUP_DEPTH_BY_EFFORT.items()),
        ("exa", "search"): dict(EXA_TYPE_BY_EFFORT.items()),
    }
