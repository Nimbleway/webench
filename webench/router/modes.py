"""How a measured vendor config runs in WebRouter: the ``effort`` or vendor ``mode`` of its method-table row.

The benchmark parameters determine the row's mode or effort:

- **search**: ``_measured_mode``, which tries the backend's default, the config's depth, then each vendor
  tier at that depth, and names the first that sends the measured request body, in its canonical spelling. A config
  that sends no ``search_depth`` (Linkup's: its depth is its effort) is matched the same way against the default and
  each bare tier, since a mode with a depth would ask for one the measured call didn't.
- **research**: the config's ``effort``; no research backend has a vendor mode.

Three retained direct-search rows have no backend in the pinned WebRouter. See release.toml. One row ships at a
default that drops the depth it was measured at (``DEFAULT_DROPS_DEPTH``).
"""

from collections.abc import Iterable
from inspect import signature
from typing import Any

from web_router.exceptions import WebRouterError
from web_router.providers._pinning import pinned_request
from web_router.registry import available_providers, available_research_providers, get_provider_class
from web_router.types import SearchRequest

from webench.config import DIRECT_SEARCH, VendorConfig
from webench.errors import ModeNotSendable
from webench.models import Record, Vertical

SEARCH_PARAMS = frozenset({"max_results", "search_depth", "effort"})
"""What a measured search's request may set: WebRouter's measured call is ``search(query, max_results=10,
search_depth=..., effort=...)``."""


MEASURED: dict[str, Any] = {"query": "q", "max_results": 10}
"""What every measured search shared, besides its depth and effort."""


NO_BACKEND_YET = frozenset({"jina.search@base", "brightdata.search@base", "oxylabs.search@base"})
"""Direct-search rows the pinned WebRouter has no backend for: they ship as measured, with no mode."""


DEFAULT_DROPS_DEPTH = frozenset({"brave.search@base"})
"""Rows measured at a ``search_depth`` that ship at the backend's default, which sets none.

Brave sends one request body with or without a depth, so ``_measured_mode`` names its default. Its backend cuts each
result's content to a snippet at ``lite`` alone, so a routed Brave result can be longer than the one the answer
writer was measured on. Naming ``lite`` instead would drop the row: the pinned WebRouter offers no candidate for a
mode whose body is its default's. Release 0.2.0 shipped the row this way and it stays so until WebRouter carries the
depth (AGENTS.md, "Provider tiers"). Any other config in this state is refused, never added here unseen."""


def providers_of(tool: Vertical) -> list[str]:
    """The providers the installed WebRouter has a ``tool`` backend for, with a key or without."""
    return available_providers() if tool == "search" else available_research_providers()


class Tier(Record):
    """How a row runs in WebRouter: its provider and the effort or vendor mode it's called with."""

    provider: str
    effort: str | None
    mode: str | None


def _measured_body(provider: Any, depth: str, effort: str | None) -> Any:
    """What ``provider`` sends for the measured call at ``depth`` and ``effort``; None when it builds no payload, or
    refuses the measured effort, as a call would. The depth is not validated: a backend measured at a depth it ignores
    is still matched by its tier alone."""
    build = getattr(provider, "_build_payload", None)
    if build is None:
        return None
    try:
        provider.validate(SearchRequest(**MEASURED, effort=effort))
        return build(SearchRequest(**MEASURED, search_depth=depth, effort=effort))
    except WebRouterError:
        return None


def mode_body(provider: Any, mode: str | None) -> Any:
    """What ``provider`` sends at ``mode``, its default for none; None when it builds no payload, or refuses the mode
    as a call would: the pin itself, or a field the pin sets that it does not accept."""
    build = getattr(provider, "_build_payload", None)
    if build is None:
        return None
    try:
        request = SearchRequest(**MEASURED)
        moded = pinned_request(provider, request, mode) if mode else request
        provider.validate(moded)
        return build(moded)
    except WebRouterError:
        return None


def _first_sending(provider: Any, want: Any, modes: Iterable[str | None]) -> tuple[bool, str | None]:
    """Whether one of ``modes`` sends the body ``want``, and the first that does, spelled as a router is shown it."""
    for mode in modes:
        if mode_body(provider, mode) == want:
            return True, mode if mode is None else str(pinned_request(provider, SearchRequest(**MEASURED), mode).mode)
    return False, None


def _measured_mode(provider: Any, effort: str | None, depth: str) -> tuple[bool, str | None]:
    """Whether a mode of ``provider`` sends what the call measured at ``effort`` and ``depth`` sent, and which. The
    default comes first, so a mode that sends its body is never named beside it; the effort last, so a declared tier
    names the same request where there is one."""
    want = _measured_body(provider, depth, effort)
    if want is None:
        return False, None
    tiers = getattr(provider, "tiers", ())
    return _first_sending(provider, want, (None, depth, *(f"{tier}+{depth}" for tier in tiers), *tiers, effort))


def _depthless_mode(provider: Any, effort: str | None) -> tuple[bool, str | None]:
    """``_measured_mode`` for a call that sent no ``search_depth``: the default first, then each bare tier."""
    want = provider._build_payload(SearchRequest(**MEASURED, effort=effort))
    return _first_sending(provider, want, (None, *getattr(provider, "tiers", ())))


def _unkeyed(vendor: str) -> Any:
    """The backend built only to read its modes: every credential it takes is a placeholder, so no key is needed."""
    backend = get_provider_class(vendor)
    inits = [vars(cls)["__init__"] for cls in backend.__mro__ if "__init__" in vars(cls)]
    accepted = {name for init in inits for name in signature(init).parameters}
    return backend(**{name: "unused" for name in ("api_key", "username") if name in accepted})


def _search_mode(config: VendorConfig) -> str | None:
    """The mode that sends what ``config`` measured; ModeNotSendable when none does or its params can't be matched."""
    params = config.params
    if extra := sorted(set(params) - SEARCH_PARAMS):
        raise ModeNotSendable({config.name: f"params {extra} aren't part of WebRouter's measured call"})
    default_limit = MEASURED["max_results"] if config.vendor in DIRECT_SEARCH else None
    if params.get("max_results", default_limit) != MEASURED["max_results"]:
        raise ModeNotSendable({config.name: f"max_results isn't the measured call's {MEASURED['max_results']}"})
    depth, effort = params.get("search_depth"), params.get("effort")
    try:
        provider = _unkeyed(config.vendor)
        found, mode = _measured_mode(provider, effort, depth) if depth else _depthless_mode(provider, effort)
    except (WebRouterError, TypeError) as error:
        raise ModeNotSendable({config.name: f"WebRouter refused its params ({type(error).__name__})"}) from error
    if not found:
        raise ModeNotSendable({config.name: "no mode of the backend sends the request it was measured with"})
    # Exa deep and its default both fetch full text and preserve it in the returned results.
    equivalent_default = (config.vendor, depth, effort) == ("exa", "deep", None)
    shipped_lite = config.name in DEFAULT_DROPS_DEPTH and depth == "lite" and effort is None
    if depth and mode is None and not (equivalent_default or shipped_lite):
        why = f"measured at search_depth {depth!r}, but its request is the backend's default, which runs with no depth"
        raise ModeNotSendable({config.name: why})
    return mode


def _search_tier(config: VendorConfig) -> Tier:
    if config.vendor not in available_providers():
        if config.name in NO_BACKEND_YET and config.params == {"max_results": MEASURED["max_results"]}:
            return Tier(provider=config.vendor, effort=None, mode=None)
        raise ModeNotSendable({config.name: "no WebRouter search backend for this request"})
    return Tier(provider=config.vendor, effort=None, mode=_search_mode(config))


def _research_tier(config: VendorConfig) -> Tier:
    if extra := sorted(set(config.params) - {"effort"}):
        raise ModeNotSendable({config.name: f"params {extra}: a research row is a backend at an effort, nothing more"})
    return Tier(provider=config.vendor, effort=config.params.get("effort"), mode=None)


def tier_of(config: VendorConfig) -> Tier:
    """How ``config``'s row runs in WebRouter; ModeNotSendable when WebRouter can't send what it measured."""
    return _search_tier(config) if config.tool == "search" else _research_tier(config)


def tiers_of(configs: list[VendorConfig]) -> dict[str, Tier]:
    """Each config's tier by name; ModeNotSendable naming every config whose request no mode sends."""
    tiers: dict[str, Tier] = {}
    problems: dict[str, str] = {}
    for config in configs:
        try:
            tiers[config.name] = tier_of(config)
        except ModeNotSendable as error:
            problems |= error.problems
    if problems:
        raise ModeNotSendable(problems)
    return tiers
