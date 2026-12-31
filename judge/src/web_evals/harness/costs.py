"""What an answer cost, in US dollars: its model tokens and its web calls, priced apart.

A model's price comes from a prices file the caller gives (``--prices``), else from the list prices shipped with the
judge (``list_prices.json``: the Valar models LiteLLM doesn't list, from Valar's published prices), else from
LiteLLM's model price list. A web call's price comes from the file, else from WebRouter's list prices
(``web_router.prices``), else from the shipped list, which holds published prices WebRouter's list lacks. Both lists
price what the call did: a search (``web_search``) at the provider's search price, a page read (``fetch_page``) at its
extract price. List prices are published pay-as-you-go rates: a plan or a negotiated rate differs, so give a prices
file to price a run at your own rates. A price that isn't known is ``None``, never 0, and the cost says what it
couldn't price (``unpriced``), so a total is never quietly low.

A prices file is JSON; every key is optional::

    {
      "models": {"valar:glm-5.3": {"input_per_mtok": 0.5, "output_per_mtok": 2.0,
                                   "cache_read_per_mtok": 0.1, "cache_write_per_mtok": 0.6}},
      "web_calls": {"exa": 0.005, "nimble": 0.004, "parallel": 0.005}
    }

A web call's price in the file is one figure for every call to that provider, searches and page reads alike.

A model is looked up as recorded in ``usage`` (``valar:glm-5.3@asap``), then without its window
(``valar:glm-5.3``). Per-token prices are given per million tokens. A missing cache price counts as the input price.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from pydantic.dataclasses import dataclass as validated_dataclass
from web_router import prices as web_router_prices

from web_evals.clients.models import catalog
from web_evals.clients.models.refs import client_class, provider_of
from web_evals.harness.records import Cost, ScoreRecord
from web_evals.types import Usage

# The WebRouter price list's method for each of the verifier's web tools (``verifier.TOOL_HANDLERS``; a test keeps
# the two in step, so a new tool is priced, not silently unknown). A page is paid for once however often it is searched,
# so counting every ``find_in_page`` as a read can only overstate a cost.
_WEB_TOOL_METHODS = {"web_search": "search", "fetch_page": "extract", "find_in_page": "extract"}


@validated_dataclass(frozen=True)
class TokenPrice:
    """US dollars per token."""

    input: Decimal
    output: Decimal
    cache_read: Decimal
    cache_write: Decimal

    def cost(self, input_tokens: int, output_tokens: int, cache_read_tokens: int, cache_write_tokens: int) -> Fraction:
        return (
            input_tokens * Fraction(self.input)
            + output_tokens * Fraction(self.output)
            + cache_read_tokens * Fraction(self.cache_read)
            + cache_write_tokens * Fraction(self.cache_write)
        )


@dataclass(frozen=True)
class Prices:
    models: Mapping[str, TokenPrice] = field(default_factory=dict)
    web_calls: Mapping[str, float] = field(default_factory=dict)

    def model(self, model: str) -> TokenPrice | None:
        """``model``'s price: the file's, by its recorded id or its id without a window; else the shipped list's, the
        same way; else LiteLLM's list. Only a Valar id carries a window (``@asap``): in any other the "@" is part of
        the name (``anthropic.claude-haiku-4-5@20251001``)."""
        base = model.split("@", 1)[0] if provider_of(model) == "valar" else model
        for listed in (self.models, _list_prices()):
            for name in (model, base):
                if name in listed:
                    return listed[name]
        return _litellm_price(base)

    def web_call(self, provider: str | None, tool: str) -> float | None:
        """One ``tool`` call's price on ``provider``: the file's figure for the provider, else WebRouter's list price
        for what the tool does there, else the shipped list's."""
        if provider is None:
            return None
        if provider in self.web_calls:
            return self.web_calls[provider]
        method = _WEB_TOOL_METHODS.get(tool)
        if method is None:
            return None
        listed = web_router_prices.estimate(provider, method)
        if listed is not None:
            return listed
        shipped = _shipped_list()["web_calls"].get(provider, {}).get(method)
        return None if shipped is None else float(shipped)


def load_prices(path: Path | None) -> Prices:
    """The prices in ``path``; with no file, the list prices alone (the shipped list and LiteLLM's for models,
    WebRouter's and the shipped list for web calls: see the module docstring).

    Raises:
        ValueError: the file isn't a prices file (see the module docstring).
    """
    if path is None:
        return Prices()
    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
        models = _token_prices(data)
        web_calls = {name: float(usd) for name, usd in (data.get("web_calls") or {}).items()}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, InvalidOperation) as exc:
        raise ValueError(f"{path}: not a prices file ({type(exc).__name__}: {exc})") from exc
    return Prices(models=models, web_calls=web_calls)


def _per_token(per_million: Decimal | int) -> Decimal:
    """Shift a finite rate by six decimal places exactly, independent of the first caller's decimal context."""
    sign, digits, exponent = Decimal(per_million).as_tuple()
    if not isinstance(exponent, int):
        raise ValueError("token rates must be finite")
    return Decimal((sign, digits, exponent - 6))


def _token_prices(data: Mapping[str, Any]) -> dict[str, TokenPrice]:
    """The ``models`` of a prices file's JSON, per token."""
    return {
        name: TokenPrice(
            input=_per_token(p["input_per_mtok"]),
            output=_per_token(p["output_per_mtok"]),
            cache_read=_per_token(p.get("cache_read_per_mtok", p["input_per_mtok"])),
            cache_write=_per_token(p.get("cache_write_per_mtok", p["input_per_mtok"])),
        )
        for name, p in (data.get("models") or {}).items()
    }


@cache
def _shipped_list() -> dict[str, Any]:
    """The list prices shipped with the judge (``list_prices.json``)."""
    data = files("web_evals.harness").joinpath("list_prices.json").read_text("utf-8")
    shipped: dict[str, Any] = json.loads(data, parse_float=Decimal)
    return shipped


@cache
def _list_prices() -> dict[str, TokenPrice]:
    """The shipped list's model prices."""
    return _token_prices(_shipped_list())


def token_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    prices: Prices | None = None,
) -> float | None:
    """What ``model``'s tokens cost at ``prices`` (by default the list prices: see the module docstring), cached prompt
    tokens at their own rates; None when the model's price isn't known, never 0. Without the ``litellm`` extra, only
    Valar's models and those in ``prices`` have one."""
    price = (prices or Prices()).model(model)
    if price is None:
        return None
    return float(price.cost(input_tokens, output_tokens, cache_read_tokens, cache_write_tokens))


def web_calls_by_tool(tool_calls: Iterable[str]) -> dict[str, int]:
    """How many calls of each web tool a fact-check's ``tool_calls`` (``<tool>:<input>``) made. A tool name the
    verifier made up is recorded there too but reaches no provider, so it isn't counted."""
    return dict(Counter(tool for call in tool_calls if (tool := call.split(":", 1)[0]) in _WEB_TOOL_METHODS))


def web_calls_cost_usd(tool_calls: Iterable[str], provider: str | None, prices: Prices | None = None) -> float | None:
    """What a fact-check's web calls (``Evidence.tool_calls``) cost on ``provider`` at ``prices`` (by default the list
    prices: see the module docstring); 0.0 for none, and None when the price of one that was made isn't known."""
    usd = _web_calls_usd(web_calls_by_tool(tool_calls), provider, prices or Prices())
    return None if usd is None else float(usd)


def _web_calls_usd(web_calls: Mapping[str, int], provider: str | None, prices: Prices) -> Fraction | None:
    """What ``web_calls`` (how many of each web tool) cost on ``provider``, exactly; None when the price of one that
    was made isn't known."""
    total = Fraction(0)
    for tool, made in web_calls.items():
        if not made:
            continue
        usd = prices.web_call(provider, tool)
        if usd is None:
            return None
        total += made * Fraction(str(usd))
    return total


def _litellm_price(model: str) -> TokenPrice | None:
    """``model``'s price in LiteLLM's model list, by its client's name for it there (``catalog_name``: a ``litellm:``
    model by its LiteLLM name, a Bedrock model as ``bedrock/<id>``); a name with no provider as it is. Valar models
    aren't in it: their prices are the judge's own (``list_prices.json``)."""
    name = client_class(model).catalog_name(model) if provider_of(model) else model
    listed = None if name is None else catalog.price(name)
    return None if listed is None else TokenPrice(*(Decimal(str(rate)) for rate in listed))


def answer_cost(usage: Iterable[Usage], web_calls: Mapping[str, int], provider: str | None, prices: Prices) -> Cost:
    """The cost of one answer's ``usage`` and its ``web_calls`` (how many of each web tool, ``web_calls_by_tool``) on
    ``provider``'s evidence."""
    unpriced: list[str] = []
    models_usd = Fraction(0)
    for row in usage:
        price = prices.model(row.model)
        if price is None:
            if row.model not in unpriced:
                unpriced.append(row.model)
            continue
        models_usd += price.cost(row.input_tokens, row.output_tokens, row.cache_read_tokens, row.cache_write_tokens)
    web_usd = _web_calls_usd(web_calls, provider, prices)
    if web_usd is None:
        unpriced.append(f"web_calls:{provider or 'unknown'}")
    models = None if any(not u.startswith("web_calls:") for u in unpriced) else float(round(models_usd, 6))
    web = None if web_usd is None else float(round(web_usd, 6))
    total = None if models is None or web is None else round(models + web, 6)
    return Cost(models_usd=models, web_calls_usd=web, total_usd=total, unpriced=unpriced)


def scoring_cost(usage: Iterable[Usage], provider: str | None, prices: Prices) -> Cost:
    """The cost of scoring alone, for an answer whose evidence was reused: the judge's usage, and no verifier call or
    web call (the run that gathered the evidence paid for those)."""
    return answer_cost([row for row in usage if row.role == "judge"], {}, provider, prices)


def missing_prices(models: Iterable[str], providers: Iterable[str], prices: Prices) -> list[str]:
    """What a run on ``models`` and ``providers`` couldn't price, before it starts."""
    missing = [m for m in dict.fromkeys(models) if prices.model(m) is None]
    return missing + [
        f"web_calls:{p}"
        for p in dict.fromkeys(providers)
        if any(prices.web_call(p, tool) is None for tool in _WEB_TOOL_METHODS)
    ]


@dataclass(frozen=True)
class Estimate:
    """What ``todo`` more answers would cost, from the answers a run already priced; ``reused`` of them are scored
    with saved evidence, which costs their scoring alone."""

    total_usd: float
    per_answer_usd: float
    priced: int  # the scored answers it is estimated from
    reused: int = 0
    per_rescore_usd: float = 0.0


def estimate(
    scored: Iterable[ScoreRecord], todo: int, *, reused: int = 0, prices: Prices | None = None, repeats: int = 1
) -> Estimate | None:
    """The cost of ``todo`` more answers: those gathering evidence at the mean of the priced ``scored`` records that
    gathered theirs, the ``reused`` ones at the mean cost of their scoring alone (``scoring_cost``, by ``prices``), paid
    ``repeats`` times. None if what the estimate needs is priced in none."""
    records = list(scored)
    known = [
        r.cost.total_usd for r in records if r.cost and r.cost.total_usd is not None and not r.evidence_reused_from
    ]
    rescored = [
        cost
        for r in records
        if r.judgement and (cost := scoring_cost(r.judgement.usage, None, prices or Prices()).total_usd) is not None
    ]
    fresh = todo - reused
    if (not known and (fresh or not reused)) or (reused and not rescored):
        return None
    per_answer = sum(known) / len(known) if known else 0.0
    per_rescore = repeats * sum(rescored) / len(rescored) if rescored else 0.0
    return Estimate(
        total_usd=per_answer * fresh + per_rescore * reused,
        per_answer_usd=per_answer,
        priced=len(known),
        reused=reused,
        per_rescore_usd=per_rescore,
    )
