"""What ``run`` and ``judge`` build from installed libraries: the tools, the scorer, a clock, a sleeper and the
versions recorded in run.json. Tests pass fakes; the CLI uses the production defaults here."""

import asyncio
import os
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from types import MappingProxyType
from typing import Any, cast

from webench import config, llm
from webench.answer_writer import AnswerWriter
from webench.api.key_probe import Search, Searcher
from webench.api.models import Env
from webench.errors import ServerReplyChanged
from webench.models import AnswerWriterConfig, Vertical
from webench.ports import Clock, Sleeper
from webench.scoring.checks.models import ModelClient, production_models
from webench.scoring.policy import EvidencePolicy
from webench.scoring.protocol import Scorer
from webench.scoring.web_evals import web_evals_scorer
from webench.tools import CallContext, ToolAdapter, build_tools
from webench.vendors.dispatch import search_vendor
from webench.vendors.keys import secret_values
from webench.vendors.prices import price_for
from webench.vendors.webrouter import SEARCH_TIMEOUT_S

# A direct-HTTP vendor's search answers in seconds; two minutes leaves room for a slow one without letting a hung
# connection hold its vendor's slot for the rest of the run (the runner then retries it as a timeout).
_VENDOR_HTTP_TIMEOUT_S = 120

ToolsFactory = Callable[[Env, config.VendorConfigs], AbstractAsyncContextManager[Mapping[Vertical, ToolAdapter]]]
"""Opens the tools for one run, and closes what they hold (an HTTP client) when the run is done."""

_VERSIONED_PACKAGES = ("webench", "webrouter", "web-evals")


class _SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


_WEBROUTER_NAMES: Mapping[str, str] = MappingProxyType({"BRAVE_API_KEY": "BRAVE_SEARCH_API_KEY"})
"""A key name ``vendors.keys`` accepts that WebRouter doesn't read → the name WebRouter reads that key from."""


def _export(env: Env) -> None:
    """WebRouter, litellm, web-evals and the Valar gateway read keys from the process environment: make it ``env``,
    the environment the key checks read, so a run calls with the keys it checked (not a stale shell value). A key
    under a name WebRouter doesn't read is also set under the one it does, unless ``env`` has that one too.
    A setting of WebRouter's own (``WEB_ROUTER_*``) counts from the shell only: one from an env file would change the
    server's reply, and with it the configs' hashes, halfway through a command."""
    os.environ.update({name: value for name, value in env.items() if not name.startswith("WEB_ROUTER_")})
    os.environ.update({read: env[name] for name, read in _WEBROUTER_NAMES.items() if name in env and read not in env})


def _search_timeouts(configs: config.VendorConfigs) -> dict[str, dict[str, Any]]:
    """WebRouter's HTTP timeout for each vendor whose search answers research (``config.SEARCH_BACKED_RESEARCH``):
    its research configs' longest ``timeout_s``. WebRouter's own (60s) would end a deep search before its config's
    limit; a search config is still cut at ``webrouter.SEARCH_TIMEOUT_S``."""
    limits: dict[str, float] = {}
    for chosen in configs.configs.values():
        if chosen.tool == "research" and chosen.vendor in config.SEARCH_BACKED_RESEARCH and chosen.timeout_s:
            limits[chosen.vendor] = max(limits.get(chosen.vendor, 0.0), chosen.timeout_s)
    return {vendor: {"timeout": limit} for vendor, limit in limits.items() if limit > SEARCH_TIMEOUT_S}


async def _check_server_reply(writer: AnswerWriterConfig) -> None:
    """ServerReplyChanged when the server, under the environment just exported, no longer replies as the run's hash
    says it does: the server masks each credential's value, so one an env file sets to a word of webench's samples
    changes them."""
    if writer.results_as != "server_reply":
        return
    from webench.vendors.server_reply import server_reply_sha256  # it loads WebRouter's server: only when needed

    if (now := await server_reply_sha256()) != writer.server_reply_sha256:
        raise ServerReplyChanged(
            f"WebRouter's search reply is {now}, but the run's is {writer.server_reply_sha256}: a credential in an env "
            "file is an ordinary word, which the server masks. Set it in the shell too, and run the command again"
        )


@asynccontextmanager
async def _production_tools(env: Env, configs: config.VendorConfigs) -> AsyncIterator[Mapping[Vertical, ToolAdapter]]:
    """WebRouter for vendor calls, httpx for the direct-HTTP vendors, litellm for the answer writer.
    Imported here only, so the rules and dry runs never load them. WebRouter (which holds an HTTP client per vendor
    it called), the HTTP client and litellm's cached clients are all closed when the run is done."""
    import httpx
    from web_router import AsyncWebRouter

    _export(env)
    await _check_server_reply(configs.answer_writer)
    try:
        router_ = AsyncWebRouter(provider_config=_search_timeouts(configs))
        async with httpx.AsyncClient(timeout=_VENDOR_HTTP_TIMEOUT_S) as http, router_ as router:
            context = CallContext(
                router=cast(Any, router),  # structurally the Router and HttpClient protocols; their stubs are wider
                http=cast(Any, http),
                answer_writer=AnswerWriter(configs.answer_writer),
                price_for=price_for,
                secrets=tuple(secret_values(env)),
                results_as=configs.answer_writer.results_as,
            )
            yield build_tools(context)
    finally:
        await llm.close_cached_clients()  # the answer writer's connections, which litellm keeps open


@asynccontextmanager
async def _production_searcher(env: Env, configs: config.VendorConfigs) -> AsyncIterator[Search]:
    """One search at a time on WebRouter or direct HTTP (``search_vendor``), as a run makes it; for ``--check-keys``."""
    import httpx
    from web_router import AsyncWebRouter

    _export(env)
    async with httpx.AsyncClient(timeout=_VENDOR_HTTP_TIMEOUT_S) as http, AsyncWebRouter() as router:

        async def search(chosen: config.VendorConfig, query: str) -> Any:
            return await search_vendor(
                chosen, query, router=cast(Any, router), http=cast(Any, http), price_for=price_for
            )

        yield search


def _production_scorer(env: Env, policy: EvidencePolicy) -> Scorer:
    """web-evals from judge/ (``web_evals_scorer``, which imports web-evals itself), under ``policy``."""
    _export(env)
    return web_evals_scorer(policy=policy)


def _installed_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _versions() -> dict[str, str]:
    return {name: version for name in _VERSIONED_PACKAGES if (version := _installed_version(name)) is not None}


@dataclass(frozen=True)
class Runtime:
    """What ``run`` and ``judge`` build from installed libraries. Tests pass fakes; the CLI uses the default."""

    tools: ToolsFactory = _production_tools
    searcher: Searcher = _production_searcher  # --check-keys' one search per vendor
    scorer: Callable[[Env, EvidencePolicy], Scorer] = _production_scorer
    clock: Clock = field(default_factory=_SystemClock)
    sleeper: Sleeper = _sleep
    versions: Callable[[], dict[str, str]] = _versions
    models: Callable[[Env], ModelClient] = production_models  # the judge checks' comparer and closed-book model
