"""The production runtime, over the real WebRouter and httpx: built and closed, never called."""

import sys
from types import ModuleType, SimpleNamespace
from typing import cast

import httpx
import pytest
from web_router import AsyncWebRouter

from tests.vendor_fakes import VENDOR_CONFIGS
from webench import llm
from webench.api.runtime import Runtime, _search_timeouts
from webench.config import load_vendor_configs
from webench.tools import SearchTool


async def test_webrouter_and_the_http_client_are_closed_when_the_run_is_done(monkeypatch: pytest.MonkeyPatch) -> None:
    """WebRouter opens an HTTP client per vendor on its first call: each is closed with the run, not left to the
    garbage collector. No request is sent: the vendor's client is only built, as a first search would build it."""
    monkeypatch.delitem(sys.modules, "litellm", raising=False)  # the real one, not a stand-in another test imported
    llm.import_litellm_offline()  # the answer writer imports litellm: with its shipped model map, so no fetch
    monkeypatch.delenv("EXA_API_KEY", raising=False)  # the tools export the env they're given; undone after the test
    env = {"EXA_API_KEY": "-".join(("dummy", "exa", "0123456789"))}

    async with Runtime().tools(env, load_vendor_configs(VENDOR_CONFIGS)) as tools:
        search = tools["search"]
        assert isinstance(search, SearchTool)
        router, http = search.context.router, search.context.http
        assert isinstance(router, AsyncWebRouter) and isinstance(http, httpx.AsyncClient)
        exa_client = router.get_provider("exa")._async_client  # what its first search would open
        assert isinstance(exa_client, httpx.AsyncClient)
        assert not exa_client.is_closed and not http.is_closed
        assert exa_client.timeout.read == 300  # its deep search configs' timeout_s, not WebRouter's 60s

    assert exa_client.is_closed, "WebRouter was not closed: its exa client is still open"
    assert http.is_closed


async def test_litellms_cached_clients_are_closed_when_the_run_is_done(monkeypatch: pytest.MonkeyPatch) -> None:
    """litellm caches an HTTP client per LLM vendor and never closes it: a live run left the answer writer's
    connections to Valar open. The run closes them. No request is sent: the client is only built, as litellm builds
    it for a first completion."""
    llm.import_litellm_offline()
    from litellm.llms.custom_httpx import http_handler

    # The litellm module that caches the clients: an earlier test may have swapped sys.modules["litellm"].
    monkeypatch.setitem(sys.modules, "litellm", vars(http_handler)["litellm"])
    get_async_httpx_client = http_handler.get_async_httpx_client

    async with Runtime().tools({}, load_vendor_configs(VENDOR_CONFIGS)):
        # What a first completion opens. Kept by reference: litellm's ``client`` property opens a new one once closed.
        anthropic_client = get_async_httpx_client(llm_provider="anthropic").client
        assert not anthropic_client.is_closed

    assert anthropic_client.is_closed, "litellm's cached client is still open after the run"


class SyncHandler:
    """A cached client as litellm keeps for sync calls: its ``close()`` returns nothing to await."""

    closed = False

    def close(self) -> None:
        self.closed = True


class AsyncHandler:
    closed = False

    async def close(self) -> None:
        self.closed = True


async def test_a_cached_client_whose_close_isnt_async_is_closed_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """Closing runs in the run's ``finally``: a sync handler in the cache must not fail it, nor stop the rest."""
    sync, later = SyncHandler(), AsyncHandler()
    cache = SimpleNamespace(cache_dict={"sync": sync, "async": later})
    monkeypatch.setitem(sys.modules, "litellm", cast(ModuleType, SimpleNamespace(in_memory_llm_clients_cache=cache)))
    await llm.close_cached_clients()
    assert (sync.closed, later.closed) == (True, True)


def test_short_research_timeout_keeps_the_router_default_for_ordinary_search() -> None:
    configs = load_vendor_configs(VENDOR_CONFIGS)
    short = {name: item.model_copy(update={"timeout_s": 10}) for name, item in configs.configs.items()}
    assert "exa" not in _search_timeouts(configs.model_copy(update={"configs": short}))
