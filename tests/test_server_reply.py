"""``results_as = "server_reply"``: the answer writer reads the reply WebRouter's own MCP server gives an assistant."""

import json
import os
from pathlib import Path

import pytest
from mcp import Client
from mcp_types import TextContent
from web_router import AsyncWebRouter
from web_router.mcp import shaping_fit
from web_router.mcp.server import build_server
from web_router.mcp.tools import WebRouterTools
from web_router.types import SearchResponse, SearchResult
from web_router.types_data_api import DataApiMatch

from tests.fixtures import WRITER, FakeWriter
from tests.vendor_fakes import EXA_HIGH, JINA, SEARCH_PROMPT, VENDOR_CONFIGS, FakeRouter, ctx
from webench.api.checks import checks
from webench.api.models import RunRequest
from webench.api.runtime import _check_server_reply, _export
from webench.config import VendorConfigs, load_vendor_configs
from webench.errors import InvalidVendorConfigs, ServerReplyChanged
from webench.hashing import vendor_config_hash
from webench.models import AnswerWriterConfig
from webench.tools.research import ResearchTool
from webench.tools.search import SearchTool
from webench.vendors.errors import VendorFailure
from webench.vendors.models import VendorOutput
from webench.vendors.server_reply import server_reply, server_reply_sha256

SERVER_CHARS = 8000
MAX_CHARS_ENV = "WEB_ROUTER_MCP_MAX_CHARS"
TOOLS_ENV = "WEB_ROUTER_MCP_TOOLS"


def _response(pages: int = 10, answer: str | None = None) -> SearchResponse:
    return SearchResponse(
        provider="exa",
        query=SEARCH_PROMPT.text,
        results=[
            SearchResult(
                url=f"https://e.com/{number}",
                title=f"T{number}",
                content=f"Page {number} says who won. " * 300,
                published_date="2026-11-01",
            )
            for number in range(pages)
        ],
        answer=answer,
        elapsed_s=0.42,
        cost_usd=0.005,
        cost_source="reported",
    )


def _configs(tmp_path: Path, results_as: str) -> VendorConfigs:
    path = tmp_path / "vendor_configs.toml"
    path.write_text(
        VENDOR_CONFIGS.read_text().replace(
            "results_chars = 30000", f'results_chars = 30000\nresults_as = "{results_as}"'
        )
    )
    return load_vendor_configs(path)


class _OneAnswer(AsyncWebRouter):
    async def search(self, query: str, **params: object) -> SearchResponse:
        return _response()


async def test_the_reply_is_what_a_client_of_the_server_receives() -> None:
    async with Client(build_server(WebRouterTools(router=_OneAnswer()))) as client:
        received = await client.call_tool("search", {"query": SEARCH_PROMPT.text})
    (block,) = received.content
    assert isinstance(block, TextContent)
    assert await server_reply(_response()) == block.text


async def test_the_reply_is_cut_by_the_server_and_keeps_every_result() -> None:
    text = await server_reply(_response())
    shown = json.loads(text)
    assert len(text) <= SERVER_CHARS
    assert [result["url"] for result in shown["results"]] == [f"https://e.com/{number}" for number in range(10)]
    assert {result["published_date"] for result in shown["results"]} == {"2026-11-01"}


@pytest.mark.parametrize("tool", [SearchTool, ResearchTool])
async def test_the_answer_writer_reads_the_reply_to_webrouters_whole_response(
    tool: type[SearchTool] | type[ResearchTool],
) -> None:
    response, writer = _response(answer="X won."), FakeWriter()
    asked = tool(ctx(router=FakeRouter(search_returns=response), writer=writer, results_as="server_reply"))
    await asked.response(await asked.call(EXA_HIGH, SEARCH_PROMPT), SEARCH_PROMPT)
    (read,) = writer.calls
    assert read == await server_reply(response)
    assert json.loads(read)["answer"] == "X won."


@pytest.mark.parametrize("tool", [SearchTool, ResearchTool])
async def test_only_pages_left_in_the_reply_are_cited(tool: type[SearchTool] | type[ResearchTool]) -> None:
    """The server drops whole results from the end of a reply that is over its budget."""
    response, writer = _response(pages=40), FakeWriter()
    asked = tool(ctx(router=FakeRouter(search_returns=response), writer=writer, results_as="server_reply"))
    draft = await asked.response(await asked.call(EXA_HIGH, SEARCH_PROMPT), SEARCH_PROMPT)
    read = [result["url"] for result in json.loads(writer.calls[0])["results"]]
    assert 0 < len(read) < 40
    assert draft.citations == read


@pytest.mark.parametrize("configured", [True, False])
async def test_the_reply_leaves_out_the_data_apis_webrouter_adds(configured: bool) -> None:
    """They say which keys this machine holds, and only a search made through WebRouter has them."""
    match = DataApiMatch(
        endpoint="github.get_repo",
        data_api="github",
        name="Get a repository",
        kind="read",
        docs_url="https://docs.example.com",
        configured=configured,
    )
    assert await server_reply(_response().model_copy(update={"data_apis": [match]})) == await server_reply(_response())


async def test_a_vendor_webrouter_doesnt_serve_is_read_through_the_same_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JINA_API_KEY", "jina-secret")
    writer = FakeWriter()
    tool = SearchTool(ctx(writer=writer, results_as="server_reply"))
    output = await tool.call(JINA, SEARCH_PROMPT)
    await tool.response(output, SEARCH_PROMPT)
    shown = json.loads(writer.calls[0])
    assert (shown["provider"], shown["query"]) == ("jina", SEARCH_PROMPT.text)
    assert [result["url"] for result in shown["results"]] == [result.url for result in output.results]


async def test_results_saved_for_a_failed_answer_writer_keep_their_reply() -> None:
    writer = FakeWriter()
    tool = SearchTool(ctx(router=FakeRouter(search_returns=_response()), writer=writer, results_as="server_reply"))
    saved = VendorOutput.model_validate_json((await tool.call(EXA_HIGH, SEARCH_PROMPT)).model_dump_json())
    await tool.response(saved, SEARCH_PROMPT)
    assert writer.calls == [await server_reply(_response())]


async def test_page_starts_makes_no_reply() -> None:
    output = await SearchTool(ctx(router=FakeRouter(search_returns=_response()))).call(EXA_HIGH, SEARCH_PROMPT)
    assert output.server_reply is None


async def test_a_server_without_its_search_tool_is_our_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(TOOLS_ENV, "extract")
    with pytest.raises(VendorFailure, match="gave no reply") as caught:
        await server_reply(_response())
    assert (caught.value.error_class, caught.value.kind) == ("ours", "config")


def test_a_server_setting_that_changes_no_reply_is_never_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = _configs(tmp_path, "server_reply")
    monkeypatch.setenv("WEB_ROUTER_MCP_MAX_COST_USD", "abc")
    assert _configs(tmp_path, "server_reply") == before


def test_the_dry_run_says_no_to_a_setting_the_server_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _configs(tmp_path, "server_reply")
    monkeypatch.setenv("WEB_ROUTER_MCP_PROFILE", "abc")
    vendor_keys = checks(tmp_path, RunRequest(tool="search", suite="v2"), {})[0]
    assert (vendor_keys.name, vendor_keys.ok) == ("vendor keys", False)
    assert "WEB_ROUTER_MCP_PROFILE='abc'" in vendor_keys.detail


def test_naming_page_starts_changes_no_hash(tmp_path: Path) -> None:
    assert _configs(tmp_path, "page_starts") == load_vendor_configs(VENDOR_CONFIGS)


def test_reading_the_reply_changes_the_hash_of_what_the_answer_writer_answers(tmp_path: Path) -> None:
    before, after = load_vendor_configs(VENDOR_CONFIGS), _configs(tmp_path, "server_reply")
    changed = {
        config.name
        for config in before.configs.values()
        if vendor_config_hash(config, before.answer_writer) != vendor_config_hash(config, after.answer_writer)
    }
    assert changed == {config.name for config in before.configs.values() if config.uses_answer_writer}


def test_a_server_that_replies_differently_changes_the_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    installed = _configs(tmp_path, "server_reply")
    monkeypatch.setenv(MAX_CHARS_ENV, "4000")
    shorter = _configs(tmp_path, "server_reply")
    assert installed.answer_writer.server_reply_sha256 != shorter.answer_writer.server_reply_sha256
    assert set(installed.configs) != set(shorter.configs)


async def test_a_server_that_says_differently_what_it_dropped_changes_the_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed = await server_reply_sha256()
    monkeypatch.setattr(shaping_fit, "MCP_MSG_DROPPED", " {dropped} of {total} left out.")
    assert await server_reply_sha256() != installed


def test_a_server_setting_in_an_env_file_changes_no_hash_halfway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command loads its configs, exports the env files and may load the configs again."""
    monkeypatch.setattr(os, "environ", {**os.environ})
    planned = _configs(tmp_path, "server_reply")
    _export({MAX_CHARS_ENV: "4000", "EXA_API_KEY": "exa-secret"})
    assert os.environ["EXA_API_KEY"] == "exa-secret"
    assert _configs(tmp_path, "server_reply") == planned


def test_an_unknown_way_to_read_results_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidVendorConfigs, match="results_as"):
        _configs(tmp_path, "whole_pages")


async def test_a_run_whose_server_changed_since_it_was_planned_stops_before_any_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planned: AnswerWriterConfig = WRITER.model_copy(
        update={"results_as": "server_reply", "server_reply_sha256": await server_reply_sha256()}
    )
    await _check_server_reply(planned)
    monkeypatch.setenv(MAX_CHARS_ENV, "4000")
    with pytest.raises(ServerReplyChanged):
        await _check_server_reply(planned)
