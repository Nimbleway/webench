"""Whether a user's call sends the request a run measures: the installed WebRouter on a fake connection of its own.

Every table row, key and number is made up. The configs are the repo's own, some of them asking for something else.
"""

import json
import socket
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from webench.config import VendorConfig, load_vendor_configs
from webench.errors import RequestCheckFailed
from webench.models import Vertical
from webench.router.sent_requests import sent_requests

ROOT = Path(__file__).resolve().parents[1]
CALLERS_KEYS = (
    "EXA_API_KEY",
    "PARALLEL_API_KEY",
    "LINKUP_API_KEY",
    "KEENABLE_API_KEY",
    "PERPLEXITY_API_KEY",
    "YOU_API_KEY",
    "BRAVE_SEARCH_API_KEY",
    "TAVILY_API_KEY",
    "NIMBLE_API_KEY",
    "FIRECRAWL_API_KEY",
    "JINA_API_KEY",
    "BRIGHTDATA_API_TOKEN",
    "OXYLABS_USERNAME",
    "OXYLABS_PASSWORD",
    "ANTHROPIC_API_KEY",
)


def _config(name: str, params: Mapping[str, Any] | None = None) -> VendorConfig:
    """The repo's config of that name, or a copy under the same name that asks for ``params`` instead."""
    config = load_vendor_configs(ROOT / "vendor_configs.toml").by_name(name)
    return config if params is None else config.model_copy(update={"params": dict(params)})


def _row(arm: str, *, effort: str | None = None, mode: str | None = None, quality: float = 0.5) -> dict[str, Any]:
    provider, method = arm.split("@")[0].split(".")
    where = {"method": method, "provider": provider, "effort": effort, "mode": mode}
    return {"arm": arm, **where, "quality": quality, "cost": 0.01, "latency": 5.0}


def _table(path: Path, *rows: Mapping[str, Any]) -> Path:
    path.write_text(json.dumps({"measured": "made up", "rows": list(rows)}))
    return path


def test_research_configs_are_sent_as_measured_and_listed_in_the_order_given() -> None:
    names = ["nimble.research@medium", "perplexity.research@low", "parallel.research@medium"]
    sent = sent_requests([_config(name) for name in names], None, "research")
    assert [(one.vendor_config, one.differs) for one in sent] == [
        ("nimble.research@medium", ()),
        ("perplexity.research@low", ()),
        ("parallel.research@medium", ()),
    ]


def test_search_configs_differ_only_in_the_number_of_results_by_the_providers_own_name() -> None:
    """Brave's request has it in the address, which is still the same address. The last config asks for no number."""
    asks_no_number = _config("exa.search@high", {"search_depth": "fast", "effort": "high"})
    names = ["perplexity.search@low", "exa.search@low", "brave.search@base"]
    sent = sent_requests([*(_config(name) for name in names), asks_no_number], None, "search")
    assert [(one.vendor_config, one.differs) for one in sent] == [
        ("perplexity.search@low", ("max_results",)),
        ("exa.search@low", ("numResults",)),
        ("brave.search@base", ("count",)),
        ("exa.search@high", ()),
    ]


@pytest.mark.parametrize(
    ("tool", "asked", "differs"),
    [
        (
            "research",
            {
                "parallel.research@medium": {"effort": "high"},
                "parallel.research@low": {
                    "effort": "low",
                    "provider_options": {"task_spec": {"output_schema": {"type": "auto"}}},
                },
            },
            [["processor"], ["task_spec.output_schema.type"]],
        ),
        (
            "search",
            {
                "parallel.search@low": {"max_results": 10, "search_depth": "fast", "effort": "high"},
                # The run sends no search_type for it, so only the user's call has that field.
                "perplexity.search@low": {"max_results": 10, "search_depth": "fast", "effort": "high"},
                "exa.search@low": {
                    "max_results": 10,
                    "search_depth": "fast",
                    "effort": "low",
                    "provider_options": {"contents": {"text": {"maxCharacters": 500}}},
                },
            },
            [
                ["advanced_settings.max_results", "mode"],
                ["max_results", "search_type"],
                ["contents.text.maxCharacters", "numResults"],
            ],
        ),
    ],
    ids=["research", "search"],
)
def test_each_field_the_router_does_not_send_as_asked_is_named_by_its_dotted_path(
    tool: Vertical, asked: Mapping[str, Mapping[str, Any]], differs: list[list[str]]
) -> None:
    sent = sent_requests([_config(name, params) for name, params in asked.items()], None, tool)
    assert [sorted(one.differs) for one in sent] == differs


def test_a_config_the_router_has_no_backend_for_differs_in_url_and_the_others_do_not() -> None:
    names = ["exa.search@low", "brightdata.search@base", "parallel.search@high"]
    sent = sent_requests([_config(name) for name in names], None, "search")
    assert [(one.vendor_config, one.differs) for one in sent] == [
        ("exa.search@low", ("numResults",)),
        ("brightdata.search@base", ("url",)),
        ("parallel.search@high", ("advanced_settings.max_results",)),
    ]


def test_the_direct_tool_reaches_one_provider_whatever_the_table_names() -> None:
    """So of five providers four differ there in url, and none does where the table is read."""
    names = ["exa.search@low", "parallel.search@low", "perplexity.search@low", "tavily.search@base", "you.search@base"]
    sent = sent_requests([_config(name) for name in names], None, "search")
    assert [one.vendor_config for one in sent] == names
    assert [one.vendor_config for one in sent if "url" in one.differs] == []
    assert len([one.vendor_config for one in sent if "url" in one.direct_differs]) == 4


@pytest.mark.parametrize(
    ("name", "other", "as_measured", "measured_elsewhere", "expected"),
    [
        (
            "parallel.research@medium",
            _row("nimble.research@medium", effort="medium", quality=0.9),
            {"effort": "medium"},
            {"effort": "high"},
            ([], ["processor"]),
        ),
        (
            "exa.search@low",
            _row("you.search@base", mode="fast", quality=0.9),
            {"mode": "exa-lite+fast"},
            {"mode": "exa-deep-lite+fast"},
            (["numResults"], ["numResults", "type"]),
        ),
    ],
    ids=["another effort", "another mode"],
)
def test_a_table_given_as_a_file_is_the_one_a_users_call_reads(
    tmp_path: Path,
    name: str,
    other: dict[str, Any],
    as_measured: dict[str, Any],
    measured_elsewhere: dict[str, Any],
    expected: tuple[list[str], list[str]],
) -> None:
    """``other`` is what either file picks until the config is named first, which happens in a copy of it."""
    config = _config(name)
    same = _table(tmp_path / "same", other, _row(name, **as_measured))
    elsewhere = _table(tmp_path / "elsewhere", other, _row(name, **measured_elsewhere))
    before = elsewhere.read_bytes()
    (installed,) = sent_requests([config], None, config.tool)
    (from_same,) = sent_requests([config], same, config.tool)
    (from_elsewhere,) = sent_requests([config], elsewhere, config.tool)
    assert (sorted(from_same.differs), sorted(from_elsewhere.differs)) == expected
    assert sorted(installed.differs) == expected[0]
    assert elsewhere.read_bytes() == before


def test_the_callers_keys_and_webrouter_settings_change_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each value would show if it were passed on: no header can hold such a key, so its provider is passed over, and
    under any of these settings the server doesn't start, serves no search or has no time or money for one."""
    configs = [_config("exa.search@low"), _config("perplexity.search@low")]
    before = sent_requests(configs, None, "search")
    for key in CALLERS_KEYS:
        monkeypatch.setenv(key, "the caller’s made-up key")
    monkeypatch.setenv("WEB_ROUTER_MCP_ROUTER", "made-up-router")
    monkeypatch.setenv("WEB_ROUTER_MCP_ROUTER_CONFIG", '{"optimize_for": "cost"}')
    monkeypatch.setenv("WEB_ROUTER_MCP_TOOLS", "extract")
    monkeypatch.setenv("WEB_ROUTER_MCP_MAX_COST_USD", "0.0000001")
    monkeypatch.setenv("WEB_ROUTER_MCP_TIME_LIMIT_S", "0.000001")
    assert [one.differs for one in before] == [("numResults",), ("max_results",)]
    assert sent_requests(configs, None, "search") == before


def test_the_answer_needs_no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    tried: list[object] = []

    def refuse(_: socket.socket, address: object) -> None:
        tried.append(address)
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    sent = sent_requests([_config("exa.search@low"), _config("perplexity.search@low")], None, "search")
    assert [one.differs for one in sent] == [("numResults",), ("max_results",)]
    assert tried == []


def test_a_check_that_cannot_finish_says_why(tmp_path: Path) -> None:
    table = tmp_path / "table"
    table.write_text("made up, and no table at all")
    why = r"(?i)expecting value|jsondecode|(invalid|valid|not|isn't) json"
    with pytest.raises(RequestCheckFailed, match=why):
        sent_requests([_config("exa.search@low")], table, "search")
