"""``python -m webench.parity.probe``: starts a WebRouter build's MCP server, in that build's environment, and prints
its facts as JSON. Asked with a ``ProbeAsk`` on stdin. It makes no paid call: the server gets no real key, and is
asked only for its tools, its own report and one ``dry_run`` plan."""

import asyncio
import json
import os
import sys
import tempfile
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from mcp import StdioServerParameters
from mcp.client.client import Client
from mcp.types import TextResourceContents, Tool
from web_router.mcp.shaping import max_response_chars

from webench.agent.server_web import START_SERVER, server_env
from webench.agent.web import router_release
from webench.harness.launch import UPSTREAM_STARTS_WITH
from webench.harness.providers import key_names_of_installed_build
from webench.harness.proxy.server import result_body
from webench.parity.facts import KEYS_NOT_SET, NONE, PROVIDERS, ProbeAsk

CAPABILITIES = "web-router://capabilities"
NOT_A_KEY = "webench-parity-check"
PACKAGES = {"webrouter": "web_router", "webrouter-data-driven": "webrouter_data_driven"}
ROUTING_FACTS = ("router", "router_runs", "url_policy", "ceiling")
MAX_CHARS_SETTING = "WEB_ROUTER_MCP_MAX_CHARS"
DRY_RUN = {"prompt": "What is the capital of France?", "dry_run": True}
TIMEOUT_S = 60.0  # each request to a server: none leaves this machine


def _files_sha256(module: str) -> str:
    """One hash over a package's installed files."""
    spec = find_spec(module)
    if spec is None or not spec.submodule_search_locations:
        return NONE
    root = Path(spec.submodule_search_locations[0])
    digest = sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(f"{path.relative_to(root).as_posix()}\0".encode() + sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _build_facts() -> dict[str, str]:
    facts = {}
    for package, module in PACKAGES.items():
        try:
            facts[f"build.{package}"] = version(package)
        except PackageNotFoundError:
            continue
        facts[f"build.{package}.files"] = _files_sha256(module)
    return facts


def _tool_facts(tools: Sequence[Tool]) -> dict[str, str]:
    facts = {}
    for tool in tools:
        name = f"tool.{tool.name}"
        read_only = bool(tool.annotations and tool.annotations.read_only_hint)
        facts[name] = "served"
        facts[f"{name}.description"] = tool.description or ""
        facts[f"{name}.read_only"] = str(read_only).lower()
        for arg, schema in tool.input_schema.get("properties", {}).items():
            facts[f"{name}.argument.{arg}"] = json.dumps(schema, sort_keys=True)
        facts[f"{name}.required"] = ", ".join(sorted(tool.input_schema.get("required", []))) or NONE
    return facts


def _own_report(report: Mapping[str, Any]) -> dict[str, str]:
    """The facts in the server's report on itself: its providers per method, its routing and its tool profile."""
    routing = report.get("routing", {})
    facts = {
        f"{PROVIDERS}{method}": ", ".join(sorted(providers)) or NONE
        for method, providers in report.items()
        if isinstance(providers, list)
    }
    facts |= {f"routing.{name}": json.dumps(routing[name]) for name in ROUTING_FACTS if name in routing}
    facts["routing.read_ahead"] = "on" if "read_ahead" in routing else "off"
    facts["tools.profile"] = str(report.get("tools", {}).get("profile", NONE))
    return facts


async def _picks(client: Client, tools: Sequence[Tool]) -> str:
    """The router and release ``web_run`` plans with, read off a plan it doesn't run."""
    if not any(tool.name == "web_run" and "dry_run" in tool.input_schema.get("properties", {}) for tool in tools):
        return NONE
    decision = result_body(await client.call_tool("web_run", dict(DRY_RUN))).get("decision")
    reason = decision.get("reason") if isinstance(decision, dict) else None
    return router_release(str(reason)) or NONE if reason else NONE


@asynccontextmanager
async def _connected(command: Sequence[str], env: dict[str, str], home: Path) -> AsyncIterator[Client]:
    target = StdioServerParameters(command=command[0], args=list(command[1:]), env=env, cwd=home)
    async with Client(target, read_timeout_seconds=TIMEOUT_S) as client:
        yield client


def _reply_limit(settings: Mapping[str, str]) -> str:
    """The most characters one reply shows, as this build's server reads its setting."""
    os.environ.pop(MAX_CHARS_SETTING, None)
    os.environ.update({name: value for name, value in settings.items() if name == MAX_CHARS_SETTING})
    return str(max_response_chars())


async def facts_of(ask: ProbeAsk) -> dict[str, str]:
    with tempfile.TemporaryDirectory(prefix="webench-parity-") as folder:
        home = Path(folder)
        env = server_env(dict.fromkeys(ask.set_names, NOT_A_KEY), ask.settings, home)
        env |= {name: os.environ[name] for name in UPSTREAM_STARTS_WITH if ask.server and name in os.environ}
        facts = _build_facts() | {f"setting.{name}": value for name, value in ask.settings.items()}
        facts["reply.max_chars"] = _reply_limit(ask.settings)
        missing = sorted(set(key_names_of_installed_build()) - set(ask.set_names))
        facts[KEYS_NOT_SET] = ", ".join(missing) or NONE
        async with _connected(ask.server or [sys.executable, "-c", START_SERVER], env, home) as direct:
            tools = (await direct.list_tools()).tools
            report = (await direct.read_resource(CAPABILITIES)).contents[0]
            assert isinstance(report, TextResourceContents)  # it is JSON text in every build
            facts |= _own_report(json.loads(report.text))
            facts["router.release"] = await _picks(direct, tools)
            seen = await _seen(direct)
        if ask.proxy:
            async with _connected(ask.proxy, env, home) as proxied:
                seen = await _seen(proxied)
        return facts | seen


async def _seen(client: Client) -> dict[str, str]:
    """What the agent behind ``client`` is given: the tools and the instructions."""
    return {"instructions": client.instructions or NONE, **_tool_facts((await client.list_tools()).tools)}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(facts_of(ProbeAsk.model_validate_json(sys.stdin.read())))))
