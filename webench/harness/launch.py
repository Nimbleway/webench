"""How a question's run is started: the arm's MCP server (always our proxy in front of the upstream), and the
agent CLI's command, environment and config-home files. Pure: nothing here starts a process or writes a file."""

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from webench.harness.arms import HarnessArm, QuestionBudget
from webench.harness.settings import HarnessSettings, HostedPrices, HostedServer
from webench.models import Record, Server

UV_DIRS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"UV_CACHE_DIR": (".cache", "uv"), "UV_PYTHON_INSTALL_DIR": (".local", "share", "uv", "python")}
)
"""uv's folders by variable, under HOME when unset: a CLI's HOME is its clean home, so uv needs them named."""
MAX_COST_SETTING = "WEB_ROUTER_MCP_MAX_COST_USD"
TIME_LIMIT_SETTING = "WEB_ROUTER_MCP_TIME_LIMIT_S"
UPSTREAM_STARTS_WITH = ("PYTHONPATH", *UV_DIRS)
"""Variables besides its settings and keys a stdio upstream may need to start; the MCP library's stdio client adds
PATH, HOME and the like itself."""


def inherited_env(env: Mapping[str, str]) -> dict[str, str]:
    """What a child process that runs uv gets from the command's ``env``: PATH, HOME, and uv's folders (each under
    HOME when unset). Nothing else."""
    inherited = {name: env[name] for name in ("PATH", "HOME") if env.get(name)}
    home = env.get("HOME")
    for name, parts in UV_DIRS.items():
        if value := env.get(name) or (home and str(Path(home).joinpath(*parts))):
            inherited[name] = value
    return inherited


class Programs(Record):
    """How our own programs start inside the WebRouter build's environment."""

    proxy: tuple[str, ...]  # runs webench.harness.proxy
    webrouter_mcp: tuple[str, ...]  # runs WebRouter's web-router-mcp
    nimble_only: tuple[str, ...]  # runs webench.harness.nimble_only


class ServerLaunch(Record):
    """The arm's MCP server: its name as the agent sees it, its command, the settings it gets besides keys, and the
    names of the keys it reads: its CLI hands it those and no other key, the model's included."""

    name: Literal["nimble", "exa", "parallel", "webrouter"]
    command: tuple[str, ...]
    env: dict[str, str]
    key_names: tuple[str, ...]


class Launch(Record):
    """One run of the agent CLI: its command, the variables it gets besides keys, the files of its config home
    (path relative to the home, content), and what it reads on stdin."""

    argv: tuple[str, ...]
    env: dict[str, str]
    files: dict[str, str]
    stdin: str


class _Upstream(Record):
    """What a WebRouter server arm's proxy starts behind it, and the settings that differ between such arms."""

    command: tuple[str, ...]
    strip: dict[str, list[str]]
    router_config: dict[str, Any]


class _ServerArgs(Record):
    """What every server's launch is built from."""

    arm: HarnessArm
    budget: QuestionBudget
    settings: HarnessSettings
    programs: Programs
    proxy: tuple[str, ...]  # the proxy's command, logging every call
    key_names: tuple[str, ...]


def _nimble_server(given: _ServerArgs) -> ServerLaunch:
    """The proxy in front of Nimble's hosted MCP, pricing each call by Nimble's prices and holding the cost budget."""
    nimble = given.settings.nimble
    command = (
        *given.proxy,
        "--upstream-url",
        nimble.url,
        "--bearer-env",
        nimble.bearer_env,
        "--price",
        "nimble",
        "--nimble-prices",
        nimble.prices.model_dump_json(),
        "--hide-tools",
        ",".join(nimble.blocked_tools),
    )
    if given.arm.cost_budget != "none":
        command += ("--budget", f"{given.budget.cost_usd:.6f}")
    return ServerLaunch(name="nimble", command=command, env={}, key_names=given.key_names)


def _hosted_server(given: _ServerArgs, provider: Literal["exa", "parallel"], hosted: HostedServer) -> ServerLaunch:
    """The proxy in front of another company's hosted MCP, pricing each call by what that server states, else by its
    list prices, and holding the cost budget."""
    header = ("--key-header", hosted.key_header) if hosted.key_header else ()
    command = (
        *given.proxy,
        "--upstream-url",
        hosted.url,
        "--bearer-env",
        hosted.key_env,
        *header,
        "--price",
        "hosted",
        "--hosted-prices",
        HostedPrices(provider=provider, tools=hosted.prices).model_dump_json(),
        "--hide-tools",
        ",".join(hosted.blocked_tools),
        *_strip_args(hosted.strip),
    )
    if given.arm.cost_budget != "none":
        command += ("--budget", f"{given.budget.cost_usd:.6f}")
    return ServerLaunch(name=provider, command=command, env={}, key_names=given.key_names)


def _exa_server(given: _ServerArgs) -> ServerLaunch:
    return _hosted_server(given, "exa", given.settings.exa)


def _parallel_server(given: _ServerArgs) -> ServerLaunch:
    return _hosted_server(given, "parallel", given.settings.parallel)


def _strip_args(strip: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    return tuple(part for tool, args in sorted(strip.items()) for part in ("--strip-args", f"{tool}:{','.join(args)}"))


def _webrouter_server(given: _ServerArgs, upstream: _Upstream) -> ServerLaunch:
    """The proxy in front of a stdio WebRouter server, which gets the budgets as its own settings."""
    webrouter = given.settings.webrouter
    env = {}
    if webrouter.served:
        env = {
            "WEB_ROUTER_MCP_ROUTER": webrouter.router,
            "WEB_ROUTER_MCP_TOOLS": ",".join(webrouter.served),
            "WEB_ROUTER_MCP_ROUTER_CONFIG": json.dumps(upstream.router_config),
        }
    if given.arm.cost_budget != "none":
        env[MAX_COST_SETTING] = f"{given.budget.cost_usd:.6f}"
    if given.budget.time_s is not None:
        env[TIME_LIMIT_SETTING] = f"{given.budget.time_s:.1f}"
    command = (
        *given.proxy,
        "--upstream-cmd",
        json.dumps(list(upstream.command)),
        "--pass-env",
        ",".join(sorted({*UPSTREAM_STARTS_WITH, *env, *given.key_names})),
        "--price",
        "webrouter",
        "--hide-tools",
        ",".join(webrouter.hidden),
        *_strip_args(upstream.strip),
    )
    return ServerLaunch(name="webrouter", command=command, env=env, key_names=given.key_names)


def _webrouter_mcp(given: _ServerArgs) -> ServerLaunch:
    webrouter = given.settings.webrouter
    upstream = _Upstream(
        command=given.programs.webrouter_mcp, strip=webrouter.strip, router_config=webrouter.router_config
    )
    return _webrouter_server(given, upstream)


def _webrouter_nimble_only(given: _ServerArgs) -> ServerLaunch:
    nimble_only = given.settings.nimble_only
    upstream = _Upstream(
        command=given.programs.nimble_only, strip=nimble_only.strip, router_config=nimble_only.router_config
    )
    return _webrouter_server(given, upstream)


SERVER_LAUNCHES: Mapping[Server, Callable[[_ServerArgs], ServerLaunch]] = MappingProxyType(
    {
        "nimble-mcp": _nimble_server,
        "exa-mcp": _exa_server,
        "parallel-mcp": _parallel_server,
        "webrouter-mcp": _webrouter_mcp,
        "webrouter-nimble-only": _webrouter_nimble_only,
    }
)


def server_launch(
    arm: HarnessArm,
    budget: QuestionBudget,
    settings: HarnessSettings,
    programs: Programs,
    log: Path,
    key_names: Sequence[str],
) -> ServerLaunch:
    """The proxy's command for the arm, logging every call to ``log``. ``key_names``: the keys the server reads; a
    stdio upstream gets those and its settings from the proxy, nothing else of its environment."""
    given = _ServerArgs(
        arm=arm,
        budget=budget,
        settings=settings,
        programs=programs,
        proxy=(*programs.proxy, "--log", str(log)),
        key_names=tuple(key_names),
    )
    return SERVER_LAUNCHES[arm.server](given)


def claude_code_launch(model: str, prompt: str, server: ServerLaunch, home: Path, settings: HarnessSettings) -> Launch:
    """``claude -p`` with only ``server`` as its tools, from the clean config home ``home``."""
    mcp_config = {
        "mcpServers": {
            server.name: {
                "type": "stdio",
                "command": server.command[0],
                "args": list(server.command[1:]),
                "env": {**server.env, **{name: "${" + name + "}" for name in server.key_names}},
            }
        }
    }
    argv = (
        "claude",
        "-p",
        "--bare",
        "--model",
        model,
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        str(home / "mcp.json"),
        "--allowedTools",
        f"mcp__{server.name}",
        "--disallowedTools",
        ",".join(settings.claude_code.native_off),
        "--output-format",
        "stream-json",
        "--verbose",
        "--no-session-persistence",
    )
    return Launch(
        argv=argv, env={"CLAUDE_CONFIG_DIR": str(home)}, files={"mcp.json": json.dumps(mcp_config)}, stdin=prompt
    )


def codex_launch(model: str, prompt: str, server: ServerLaunch, home: Path, settings: HarnessSettings) -> Launch:
    """``codex exec`` with only ``server`` as its tools, from the clean config home ``home``."""
    codex = settings.codex
    lines = [
        'web_search = "disabled"',
        'approval_policy = "never"',
        'sandbox_mode = "read-only"',
        "[agents]",
        "enabled = false",
        "[features]",
        *(f"{feature} = false" for feature in codex.features_off),
        f"[mcp_servers.{server.name}]",
        f"command = {json.dumps(server.command[0])}",
        f"args = {json.dumps(list(server.command[1:]))}",
        f"startup_timeout_sec = {codex.startup_timeout_s}",
        f"tool_timeout_sec = {codex.tool_timeout_s}",
        'default_tools_approval_mode = "approve"',
        f"env_vars = {json.dumps(sorted(server.key_names))}",
        f"[mcp_servers.{server.name}.env]",
        *(f"{name} = {json.dumps(value)}" for name, value in server.env.items()),
    ]
    argv = (
        "codex",
        "exec",
        "--json",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--model",
        model,
        "-C",
        str(home),
        "-",
    )
    return Launch(
        argv=argv, env={"CODEX_HOME": str(home)}, files={"config.toml": "\n".join(lines) + "\n"}, stdin=prompt
    )
