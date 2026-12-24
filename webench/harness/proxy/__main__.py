"""``python -m webench.harness.proxy``: the proxy as the agent starts it, over stdio, in front of one upstream MCP
server (a streamable HTTP URL, or a stdio command). Runs in the WebRouter build's environment, where
``web_router.prices`` is the price list. Every call is appended to ``--log`` as JSON lines. On SIGTERM it stops
serving and stops its upstream, which runs in a session of its own, so a run killed at its time limit leaves no
upstream with paid calls under way."""

import argparse
import asyncio
import json
import os
import signal
import time
from contextlib import AsyncExitStack
from pathlib import Path

import anyio
from anyio.abc import TaskStatus
from mcp import StdioServerParameters
from mcp.client.client import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.stdio import stdio_server

# The library's own HTTP client with its default connect and read timeouts; streamable_http_client takes one to
# carry headers. ponytail: a private module, checked against mcp 2.3.0 (``environment.MCP_REQUIREMENT``, pinned the
# same in pyproject.toml). When the pin moves and it is gone or changed, build the client with httpx and the
# timeouts it set.
from mcp.shared._httpx_utils import create_mcp_http_client
from web_router.prices import estimate

from webench.harness.calls import CallRecord
from webench.harness.proxy.server import ProxyRules, proxy_server
from webench.harness.settings import NimblePrices
from webench.secrets import redactor
from webench.vendors.keys import secret_values

UPSTREAM_READ_TIMEOUT_S = 900.0
"""The longest one upstream request may take: a research or browse call can run for minutes."""

MAX_REPLY_BYTES = 64 * 1024 * 1024
"""The largest upstream reply passed on. The library's own limit is 1 MB, which a long page or PDF exceeds: the agent
would see a tool error the upstream never made."""


def main(argv: list[str] | None = None) -> None:
    """Parses the flags (``--upstream-url`` with ``--bearer-env``, or ``--upstream-cmd`` with ``--pass-env``;
    ``--hide-tools``; ``--strip-args tool:arg,arg`` repeated; ``--price nimble|webrouter``; ``--nimble-prices``;
    ``--budget``; ``--log``) and serves."""
    parser = argparse.ArgumentParser(prog="python -m webench.harness.proxy")
    upstream = parser.add_mutually_exclusive_group(required=True)
    upstream.add_argument("--upstream-cmd", type=json.loads, help="the upstream's stdio command, as a JSON list")
    upstream.add_argument("--upstream-url", help="the upstream's streamable HTTP URL")
    parser.add_argument("--bearer-env", help="the environment variable holding the upstream URL's bearer token")
    parser.add_argument(
        "--pass-env", default="", help="variables the stdio upstream gets, comma-separated; it gets no other"
    )
    parser.add_argument("--hide-tools", default="", help="tools not offered, comma-separated")
    parser.add_argument("--strip-args", action="append", default=[], help="tool:arg,arg taken out of that tool")
    parser.add_argument("--price", choices=["nimble", "webrouter"], required=True)
    parser.add_argument(
        "--nimble-prices", type=NimblePrices.model_validate_json, help="Nimble's list prices as JSON (--price nimble)"
    )
    parser.add_argument("--budget", type=float, help="the question's web budget in USD (Nimble)")
    parser.add_argument("--log", type=Path, required=True, help="the file each call is appended to as a JSON line")
    args = parser.parse_args(argv)
    strip: dict[str, frozenset[str]] = {}
    for spec in args.strip_args:
        tool, _, names = spec.partition(":")
        strip[tool] = strip.get(tool, frozenset()) | frozenset(filter(None, names.split(",")))
    rules = ProxyRules(
        hide=frozenset(filter(None, args.hide_tools.split(","))),
        strip=strip,
        price=args.price,
        budget_usd=args.budget,
        nimble_prices=args.nimble_prices,
    )
    asyncio.run(_serve(args, rules))


async def _serve(args: argparse.Namespace, rules: ProxyRules) -> None:
    """Serves until the agent closes the proxy's stdin or SIGTERM comes; either way the upstream is stopped."""
    async with anyio.create_task_group() as group:
        await group.start(_cancel_on_sigterm, group.cancel_scope)
        await _proxy(args, rules)
        group.cancel_scope.cancel()


async def _cancel_on_sigterm(scope: anyio.CancelScope, *, task_status: TaskStatus[None]) -> None:
    """Cancels ``scope`` at SIGTERM, so the exit stacks under it run: the upstream's stdio client stops its process
    under a cancel shield. ponytail: the stdio server reads its stdin in a thread that cancelling doesn't interrupt,
    so the stop waits for the agent CLI to close that stdin; ceiling: a CLI that outlives its SIGTERM keeps the
    proxy until the SIGKILL that follows (``session.TERM_GRACE_S``)."""
    with anyio.open_signal_receiver(signal.SIGTERM) as signals:
        task_status.started()
        async for _ in signals:
            scope.cancel()
            return


async def _proxy(args: argparse.Namespace, rules: ProxyRules) -> None:
    async with AsyncExitStack() as stack:
        if args.upstream_cmd is not None:
            command = args.upstream_cmd
            passed = {name: os.environ[name] for name in args.pass_env.split(",") if name in os.environ}
            target = StdioServerParameters(command=command[0], args=command[1:], env=passed)
            client = Client(target, read_timeout_seconds=UPSTREAM_READ_TIMEOUT_S)
        else:
            headers = {"Authorization": f"Bearer {os.environ[args.bearer_env]}"} if args.bearer_env else None
            http = await stack.enter_async_context(create_mcp_http_client(headers=headers))
            transport = streamable_http_client(args.upstream_url, http_client=http, max_sse_event_size=MAX_REPLY_BYTES)
            client = Client(transport, read_timeout_seconds=UPSTREAM_READ_TIMEOUT_S)
        await stack.enter_async_context(client)
        args.log.touch()  # the session reads a missing log as a server that never started
        appending = asyncio.Lock()  # one line at a time: calls in flight together log together

        async def log(record: CallRecord) -> None:
            line = json.dumps(record.model_dump(), ensure_ascii=False) + "\n"
            async with appending:
                await asyncio.to_thread(_append, args.log, line)

        info = client.server_info
        server = await proxy_server(
            client,
            rules,
            estimate,
            log,
            time.monotonic,
            name=info.name if info else "",
            version=info.version if info else "",
            instructions=client.instructions,
            redact=redactor(secret_values(os.environ)),
        )
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())


def _append(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(line)


if __name__ == "__main__":
    main()
