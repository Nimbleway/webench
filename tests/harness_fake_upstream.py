"""A stand-in upstream MCP server over stdio for the proxy's end-to-end test: ``python tests/harness_fake_upstream.py``.
``web_run`` answers with a WebRouter-shaped cost and the arguments it received; ``env_names`` with the names of the
variables it was started with. ``python tests/harness_fake_upstream.py <pid file>`` also writes its pid there and,
like a server with a paid call under way, outlives the end of its stdin until it is signalled."""

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

server = MCPServer("fake-webrouter", version="9.9.9")


@server.tool()
def web_run(prompt: str, max_cost_usd: float | None = None) -> dict[str, Any]:
    """Runs one web request."""
    seen: dict[str, Any] = {"prompt": prompt}
    if max_cost_usd is not None:
        seen["max_cost_usd"] = max_cost_usd
    return {"cost_usd": 0.004, "provider": "exa", "tool": "search", "seen": seen}


@server.tool()
def search(q: str) -> str:
    """Searches the web."""
    return f"results for {q}"


@server.tool()
def env_names() -> list[str]:
    """The names of the variables this server was started with."""
    return sorted(os.environ)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(str(os.getpid()))
        threading.Thread(target=time.sleep, args=(60,)).start()
    server.run()
