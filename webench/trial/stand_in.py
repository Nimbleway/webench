"""A stand-in model on 127.0.0.1. It speaks enough of Anthropic's Messages API and OpenAI's Responses API for a coding
assistant to start as in a paid run, list its tools and end, so a side's tools are seen without paying for a model."""

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import MappingProxyType, TracebackType
from typing import Any, Self
from urllib.parse import quote, unquote, urlsplit

from webench.harness.answer import ProcessResult
from webench.harness.kinds import HARNESSES
from webench.harness.session import RunProcess, run_process
from webench.models import Harness, Record

START_TIMEOUT_S = 120.0  # a start takes seconds: past this it hangs
MADE_UP_KEY = "a-stand-in-needs-no-key"
DONE = "done"  # what the stand-in says to end a run
MOST_ASKS = 30  # for Codex's tools, as long as it has none
LIST_TOOLS = """// @exec: {"max_output_tokens": 100000}
const left = ALL_TOOLS.filter(tool => tool.name.startsWith("mcp__")).slice(%d);
if (!left.length) await new Promise(resolve => setTimeout(resolve, 1000));
let fits = 1;
while (fits < left.length && JSON.stringify(left.slice(0, fits + 1)).length <= 30000) fits++;
text(JSON.stringify(left.slice(0, fits)));
if (fits < left.length) text("more");
"""
"""Prints Codex's tools after the first so many, as far as they fit. Codex cuts a longer output twice: at 10,000 tokens
unless the first line asks for more, and at 12,000 whatever it asks for. It cuts out the middle, and what is left may
still be a list, of fewer tools."""
USAGE: Mapping[str, int] = MappingProxyType({"input_tokens": 1, "output_tokens": 1})


class GivenTool(Record):
    """One tool of our server as the assistant was given it."""

    name: str  # without the ``mcp__<server>__`` in front
    text: str  # its description and arguments


class _Reply(Record):
    events: tuple[dict[str, Any], ...]
    given: tuple[GivenTool, ...]  # our server's tools, as far as the request shows them


def _given(tools: Iterable[Mapping[str, Any]], text_of: Callable[[Mapping[str, Any]], str]) -> tuple[GivenTool, ...]:
    """Our server's tools among those the assistant has, by name."""
    ours = [
        GivenTool(name=tool["name"].split("__", 2)[2], text=text_of(tool))
        for tool in tools
        if tool["name"].startswith("mcp__")
    ]
    return tuple(sorted(ours, key=lambda tool: tool.name))


def _messages_reply(request: Mapping[str, Any]) -> _Reply:
    """Claude Code sends its tools with the request, so the run can end at once."""
    message = {
        "id": "msg_stand_in",
        "type": "message",
        "role": "assistant",
        "model": request["model"],
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": dict(USAGE),
    }
    ended = {"stop_reason": "end_turn", "stop_sequence": None}
    return _Reply(
        events=(
            {"type": "message_start", "message": message},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": DONE}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": ended, "usage": dict(USAGE)},
            {"type": "message_stop"},
        ),
        given=_given(
            request.get("tools", ()),
            lambda tool: f"{tool.get('description', '')}\n{json.dumps(tool['input_schema'], ensure_ascii=False)}",
        ),
    )


class _Listed(Record):
    """What ``LIST_TOOLS`` printed."""

    tools: tuple[dict[str, str], ...] = ()
    more: bool = False  # the list goes on


def _listed(output: str | Sequence[Mapping[str, str]]) -> _Listed:
    """Codex says how the script ended, then each text it printed. It gives a plain text when it couldn't run one."""
    if isinstance(output, str) or len(output) == 1:
        return _Listed()
    try:
        tools = json.loads(output[1]["text"])
    except json.JSONDecodeError:
        return _Listed()
    return _Listed(tools=tools, more=len(output) > 2)


def _responses_reply(request: Mapping[str, Any]) -> _Reply:
    """Codex sends no tools: it is asked to list them until its servers are up, and then for the rest of the list."""
    lists = [_listed(item["output"]) for item in request["input"] if item["type"] == "custom_tool_call_output"]
    tools = [tool for listed in lists for tool in listed.tools]
    asks = len(lists)
    item: dict[str, Any]
    if (tools and not lists[-1].more) or (not tools and asks == MOST_ASKS):
        content = [{"type": "output_text", "text": DONE, "annotations": []}]
        item = {"type": "message", "id": "msg_stand_in", "role": "assistant", "status": "completed", "content": content}
    else:
        item = {
            "type": "custom_tool_call",
            "id": f"ctc_{asks}",
            "call_id": f"call_{asks}",
            "name": "exec",
            "input": LIST_TOOLS % len(tools),
            "status": "completed",
        }
    usage = {**USAGE, "total_tokens": sum(USAGE.values())}
    ended = {"id": f"resp_{asks}", "status": "completed", "output": [item], "usage": usage}
    return _Reply(
        events=(
            {"type": "response.created", "response": {"id": f"resp_{asks}", "status": "in_progress"}},
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.completed", "response": ended},
        ),
        given=_given(tools, lambda tool: str(tool["description"])),
    )


_REPLIES: Mapping[str, Callable[[Mapping[str, Any]], _Reply]] = MappingProxyType(
    {"v1/messages": _messages_reply, "v1/responses": _responses_reply}
)


class _Server(ThreadingHTTPServer):
    request_queue_size = 128  # every program of a trial may start at once

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler, bind_and_activate=False)
        self.given: dict[str, tuple[GivenTool, ...]] = {}


class _Handler(BaseHTTPRequestHandler):
    """A program's address ends in the name it was started under, so its requests say whose they are."""

    server: _Server

    def do_POST(self) -> None:
        _, name, endpoint = urlsplit(self.path).path.split("/", 2)
        if endpoint not in _REPLIES:
            self.send_error(404)
            return
        reply = _REPLIES[endpoint](json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        if reply.given:
            self.server.given[unquote(name)] = reply.given
        body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in reply.events).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        """Says nothing: the command's own output is what is read."""


class StandInModel:
    """Listens while it is entered. ``run`` starts an assistant's program against it, ``given`` says what tools that
    program had."""

    def __init__(self, run: RunProcess = run_process) -> None:
        self._run = run
        self._server = _Server()
        self._thread = Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        self._server.server_bind()
        self._server.server_activate()
        self._thread.start()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def run(self, harness: Harness, name: str) -> RunProcess:
        """Starts a command as given, with the stand-in in the place of the model and a made-up key in the place of the
        model's."""
        address = f"http://127.0.0.1:{self._server.server_port}/{quote(name, safe='')}"
        model_key = HARNESSES[harness].model_key
        options: tuple[str, ...] = ()
        env_instead = {model_key: MADE_UP_KEY}
        if harness == "codex":
            provider = f'{{name="stand_in",base_url="{address}/v1",wire_api="responses",env_key="{model_key}"}}'
            options = ("-c", 'model_provider="stand_in"', "-c", f"model_providers.stand_in={provider}")
        else:
            env_instead["ANTHROPIC_BASE_URL"] = address

        async def start(
            argv: Sequence[str], *, env: Mapping[str, str], stdin: str, cwd: Path, timeout_s: float
        ) -> ProcessResult:
            return await self._run(
                (*argv[:2], *options, *argv[2:]),
                env={**env, **env_instead},
                stdin=stdin,
                cwd=cwd,
                timeout_s=min(timeout_s, START_TIMEOUT_S),
            )

        return start

    def given(self, name: str) -> tuple[GivenTool, ...]:
        """The tools the program started under ``name`` had, by name. Empty when it had none."""
        return self._server.given.get(name, ())
