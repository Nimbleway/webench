"""Fakes and builders for the start check, the estimate and the command of ``webench try <experiment.toml>``: an
assistant's program that speaks real HTTP to a stand-in model, the builds behind its servers, earlier runs whose costs
and spread are known, and the command with all of them in place."""

import asyncio
import json
import random
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest
from pydantic_settings import get_subcommand

from tests.fixtures import FakeClock, prompt, web_call
from tests.harness_fakes import KEYS, ROOT, FakeEnvironment, claude_stream, codex_stream, fake_version, process_result
from tests.judge_fakes import FakeJudge, scorer
from tests.trial_asking_fakes import GAIN, project
from tests.trial_fakes import SONNET, Answer, add_answer, experiment, side_config
from tests.validation_fakes import data_sets
from webench import api
from webench.api.runtime import Runtime
from webench.change.rule import ChangeRule
from webench.cli.commands import Commands
from webench.cli.settings import TryChange, Webench
from webench.errors import WebenchError
from webench.harness.answer import ProcessResult
from webench.models import Harness
from webench.trial.plan import TrialPlan
from webench.validation.manifest import open_validation

HTTP_TIMEOUT_S = 10.0
MOST_ASKS = 40  # of an ``exec``: a stand-in that asks more never ends the run

# --- the tools of a server, as each assistant shows them ------------------------------------------------------------


@dataclass(frozen=True)
class Served:
    """A tool as its MCP server lists it. ``arguments``: what each one is."""

    name: str
    description: str
    arguments: Mapping[str, str] = field(default_factory=dict)

    def as_claude_code_sends_it(self, server: str) -> dict[str, Any]:
        properties = {name: {"type": "string", "description": about} for name, about in self.arguments.items()}
        schema = {"type": "object", "properties": properties, "required": [*properties][:1]}
        return {
            "name": f"mcp__{server}__{self.name}",
            "description": self.description,
            "input_schema": {**schema, "additionalProperties": False},
        }

    def as_codex_lists_it(self, server: str) -> dict[str, str]:
        name = f"mcp__{server}__{self.name}"
        arguments = "".join(f"  // {about}\n  {argument}: string;\n" for argument, about in self.arguments.items())
        declared = f"declare const tools: {{ {name}(args: {{\n{arguments}}}): Promise<CallToolResult>; }};"
        text = f"{self.description}\n\nexec tool declaration:\n```ts\n{declared}\n```"
        return {"name": name, "description": text}


SEARCH = Served("search", "Find pages on a subject.", {"query": "What to look up."})
EXTRACT = Served(
    "extract",
    "Read pages you have addresses for. Sources are marked, as in [2].",
    {"urls": "The addresses to read.", "looking_for": "What the pages are read for."},
)
WEB_RUN = Served("web_run", "Runs a request in plain words.", {"prompt": "What to do."})
FETCH_RAW = Served("fetch_raw", "The rest of a cut result.", {"handle": "What an earlier result carried."})
SERVED = (SEARCH, EXTRACT, WEB_RUN)

READ_FILE = {"name": "Read", "description": "Reads a file.", "input_schema": {"type": "object", "properties": {}}}
BUILT_IN_SEARCH = {"type": "web_search_20250305", "name": "web_search", "max_uses": 8}
APPLY_PATCH = {"name": "apply_patch", "description": "The `apply_patch` tool can be used to edit files."}

# --- an assistant's program and its model ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Start:
    """One start of an assistant's program, as ``RunProcess`` is asked for it."""

    argv: tuple[str, ...]
    env: dict[str, str]
    stdin: str
    cwd: Path
    timeout_s: float

    @property
    def model(self) -> str:
        return self.argv[self.argv.index("--model") + 1]

    @property
    def harness(self) -> str:
        return "codex" if self.argv[0] == "codex" else "claude-code"

    def codex_options(self) -> dict[str, Any]:
        """The ``-c key=value`` options as Codex reads them: a dotted key, and a TOML value or else plain text."""
        config: dict[str, Any] = {}
        for flag, option in zip(self.argv, self.argv[1:], strict=False):
            if flag not in ("-c", "--config"):
                continue
            *tables, last = option.partition("=")[0].strip().split(".")
            table = config
            for name in tables:
                table = table.setdefault(name, {})
            table[last] = _toml_value(option.partition("=")[2])
        return config

    def address(self) -> str | None:
        """Where the program looks for its model. None: at the real one."""
        if self.harness == "claude-code":
            return self.env.get("ANTHROPIC_BASE_URL")
        options = self.codex_options()
        provider = options.get("model_provider")
        return None if provider is None else str(options["model_providers"][provider]["base_url"])

    def model_key(self) -> str:
        """The key the program shows its model."""
        if self.harness == "claude-code":
            return self.env["ANTHROPIC_API_KEY"]
        options = self.codex_options()
        return self.env[options["model_providers"][options["model_provider"]]["env_key"]]

    def meets_a_stand_in(self) -> bool:
        address = self.address()
        return address is not None and urlsplit(address).hostname == "127.0.0.1"


def _toml_value(text: str) -> Any:
    try:
        return tomllib.loads(f"value = {text}")["value"]
    except tomllib.TOMLDecodeError:
        return text.strip()


async def _streamed(
    url: str, headers: dict[str, str], body: dict[str, Any], *, last: str, by_name: bool
) -> list[dict[str, Any]]:
    """The server-sent events that answer ``body``, up to the one of type ``last``, where both assistants stop
    reading. An event that no empty line ends never came. ``by_name``: Claude Code goes by an event's name and Codex
    by the type in its data."""
    events: list[dict[str, Any]] = []
    name, data = "", ""
    async with (
        httpx.AsyncClient(trust_env=False, timeout=HTTP_TIMEOUT_S) as client,
        client.stream("POST", url, headers=headers, json=body) as reply,
    ):
        reply.raise_for_status()
        assert reply.headers["content-type"].startswith("text/event-stream")
        async for line in reply.aiter_lines():
            if line.startswith("event:"):
                name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data += line.removeprefix("data:")
            elif not line and data:
                events.append(json.loads(data))
                assert not by_name or events[-1]["type"] == name
                if events[-1]["type"] == last:
                    return events
                name, data = "", ""
    raise AssertionError(f"the stream ended without {last}")


async def _claude_code(start: Start, tools: Sequence[dict[str, Any]]) -> str:
    """What the model says to a Messages request with ``tools``, put together as Anthropic's clients do."""
    address = start.address()
    assert address is not None
    body = {
        "model": start.model,
        "messages": [{"role": "user", "content": [{"type": "text", "text": start.stdin}]}],
        "system": [{"type": "text", "text": "You are an agent."}],
        "tools": [READ_FILE, *tools, BUILT_IN_SEARCH],
        "max_tokens": 128_000,
        "thinking": {"type": "adaptive"},
        "stream": True,
    }
    headers = {"x-api-key": start.model_key(), "anthropic-version": "2023-06-01"}
    url = f"{address.rstrip('/')}/v1/messages?beta=true"
    first, *rest = await _streamed(url, headers, body, last="message_stop", by_name=True)
    assert first["type"] == "message_start"
    assert first["message"]["role"] == "assistant"
    assert first["message"]["usage"].keys() >= {"input_tokens", "output_tokens"}
    said: dict[int, str] = {}
    stopped = None
    for event in rest:
        if event["type"] == "content_block_start":
            said[event["index"]] = event["content_block"]["text"]
        elif event["type"] == "content_block_delta":
            said[event["index"]] += event["delta"]["text"]
        elif event["type"] == "message_delta":
            stopped = event["delta"]["stop_reason"]
            assert event["usage"]["output_tokens"] >= 0
    assert stopped == "end_turn"
    return "".join(said.values())


def _exec_output(script: str, tools: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """What Codex's ``exec`` gives back for a script that prints its tools. No JavaScript runs here: a script that
    doesn't print the list prints nothing, and one that doesn't pick out ``mcp__`` prints Codex's own tools too."""
    head = {"type": "input_text", "text": "Script completed\nWall time 0.1 seconds\nOutput:\n"}
    if not all(part in script for part in ("ALL_TOOLS", "JSON.stringify", "text(")):
        return [head]
    shown = tools if "mcp__" in script else [APPLY_PATCH, *tools]
    return [head, {"type": "input_text", "text": json.dumps(shown, separators=(",", ":"))}]


async def _codex(start: Start, lists: Sequence[Sequence[Mapping[str, str]]]) -> tuple[str, int]:
    """What the model says in the end to Responses requests, and how often it had an ``exec`` run before. Its n-th
    ``exec`` finds the tools of ``lists[n]``, the last of them ever after. Every request holds all that came before."""
    address, options = start.address(), start.codex_options()
    assert address is not None
    assert options["model_providers"][options["model_provider"]]["wire_api"] == "responses"
    asks = 0
    history: list[dict[str, Any]] = [
        {
            "type": "additional_tools",
            "role": "developer",
            "tools": [{"type": "namespace", "name": "functions", "tools": [{"type": "custom", "name": "exec"}]}],
        },
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": start.stdin}]},
    ]
    while True:
        body = {"model": start.model, "stream": True, "input": history, "tool_choice": "auto", "store": False}
        headers = {"authorization": f"Bearer {start.model_key()}"}
        url = f"{address.rstrip('/')}/responses"
        events = await _streamed(url, headers, body, last="response.completed", by_name=False)
        assert events[-1]["response"]["id"]
        items = [event["item"] for event in events if event["type"] == "response.output_item.done"]
        calls = [item for item in items if item["type"] == "custom_tool_call"]
        if not calls:
            parts = [part for item in items if item["type"] == "message" for part in item["content"]]
            return "".join(part["text"] for part in parts if part["type"] == "output_text"), asks
        for call in calls:
            assert call["name"] == "exec"
            output = _exec_output(call["input"], lists[min(asks, len(lists) - 1)])
            history += [call, {"type": "custom_tool_call_output", "call_id": call["call_id"], "output": output}]
            asks += 1
            assert asks <= MOST_ASKS
        history.append({"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "<tools>"}]})


class Program:
    """An assistant's program whose server serves ``lists[0]``, or, to Codex, one list after the other each time it
    looks. It meets its model wherever it is told to, once ``together`` programs have started."""

    def __init__(
        self, *lists: Sequence[Served], server: str = "webrouter", together: asyncio.Barrier | None = None
    ) -> None:
        self.lists = lists or ((),)
        self.server = server
        self.together = together
        self.starts: list[Start] = []
        self.asks: list[int] = []  # by Codex start, how often its ``exec`` was used

    async def __call__(
        self, argv: Sequence[str], *, env: Mapping[str, str], stdin: str, cwd: Path, timeout_s: float
    ) -> ProcessResult:
        start = Start(tuple(argv), dict(env), stdin, cwd, timeout_s)
        self.starts.append(start)
        if self.together is not None:
            async with asyncio.timeout(HTTP_TIMEOUT_S):
                await self.together.wait()
        return process_result(await self.said(start, self.lists))

    async def said(self, start: Start, lists: Sequence[Sequence[Served]]) -> tuple[str, ...]:
        """What the program prints, having met its model."""
        if start.harness == "claude-code":
            tools = [tool.as_claude_code_sends_it(self.server) for tool in lists[0]]
            return claude_stream(self.server, await _claude_code(start, tools))
        listed = [[tool.as_codex_lists_it(self.server) for tool in tools] for tools in lists]
        answer, asks = await _codex(start, listed)
        self.asks.append(asks)
        return codex_stream(answer)


def answer_of(result: ProcessResult) -> str:
    """The answer a program printed."""
    events = [json.loads(line) for line in result.lines]
    return "".join(
        event["result"] if event["type"] == "result" else event["item"]["text"]
        for event in events
        if event["type"] in ("result", "item.completed")
    )


# --- the builds behind the servers, and the assistant as the command starts it --------------------------------------


class Builds(FakeEnvironment):
    """Installs nothing, and remembers which build is where. ``keys_of``: the provider keys that a build reads, if
    they aren't ``key_names``."""

    def __init__(
        self,
        *,
        key_names: Sequence[str] = ("EXA_API_KEY", "NIMBLE_API_KEY"),
        keys_of: Mapping[str, tuple[str, ...]] | None = None,
    ) -> None:
        super().__init__(key_names=key_names)
        self.keys_of = dict(keys_of or {})
        self.at: dict[Path, str] = {}

    def install(self, webrouter: str, into: Path) -> Path:
        self.at[into] = webrouter
        return super().install(webrouter, into)

    def key_names(self, environment: Path) -> tuple[str, ...]:
        return self.keys_of.get(self.at[environment], super().key_names(environment))

    def run_from(self, command: Sequence[str]) -> str:
        """The build whose folder ``command`` names."""
        folders = [folder for folder in self.at if any(str(folder) in part for part in command)]
        return self.at[max(folders, key=lambda folder: len(str(folder)))]


@dataclass(frozen=True)
class Server:
    """The MCP server in an assistant's config: the build it runs from and the settings it gets."""

    build: str
    settings: frozenset[str]


def serves_the_same(server: Server) -> tuple[Served, ...]:
    return SERVED


class Assistant(Program):
    """The assistant's program as the command starts it. It reads its server from its config and has the tools that
    ``serves`` gives that server. ``broken``: the builds whose server keeps the program from starting, and why.
    ``paid`` holds the starts that would have reached the real model."""

    def __init__(
        self,
        builds: Builds,
        serves: Callable[[Server], Sequence[Served]] = serves_the_same,
        *,
        broken: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.builds, self.serves, self.broken = builds, serves, dict(broken or {})
        self.started: list[tuple[Server, str]] = []  # the server and the model of each start
        self.paid: list[Start] = []

    async def __call__(
        self, argv: Sequence[str], *, env: Mapping[str, str], stdin: str, cwd: Path, timeout_s: float
    ) -> ProcessResult:
        start = Start(tuple(argv), dict(env), stdin, cwd, timeout_s)
        self.starts.append(start)
        command, settings = self._server(start)
        server = Server(self.builds.run_from(command), frozenset(settings))
        self.started.append((server, start.model))
        if server.build in self.broken:
            raise FileNotFoundError(self.broken[server.build])
        Path(command[command.index("--log") + 1]).touch()  # as our proxy does once its server is up
        if not start.meets_a_stand_in():
            self.paid.append(start)
            return process_result(claude_stream(self.server, "An answer."))
        return process_result(await self.said(start, [self.serves(server)]))

    def _server(self, start: Start) -> tuple[list[str], dict[str, str]]:
        """The command and the settings of the one server in the program's config."""
        if start.harness == "claude-code":
            config = json.loads(Path(start.argv[start.argv.index("--mcp-config") + 1]).read_text())
            (server,) = config["mcpServers"].values()
            settings = {name: value for name, value in server["env"].items() if not value.startswith("${")}
        else:
            config = tomllib.loads((Path(start.env["CODEX_HOME"]) / "config.toml").read_text())
            (server,) = config["mcp_servers"].values()
            settings = server.get("env", {})
        return [server["command"], *server["args"]], settings


# --- earlier runs, whose costs and spread are known -----------------------------------------------------------------


@dataclass(frozen=True)
class Before:
    """What one assistant and model answered before: today's and a changed version's answer to each of the first
    ``questions`` questions, at a model and a web cost for each side. ``unpriced``: more questions, whose answers cost
    the model nobody knows what."""

    today_usd: tuple[float, float] = (0.08, 0.02)
    changed_usd: tuple[float, float] = (0.08, 0.02)
    model: str = SONNET
    harness: Harness = "claude-code"
    questions: int = 12
    unpriced: int = 0


def earlier_run(root: Path, *before: Before, name: str = "earlier") -> Path:
    """``runs/agent/<name>`` of ``root``. Every answer is as good as the other, and takes 40 s or up to 15% more or
    less, so a gain of half the time stands far out of the spread and one of a thousandth is lost in it."""
    rng = random.Random(7)
    path = root / "runs" / "agent" / name
    asked = {one: experiment({"changed": GAIN}, harness=one.harness, models=(one.model,)) for one in before}
    configs = {
        (one, side): side_config(asked[one], side, one.model) for one, side in product(before, ("today", "changed"))
    }
    _, suite = data_sets(path.parent / f"{name}-data")
    open_validation(
        path,
        suite,
        prompts=[prompt(f"q{n}") for n in range(max(one.questions + one.unpriced for one in before))],
        configs=list(configs.values()),
        requirements=[],
        versions={"webench": "0.1.0"},
        clock=FakeClock(),
    )
    for (one, side), config in configs.items():
        model_usd, web_usd = one.today_usd if side == "today" else one.changed_usd
        for n in range(one.questions + one.unpriced):
            cost: Any = model_usd if n < one.questions else None
            answer = Answer(
                seconds=40 * rng.uniform(0.85, 1.15), model_usd=cost, calls=(web_call(cost=web_usd, latency_s=0.0),)
            )
            add_answer(path, config, f"q{n}", answer)
    return path


def trial_project(
    tmp_path: Path,
    questions: Sequence[dict[str, str]],
    *before: Before,
    judge_usd: float = 0.04,
    bars: ChangeRule | None = None,
) -> Path:
    """A project folder whose earlier run ``runs/agent/earlier`` answered as ``before`` says."""
    root = project(tmp_path, questions, bars)
    release = (ROOT / "release.toml").read_text()
    priced = re.sub(r"(?m)^judge_usd_per_answer = .*$", f"judge_usd_per_answer = {judge_usd}", release)
    (root / "release.toml").write_text(priced)
    earlier_run(root, *(before or (Before(),)))
    return root


# --- the command ----------------------------------------------------------------------------------------------------

ALL_KEYS = {
    **KEYS,
    "PARALLEL_API_KEY": "parallel-test-6666ffff",
    "TAVILY_API_KEY": "tavily-test-7777abab",
    "WEBENCH_UNRELATED": "unrelated-test-8888cdcd",
}


def keys_without(*names: str) -> dict[str, str]:
    assert set(names) <= set(ALL_KEYS)
    return {name: value for name, value in ALL_KEYS.items() if name not in names}


class TrialApi:
    """``webench.api`` with a made-up version of the assistant, its program, the builds and a judge in their places."""

    def __init__(self, assistant: Assistant) -> None:
        self.assistant = assistant
        self.judge = FakeJudge()

    def __getattr__(self, name: str) -> Any:
        return getattr(api, name)

    def UvEnvironment(self, *args: Any, **kwargs: Any) -> Builds:  # noqa: N802 - named as the class it stands for
        return self.assistant.builds

    def plan_trial(self, *args: Any, **kwargs: Any) -> TrialPlan:
        return api.plan_trial(*args, **{**kwargs, "version": fake_version})

    def start_trial(self, *args: Any, **kwargs: Any) -> Any:
        ports = {"environment": self.assistant.builds, "run": self.assistant}
        return api.start_trial(*args, **{**kwargs, **ports})

    def judge_ready(self, env: Mapping[str, str], runtime: object = None, **kwargs: Any) -> Any:
        return api.judge_ready(env, Runtime(scorer=lambda env, policy: scorer(self.judge)), **kwargs)

    def nothing_was_paid(self) -> bool:
        """No provider was checked, no question asked and no answer judged."""
        paid = (self.assistant.builds.checks, self.assistant.paid, self.judge.gathered, self.judge.scored)
        return not any(paid)


def try_command(*args: str) -> TryChange:
    command = get_subcommand(Webench(_cli_parse_args=["try", *args]), is_required=True)
    assert isinstance(command, TryChange)
    return command


@dataclass(frozen=True)
class Ended:
    code: int
    text: str  # everything it printed


def run_try(trial: TrialApi, root: Path, env: dict[str, str], capsys: pytest.CaptureFixture[str], *args: str) -> Ended:
    """``webench try`` with ``args`` to its end. An error of the api's is printed and exits 2, as for any command."""
    capsys.readouterr()
    try:
        code, error = Commands(trial, root, env).try_change(try_command(*args)), ""
    except WebenchError as refused:
        code, error = 2, "\n".join([str(refused), *getattr(refused, "__notes__", ())])
    printed = capsys.readouterr()
    return Ended(code, f"{printed.out}\n{printed.err}\n{error}")


def everything_in(folder: Path) -> dict[Path, bytes | None]:
    """Each file and folder under ``folder``, with the file's content."""
    return {path: path.read_bytes() if path.is_file() else None for path in folder.rglob("*")}


# --- the figures in a text ------------------------------------------------------------------------------------------


def amounts(text: str) -> set[float]:
    """The dollar amounts in ``text``, to the cent."""
    return {round(float(usd.replace(",", "")), 2) for usd in re.findall(r"\$\s?(\d[\d,]*(?:\.\d+)?)", text)}


def lacks_shares(text: str, shares: Sequence[float]) -> list[float]:
    """Those of ``shares`` that ``text`` doesn't print, as ``12%`` or ``0.12``, each as often as it is in ``shares``. A
    percent off is still that share: "<1%" is how a very small one may be printed."""
    percents = [float(share) for share in re.findall(r"(\d+(?:\.\d+)?)\s?%", text)]
    percents += [100 * float(share) for share in re.findall(r"(?<![\d.$])([01]\.\d+)(?![\d.]*\s?%)", text)]
    missing = []
    for share in sorted(shares):
        nearest = min(percents, key=lambda percent: abs(percent - 100 * share), default=None)
        if nearest is None or abs(nearest - 100 * share) > 1.0:
            missing.append(share)
        else:
            percents.remove(nearest)
    return missing


def counts(text: str, number: int, what: str) -> bool:
    """Whether ``text`` says that there are ``number`` of ``what``: "3 search questions", "search: 3"."""
    pattern = rf"(?i)(?<![\d.$]){number}\s+(?:\w+\s+){{0,2}}{what}|\b{what}\w*\W+{number}(?![\d.]*\d)"
    return re.search(pattern, text) is not None
