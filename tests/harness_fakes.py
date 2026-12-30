"""Fakes and builders the harness tests share: the WebRouter build's environment (nothing installed, no process
started), the agent process and its event streams, a repo root with a small suite, reference runs for budgets, harness
run folders for rules and the report, and the proxy's upstream MCP server."""

import asyncio
import json
import shutil
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool
from pydantic_settings import get_subcommand
from web_router.routing.contract import ToolName
from web_router.routing.data_driven.methods import MethodRow
from web_router.routing.data_driven.providers import Point

from tests.fixtures import SCORER, FakeClock, agent_config, agent_response, model_turn, prompt, web_call
from tests.validation_fakes import data_sets
from webench import api
from webench.api import harness_dry_run, harness_run
from webench.api.harness_run import HarnessRunPlan, plan_harness
from webench.api.models import Check
from webench.cli.settings import AgentRun, Webench
from webench.harness.answer import ProcessResult
from webench.harness.arms import HarnessArm, QuestionBudget
from webench.harness.budget_files import arm_budgets, keep_budgets, resolve_budgets
from webench.harness.budgets import BUDGETS_FILE, BudgetsFile, BudgetSources, Typical
from webench.harness.calls import CallRecord
from webench.harness.pairs import run_pairs
from webench.harness.providers import RESULTS, ProviderResult
from webench.harness.rule_kinds import RuleSet
from webench.harness.rules import RuleResult, check_rules
from webench.harness.run import HarnessAnswer, HarnessRun
from webench.harness.settings import HARNESS_SETTINGS, HarnessSettings, load_harness_settings
from webench.models import AgentConfig, Harness, HarnessSetup, Prompt, Response, Step, Verdict
from webench.parity.facts import ProbeAsk
from webench.store import RunFolder, append_jsonl
from webench.validation.config import SideBuild
from webench.validation.manifest import open_validation

ROOT = Path(__file__).resolve().parents[1]
WAIT_S = 5.0

# --- the WebRouter build's environment -------------------------------------------------------------------------------


SERVER_FACTS = {"tool.web_run": "served", "router.release": "data-driven 0.18.0"}


@dataclass(frozen=True)
class CheckAsked:
    """One provider check the fake was asked for: the one provider it was limited to, and the key names it got."""

    only: str | None
    keys: tuple[str, ...]


class FakeEnvironment:
    """Installs nothing, reads every server as ``SERVER_FACTS`` (the run's with ``of_run``'s over them), names
    ``key_names`` as the build's provider keys and answers the provider check with ``results``, written to the file it
    is given. Records each install, key-name read, server read and check."""

    def __init__(
        self,
        *,
        key_names: Sequence[str] = ("EXA_API_KEY", "NIMBLE_API_KEY"),
        results: Sequence[ProviderResult] = (),
        of_run: Mapping[str, str] | None = None,
    ) -> None:
        self.of_run = of_run or {}
        self.probed: list[ProbeAsk] = []
        self.names = tuple(key_names)
        self.results = list(results)
        self.installed: list[str] = []
        self.key_name_reads: list[Path] = []
        self.checks: list[CheckAsked] = []

    def install(self, webrouter: str, into: Path) -> Path:
        self.installed.append(webrouter)
        return into

    def key_names(self, environment: Path) -> tuple[str, ...]:
        self.key_name_reads.append(environment)
        return self.names

    def server_facts(self, environment: Path, ask: ProbeAsk) -> dict[str, str]:
        self.probed.append(ask)
        return {**SERVER_FACTS, **self.of_run}

    def default_facts(self, webrouter: str) -> dict[str, str]:
        return dict(SERVER_FACTS)

    def check_providers(
        self, environment: Path, keys: Mapping[str, str], only: str | None, out: Path
    ) -> list[ProviderResult]:
        """Writes ``results`` to ``out``, as the check's process does."""
        self.checks.append(CheckAsked(only=only, keys=tuple(sorted(keys))))
        out.write_bytes(RESULTS.dump_json(self.results))
        return self.results


# --- WebRouter as the provider check calls it ------------------------------------------------------------------------

ROUTER_SECRET = "exa-dummy-value-for-tests"


def method_row(method: ToolName, provider: str, mode: str | None = None) -> MethodRow:
    """A row of a build's method table, as ``shipped_methods().rows`` holds it."""
    point = Point(id=f"{provider}.{method}@base", quality=60.0, ci95=3.0, usd_per_1k=5.0, p50_s=1.0)
    return MethodRow(method=method, provider=provider, effort=None, mode=mode, cost=0.005, point=point)


class ProviderNotFoundError(Exception):
    """Named as WebRouter's error for a provider it doesn't serve under that name: the check knows it by name."""


class FakeRouter:
    """``web_router.WebRouter`` as the check uses it: records every call, and answers each (method, provider) by its
    script: ``"ok"``, ``"empty"``, ``"raise"`` (always fails), ``"blip"`` (fails once, then answers),
    ``"missing"`` (ProviderNotFoundError)."""

    def __init__(self, script: dict[tuple[str, str], str]) -> None:
        self.script = script
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self._lock = threading.Lock()

    def count(self, method: str, provider: str) -> int:
        return sum(1 for name, _, kwargs in self.calls if name == method and kwargs["provider"] == provider)

    def _answer(self, method: str, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
        with self._lock:
            self.calls.append((name, args, kwargs))
            seen = self.count(name, kwargs["provider"])
        kind = self.script[(method, kwargs["provider"])]
        if kind == "missing":
            raise ProviderNotFoundError(f"no provider {kwargs['provider']!r}")
        if kind == "raise" or (kind == "blip" and seen == 1):
            raise RuntimeError(f"401 Unauthorized for key {ROUTER_SECRET}: " + "x" * 300)
        return kind

    def search(self, *args: Any, **kwargs: Any) -> Any:
        kind = self._answer("search", "search", args, kwargs)
        return SimpleNamespace(results=[] if kind == "empty" else [{"url": "https://a.example"}])

    def extract(self, *args: Any, **kwargs: Any) -> Any:
        kind = self._answer("extract", "extract", args, kwargs)
        return SimpleNamespace(documents=[] if kind == "empty" else [{"text": "page"}])

    def submit_research(self, *args: Any, **kwargs: Any) -> Any:
        self._answer("research", "submit_research", args, kwargs)
        return SimpleNamespace(job_id="job-1")

    def submit_browse(self, *args: Any, **kwargs: Any) -> Any:
        self._answer("browse", "submit_browse", args, kwargs)
        return SimpleNamespace(job_id="job-2")


class Sleeps:
    def __init__(self) -> None:
        self.waits: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


# --- the agent CLIs' event streams -----------------------------------------------------------------------------------


def claude_stream(server: str, answer: str, *, native: bool = False) -> tuple[str, ...]:
    """A Claude Code run that answered ``answer`` through ``server``; with ``native`` it also used its own WebSearch."""
    events: list[dict[str, Any]] = [
        {
            "type": "system",
            "subtype": "init",
            "tools": [f"mcp__{server}__web_run"],
            "mcp_servers": [{"name": server, "status": "connected"}],
            "claude_code_version": "2.1.341",
        }
    ]
    if native:
        tool_use = {"type": "tool_use", "id": "t1", "name": "WebSearch", "input": {"query": "x"}}
        events.append({"type": "assistant", "message": {"content": [tool_use]}})
    events.append(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": answer,
            "total_cost_usd": 0.25,
            "usage": {"input_tokens": 400, "output_tokens": 60},
        }
    )
    return tuple(json.dumps(event) for event in events)


def codex_stream(answer: str) -> tuple[str, ...]:
    events = [
        {"type": "item.completed", "item": {"id": "m", "type": "agent_message", "text": answer}},
        {"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 0, "output_tokens": 10}},
    ]
    return tuple(json.dumps(event) for event in events)


def json_lines(*events: dict[str, Any]) -> tuple[str, ...]:
    return tuple(json.dumps(event) for event in events)


def noisy_lines(*events: dict[str, Any]) -> tuple[str, ...]:
    """The events as JSON lines, with a line that isn't JSON among them."""
    encoded = [json.dumps(event) for event in events]
    return (*encoded[:1], "not json {", *encoded[1:])


def process_result(
    stream: tuple[str, ...], seconds: float = 12.5, timed_out: bool = False, exit_code: int = 0
) -> ProcessResult:
    """A run that exited with ``exit_code``, or was killed (no exit code) when ``timed_out``."""
    return ProcessResult(lines=stream, timed_out=timed_out, exit_code=None if timed_out else exit_code, seconds=seconds)


def init_event(**overrides: Any) -> dict[str, Any]:
    event = {
        "type": "system",
        "subtype": "init",
        "session_id": "s-1",
        "tools": ["mcp__nimble__nimble_search", "mcp__nimble__nimble_extract"],
        "mcp_servers": [{"name": "nimble", "status": "connected"}],
        "claude_code_version": "2.1.341",
        "model": "claude-opus-5-5",
    }
    return {**event, **overrides}


def result_event(**overrides: Any) -> dict[str, Any]:
    event = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": "Paris is the capital of France [1].",
        "total_cost_usd": 0.1234,
        "num_turns": 4,
        "usage": {
            "input_tokens": 120,
            "cache_creation_input_tokens": 300,
            "cache_read_input_tokens": 5000,
            "output_tokens": 900,
        },
    }
    return {**event, **overrides}


# --- a repo root, a harness plan and the agent process ---------------------------------------------------------------

BUILD = SideBuild(webrouter="webrouter[all]==0.18.0", release="0.18.0")
VERSION = "2.1.341 (Claude Code)"
NIMBLE = HarnessArm(harness="claude-code", server="nimble-mcp")
NIMBLE_TOLD = HarnessArm(harness="claude-code", server="nimble-mcp", cost_budget="told")
WEBROUTER = HarnessArm(harness="claude-code", server="webrouter-mcp")
KEYS = {
    "ANTHROPIC_API_KEY": "sk-ant-test-1111aaaa",
    "NIMBLE_API_KEY": "nimble-test-2222bbbb",
    "OPENAI_API_KEY": "sk-openai-test-3333cccc",
    "EXA_API_KEY": "exa-test-4444dddd",
    "VALAR_API_KEY": "valar-test-5555eeee",
    "WEBENCH_UNRELATED": "1",
}
FRESH_ROWS = [
    {"id": "s1", "tool": "search", "query": "Which river is longest?", "split": "test"},
    {"id": "p1", "tool": "search", "query": "Which picked question is this?", "split": "pick"},
    {"id": "e1", "tool": "extract", "query": "What does https://example.com say?", "split": "test"},
    {"id": "r1", "tool": "research", "query": "Compare the two largest moons.", "split": "test"},
    {"id": "s2", "tool": "search", "query": "Who wrote the 2026 report?", "split": "test"},
]


def fake_version(harness: Harness) -> str:
    return VERSION


def make_root(tmp_path: Path, rows: list[dict[str, str]] = FRESH_ROWS) -> Path:
    """A repo root with the agent settings, a harness settings file of its own bytes, and the suite ``fresh``."""
    root = tmp_path / "repo"
    root.mkdir()
    shutil.copyfile(ROOT / "agent_configs.toml", root / "agent_configs.toml")
    (root / HARNESS_SETTINGS).write_text((ROOT / HARNESS_SETTINGS).read_text() + "\n# this test's own copy\n")
    data_sets(root, rows)
    return root


def plan_for(root: Path, arm: HarnessArm, model: str = "claude-sonnet-5-5", **extra: Any) -> HarnessRunPlan:
    return plan_harness(root, model=model, arm=arm, suite="fresh", build=BUILD, version=fake_version, **extra)


def reference(path: Path) -> Path:
    """A reference run folder whose no-budget nimble-mcp config answered two questions."""
    setup = HarnessSetup(
        harness="claude-code",
        server="nimble-mcp",
        cost_budget="none",
        time_budget="none",
        cli_version=VERSION,
        settings_sha256="a" * 64,
    )
    config = agent_config(side=None, name="claude-sonnet-5-5.claude-code.nimble-mcp", harness=setup)
    _, suite = data_sets(path.parent / f"{path.name}-data")
    folder = open_validation(
        path, suite, prompts=[], configs=[config], requirements=[], versions={"webench": "0.1.0"}, clock=FakeClock()
    )
    for prompt_id, cost, seconds in (("s1", 0.02, 10.0), ("e1", 0.04, 30.0)):
        steps = [model_turn(0.5, latency_s=seconds), web_call(cost=cost)]
        append_jsonl(folder.responses, agent_response(prompt_id, config, steps=steps))
    return path


def answer_to(question: str) -> str:
    return f"The answer to {question}"


CALLS = (
    CallRecord(tool="web_run", args={"task": "find"}, price_usd=0.004, provider="nimble", method="search", seconds=1.5),
    CallRecord(
        tool="web_run", args={"task": "read"}, price_usd=0.002, provider="nimble", method="extract", seconds=0.5
    ),
)


class AgentSeen:
    """One run of the fake agent process: the question it found in its prompt and the env it got."""

    def __init__(self, question: str, env: Mapping[str, str]) -> None:
        self.question = question
        self.env = dict(env)


class FakeAgent:
    """The agent process: finds which of ``questions`` it was asked, writes the proxy's two-call log into its home,
    and answers with a canned stream, unless ``behaviour`` says the run times out, reaches past its server, or
    raises. ``together``: each run waits until that many are under way, so runs made one at a time never end.
    Tracks how many runs were under way at once."""

    def __init__(
        self,
        questions: Sequence[str],
        *,
        server: str = "nimble",
        codex: bool = False,
        behaviour: Mapping[str, str] | None = None,
        together: int = 1,
    ) -> None:
        self.questions = list(questions)
        self.server = server
        self.codex = codex
        self.behaviour = dict(behaviour or {})
        self.together = asyncio.Barrier(together)
        self.seen: list[AgentSeen] = []
        self.out = 0
        self.peak = 0

    def asked(self) -> list[str]:
        return sorted(seen.question for seen in self.seen)

    async def __call__(
        self, argv: Sequence[str], *, env: Mapping[str, str], stdin: str, cwd: Path, timeout_s: float
    ) -> ProcessResult:
        question = next(q for q in self.questions if q in stdin)
        self.seen.append(AgentSeen(question, env))
        self.out += 1
        self.peak = max(self.peak, self.out)
        try:
            async with asyncio.timeout(WAIT_S):
                await self.together.wait()
            kind = self.behaviour.get(question, "ok")
            if kind == "raise":
                raise OSError("the CLI could not start")
            (cwd / "calls.jsonl").write_text("".join(record.model_dump_json() + "\n" for record in CALLS))
            answer = answer_to(question)
            lines = (
                codex_stream(answer) if self.codex else claude_stream(self.server, answer, native=kind == "isolation")
            )
            timed_out = kind == "timeout"
            return ProcessResult(lines=lines, timed_out=timed_out, exit_code=None if timed_out else 0, seconds=7.5)
        finally:
            self.out -= 1


class HarnessApi:
    """``webench.api`` with the harness functions using a fake CLI version (``version``) and a fake agent process;
    records calls."""

    def __init__(self, agent: FakeAgent, version: Callable[[Harness], str] = fake_version) -> None:
        self.agent = agent
        self.version = version
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(api, name)

    def plan_harness(self, *args: Any, **kwargs: Any) -> HarnessRunPlan:
        self.calls.append("plan")
        return harness_run.plan_harness(*args, **{**kwargs, "version": self.version})

    def harness_checks(self, *args: Any, **kwargs: Any) -> list[Check]:
        self.calls.append("checks")
        return harness_dry_run.harness_checks(*args, **kwargs)

    def ask_harness(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append("ask")
        return harness_run.ask_harness(*args, **{**kwargs, "run": self.agent, "environment": FakeEnvironment()})


def harness_command(*extra: str, webrouter: bool = True) -> AgentRun:
    args = ["agent", "--harness", "claude-code", "--model", "claude-sonnet-5-5", "--arm", "nimble-mcp"]
    args += ["--suite", "v2-search", "--release", "0.18.0", "--limit", "2", *extra]
    if webrouter:
        args += ["--webrouter", "webrouter[all]==0.18.0"]
    command = get_subcommand(Webench(_cli_parse_args=args), is_required=True)
    assert isinstance(command, AgentRun)
    return command


# --- reference runs for per-question budgets -------------------------------------------------------------------------

COUNTED = HarnessArm(harness="claude-code", server="nimble-mcp")
COST_TOLD = HarnessArm(harness="claude-code", server="nimble-mcp", cost_budget="told")
TIME_TOLD = HarnessArm(harness="claude-code", server="nimble-mcp", time_budget="told")
BOTH = HarnessArm(harness="codex", server="webrouter-mcp", cost_budget="enforced", time_budget="told")
QUESTIONS = [
    prompt("p1", "search"),
    prompt("p2", "research"),
    prompt("p3", "search"),
    prompt("p4", "extract"),
    prompt("p5", "research"),
]


def harness_agent(arm: HarnessArm) -> AgentConfig:
    """A harness agent config of ``arm`` as a reference run would hold it."""
    setup = HarnessSetup(
        harness=arm.harness,
        server=arm.server,
        cost_budget=arm.cost_budget,
        time_budget=arm.time_budget,
        cli_version="2.1.341 (Claude Code)",
        settings_sha256="a" * 64,
    )
    name = f"claude-sonnet-5-5.{arm.harness}.{arm.server}.{arm.cost_budget}.{arm.time_budget}"
    return agent_config(side=None, name=name, harness=setup)


NO_BUDGET = harness_agent(COUNTED)
TOLD = harness_agent(COST_TOLD)


def ok_answer(prompt_id: str, config: AgentConfig, turns: Sequence[float], webs: Sequence[float | None]) -> Response:
    """An ok answer: model turns of those latencies (each costing model money) and web calls of those costs (each
    taking 5 seconds of its own)."""
    steps: list[Step] = [model_turn(0.5, latency_s=seconds) for seconds in turns]
    steps += [web_call(cost=cost, latency_s=5.0) for cost in webs]
    return agent_response(prompt_id, config, steps=steps)


def harness_settings() -> HarnessSettings:
    return load_harness_settings(ROOT / "harness_configs.toml")


def pairs_of(prompts: Sequence[Prompt]) -> list[tuple[str, str]]:
    return [(p.id, p.vertical) for p in prompts]


def question_budgets(
    folder: Path,
    prompts: Sequence[Prompt],
    arm: HarnessArm,
    sources: BudgetSources,
    settings: HarnessSettings,
    *,
    draw_over: Sequence[Prompt] | None = None,
) -> dict[str, QuestionBudget]:
    """Each prompt's budgets as a run that asks gets them: set (or read back) by ``resolve_budgets``, kept in
    ``folder/budgets.json`` by ``keep_budgets``; ``{}`` for an arm with no budget."""
    stored = resolve_budgets(folder, prompts, arm, sources, settings, draw_over=draw_over)
    keep_budgets(folder, stored)
    return {} if stored is None else arm_budgets(stored, prompts, arm)


def stored_budgets(folder: Path) -> BudgetsFile:
    return BudgetsFile.model_validate_json((folder / BUDGETS_FILE).read_text())


def typical_of(reference: Path, folder: Path) -> Typical:
    """The typical values an arm with both budgets draws from ``reference``, as ``folder/budgets.json`` keeps them."""
    question_budgets(folder, QUESTIONS, BOTH, BudgetSources(reference=reference), harness_settings())
    return stored_budgets(folder).typical


def run_folder(path: Path, configs: Sequence[AgentConfig], lines: Sequence[Response]) -> Path:
    """A reference validation folder at ``path`` holding ``lines`` in that order (a later line is the final one)."""
    _, suite = data_sets(path.parent / f"{path.name}-data")
    folder = open_validation(
        path,
        suite,
        prompts=[prompt(prompt_id) for prompt_id in sorted({line.prompt_id for line in lines})],
        configs=list(configs),
        requirements=["anthropic==2.18.0"],
        versions={"webench": "0.1.0"},
        clock=FakeClock(),
    )
    for line in lines:
        append_jsonl(folder.responses, line)
    return path


def budget_file(path: Path, key: str, typical: float, seed: int, budgets: dict[str, float]) -> Path:
    """A budget file in the original's shape: ``{"typical_usd" or "typical_s", "seed", "budgets"}``."""
    path.write_text(json.dumps({key: typical, "from_runs": 12, "seed": seed, "budgets": budgets}, indent=1))
    return path


# --- harness run folders for rules and the paired report -------------------------------------------------------------

RULES_ROWS = [
    {"id": "s1", "tool": "search", "query": "Which river is longest?", "split": "test"},
    {"id": "s2", "tool": "search", "query": "Who wrote the 2026 report?", "split": "test"},
    {"id": "e1", "tool": "extract", "query": "What does https://example.com say?", "split": "test"},
    {"id": "r1", "tool": "research", "query": "Compare the two largest moons.", "split": "test"},
]
TIMEOUT_ERROR = "timeout: stopped at its time limit after 600 seconds"


def server_config(
    server: str = "webrouter-mcp",
    *,
    cost_budget: str = "none",
    harness: str = "claude-code",
    model: str = "claude-sonnet-5-5",
    tag: str = "",
) -> AgentConfig:
    """A harness agent config; ``tag`` tells apart configs that would otherwise share a name."""
    name = f"{model}.{harness}.{server}" + (f".cost-{cost_budget}" if cost_budget != "none" else "") + tag
    setup = HarnessSetup(
        harness=harness,
        server=server,
        cost_budget=cost_budget,
        cli_version="2.1.341 (Claude Code)",
        settings_sha256="a" * 64,
    )
    return agent_config(model=model, side=None, name=name, harness=setup)


def told_time(server: str, *, time_budget: str, tag: str = "") -> AgentConfig:
    plain = server_config(server, tag=tag)
    assert plain.harness is not None
    setup = plain.harness.model_copy(update={"time_budget": time_budget})
    return agent_config(model=plain.model, side=None, name=f"{plain.name}.time-{time_budget}", harness=setup)


def folder_of(tmp_path: Path, name: str, agent: AgentConfig, *, suite: str = "fresh") -> Path:
    """A harness run folder with ``validation.json`` (naming ``suite``) and ``prompts.jsonl`` of RULES_ROWS, no
    answers."""
    path = tmp_path / name
    _, loaded = data_sets(tmp_path / f"{name}-data", RULES_ROWS)
    prompts = [Prompt.model_validate(row) for row in RULES_ROWS]
    folder = open_validation(
        path,
        loaded,
        prompts=prompts,
        configs=[agent],
        requirements=[],
        versions={"webench": "0.1.0"},
        clock=FakeClock(),
    )
    if suite != "fresh":
        manifest = json.loads(folder.validation.read_text())
        manifest["suite"] = suite
        folder.validation.write_text(json.dumps(manifest))
    return path


def harness_answer(prompt_id: str, vertical: str = "search", status: str = "ok", **fields: object) -> HarnessAnswer:
    return HarnessAnswer.model_validate({"prompt_id": prompt_id, "vertical": vertical, "status": status, **fields})


def run_of(
    tmp_path: Path,
    name: str,
    agent: AgentConfig,
    answers: Sequence[HarnessAnswer],
    *,
    scorer: str | None = SCORER,
    suite: str = "fresh",
) -> HarnessRun:
    """A HarnessRun built directly over a real folder (its suite is read from validation.json)."""
    return HarnessRun(
        folder=folder_of(tmp_path, name, agent, suite=suite),
        config=agent,
        scorer_version=scorer,
        answers={a.prompt_id: a for a in answers},
    )


def store(path: Path, *responses: Response) -> None:
    folder = RunFolder(path)
    for response in responses:
        append_jsonl(folder.responses, response)


def add_verdict(path: Path, scored: Verdict) -> None:
    target = RunFolder(path).verdicts(SCORER)
    target.parent.mkdir(parents=True, exist_ok=True)
    append_jsonl(target, scored)


def checked(rule_set: RuleSet, runs: Sequence[HarnessRun]) -> list[RuleResult]:
    """The rule set over ``runs``, on the pairs ``run_pairs`` reads from them, as ``webench check --rules`` checks."""
    return check_rules(rule_set, runs, run_pairs(rule_set, runs))


def outcomes(results: list[RuleResult]) -> list[tuple[str, str, bool]]:
    assert results
    for result in results:
        assert result.detail.strip()
        assert any(char.isdigit() for char in result.detail), result.detail
    return [(result.rule, result.subject, result.passed) for result in results]


# --- the proxy's upstream MCP server and prices ----------------------------------------------------------------------

NIMBLE_PRICES = harness_settings().nimble.prices


class Hang:
    """A reply that never comes: the call stays in flight until it is cancelled."""


Reply = CallToolResult | Exception | Hang


def text_result(*texts: str, is_error: bool = False, structured: dict[str, Any] | None = None) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=text) for text in texts],
        is_error=is_error,
        structured_content=structured,
    )


class FakeUpstream:
    """The upstream MCP server: lists the given tools, records every call, and answers each tool with its queued
    replies in order (a raised exception for an Exception, no answer for a Hang, setting ``hanging``), else a plain
    "ok"."""

    def __init__(self, tools: list[Tool], replies: Mapping[str, list[Reply]] | None = None) -> None:
        self.tools = tools
        self.replies = {name: list(queue) for name, queue in (replies or {}).items()}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.list_calls = 0
        self.hanging = asyncio.Event()

    async def list_tools(self) -> ListToolsResult:
        self.list_calls += 1
        return ListToolsResult(tools=self.tools)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        self.calls.append((name, dict(arguments)))
        queue = self.replies.get(name)
        reply: Reply = queue.pop(0) if queue else text_result("ok")
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, Hang):
            self.hanging.set()
            await asyncio.Event().wait()
            raise AssertionError("a hanging call is only ever cancelled")
        return reply


class CallLog:
    """The proxy's log: ``logged`` is every record in order, ``results`` those of calls that ended or were never
    sent, without the records logged before a call was sent."""

    def __init__(self) -> None:
        self.logged: list[CallRecord] = []
        self.results: list[CallRecord] = []

    async def __call__(self, record: CallRecord) -> None:
        self.logged.append(record)
        if not record.in_flight:
            self.results.append(record)


def unredacted(text: str) -> str:
    return text


class StepClock:
    """Seconds that advance by ``step`` at every reading."""

    def __init__(self, step: float, start: float = 1000.0) -> None:
        self.step = step
        self.now = start

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def estimate_from(prices: Mapping[tuple[str, str, str | None], float]) -> Any:
    def estimate(provider: str, method: str, mode: str | None) -> float | None:
        return prices.get((provider, method, mode))

    return estimate
