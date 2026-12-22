"""Runtime parity with the earlier research harness: the provider check before a WebRouter arm asks anything,
model prices from the harness settings, the proxy's WebRouter attempts and job costs, the Nimble-only arm's keys
and document parser, and the evidence fallback for an answer that used every evidence vendor but Nimble."""

import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from mcp.client.client import Client
from mcp.types import Tool
from web_router.mcp.chains import CHAIN_OF
from web_router.mcp.routing_config import McpRouting
from web_router.providers.auto import AutoExtractProvider

from tests.fixtures import agent_config, agent_response, model_turn, prompt, web_call
from tests.harness_fakes import (
    KEYS,
    NIMBLE,
    ROUTER_SECRET,
    WEBROUTER,
    CallLog,
    FakeAgent,
    FakeEnvironment,
    FakeRouter,
    FakeUpstream,
    Reply,
    Sleeps,
    StepClock,
    estimate_from,
    make_root,
    method_row,
    plan_for,
    text_result,
    unredacted,
)
from webench.api.harness_run import HARNESS_EVIDENCE, ask_harness
from webench.errors import InvalidAgentConfigs, NoNeutralEvidenceVendor, ProvidersFailing
from webench.harness.answer import ProcessResult, answer_line
from webench.harness.arms import HarnessArm
from webench.harness.calls import CallRecord
from webench.harness.nimble_only import nimble_only_router
from webench.harness.plan import UNUSED_MAX_CALLS, UNUSED_MAX_TURNS, harness_config
from webench.harness.providers import (
    NOTE_MAX_CHARS,
    ProviderResult,
    check_providers,
    failing,
    provider_table,
    submitted,
)
from webench.harness.proxy.server import ProxyRules, proxy_server
from webench.harness.settings import HARNESS_SETTINGS, ProviderCheckSettings, load_harness_settings
from webench.scoring.policy import DEFAULT_POLICY
from webench.scoring.protocol import ScoreItem
from webench.scoring.used import vendors_used
from webench.scoring.web_evals import to_judge_input, web_evals_scorer
from webench.validation.config import SideBuild

ROOT = Path(__file__).resolve().parents[1]
BUILD = SideBuild(webrouter="webrouter[all]==0.18.0", release="0.18.0")
NIMBLE_ONLY = HarnessArm(harness="claude-code", server="webrouter-nimble-only")
CHECK = ProviderCheckSettings(
    query="Who won the 2026 cup?",
    url="https://example.com/report.html",
    extra_search=["parallel-mcp", "exa-mcp"],
    workers=3,
    retry_wait_s=2.5,
    known_fail=["search:brave", "extract:firecrawl"],
)
SECRET = ROUTER_SECRET
CREDENTIAL_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_CREDENTIALS")


# --- P1: the table of backends to check ------------------------------------------------------------------------------


def test_provider_table_lists_each_methods_providers_sorted_plus_the_extra_search_routes() -> None:
    rows = [
        method_row("search", "exa", "fast"),
        method_row("search", "brave"),
        method_row("search", "exa", "deep"),
        method_row("extract", "nimble"),
        method_row("research", "parallel", "pro"),
        method_row("research", "exa"),
    ]

    assert provider_table(rows, CHECK) == {
        "search": ["brave", "exa", "exa-mcp", "parallel-mcp"],
        "extract": ["nimble"],
        "research": ["exa", "parallel"],
    }


# --- P2: one call per backend ----------------------------------------------------------------------------------------


def redact(text: str) -> str:
    return text.replace(SECRET, "$EXA_API_KEY")


SCRIPT = {
    ("search", "exa"): "ok",
    ("search", "brave"): "raise",
    ("search", "you"): "blip",
    ("search", "ghost"): "missing",
    ("search", "tavily"): "empty",
    ("extract", "nimble"): "ok",
    ("extract", "firecrawl"): "empty",
    ("research", "parallel"): "ok",
    ("browse", "browserbase"): "ok",
}
TABLE = {
    "search": ["brave", "exa", "ghost", "tavily", "you"],
    "extract": ["firecrawl", "nimble"],
    "research": ["parallel"],
    "browse": ["browserbase"],
}


def test_check_providers_makes_one_small_call_per_backend_and_retries_a_failure_once() -> None:
    router = FakeRouter(SCRIPT)
    sleeps = Sleeps()

    results = check_providers(router, TABLE, CHECK, redact=redact, sleep=sleeps, estimate=estimate_from({}))

    by = {(r.method, r.provider): r for r in results}  # a retry's row comes after its first attempt's
    assert len(results) == 11  # 9 backends, and a second row for each of the 2 retried
    assert set(by) == set(SCRIPT)

    assert by["search", "exa"].ok is True
    assert by["search", "exa"].note == "1 results"
    assert by["search", "you"].ok is True  # its retry answered: the second result counts
    assert by["search", "you"].note == "1 results"
    assert by["search", "tavily"].ok is False
    assert by["extract", "nimble"].ok is True
    assert by["extract", "firecrawl"].ok is False
    assert by["research", "parallel"].ok is True
    assert by["research", "parallel"].note == "job accepted"
    assert by["browse", "browserbase"].ok is True

    brave = by["search", "brave"]
    assert brave.ok is False
    message = f"401 Unauthorized for key {SECRET}: " + "x" * 300
    assert brave.note == f"RuntimeError: {message.replace(SECRET, '$EXA_API_KEY')[:160]}"
    assert SECRET not in brave.note

    ghost = by["search", "ghost"]
    assert ghost.ok is None
    assert ghost.note.startswith("n/a")

    assert {key for key, r in by.items() if r.known} == {("search", "brave"), ("extract", "firecrawl")}

    assert router.count("search", "exa") == 1
    assert router.count("search", "ghost") == 1  # not served is not a failure: never retried
    assert router.count("search", "brave") == 1  # a known failure isn't retried: it would only spend again
    assert router.count("search", "you") == 2
    assert router.count("search", "tavily") == 2
    assert router.count("extract", "firecrawl") == 1
    assert router.count("extract", "nimble") == 1
    assert sleeps.waits and set(sleeps.waits) == {2.5}

    calls = {(name, kwargs["provider"]): (args, kwargs) for name, args, kwargs in router.calls}
    assert calls["search", "exa"] == (
        ("Who won the 2026 cup?",),
        {"provider": "exa", "max_results": 1, "data_apis": False},
    )
    assert calls["extract", "nimble"] == (
        ("https://example.com/report.html",),
        {"provider": "nimble", "data_apis": False},
    )
    assert calls["submit_research", "parallel"] == (
        ("Who won the 2026 cup?",),
        {"provider": "parallel", "effort": "low"},
    )
    assert calls["submit_browse", "browserbase"] == (
        ("Open the page and report its title.",),
        {"provider": "browserbase", "start_url": "https://example.com/report.html", "max_steps": 1},
    )


def test_a_retried_backend_keeps_both_billed_attempts_and_is_judged_by_its_retry() -> None:
    router = FakeRouter({("search", "you"): "blip", ("search", "tavily"): "empty", ("search", "exa"): "ok"})
    prices = estimate_from(
        {("you", "search", None): 0.01, ("tavily", "search", None): 0.02, ("exa", "search", None): 0.03}
    )

    results = check_providers(
        router, {"search": ["exa", "tavily", "you"]}, CHECK, redact=redact, sleep=Sleeps(), estimate=prices
    )

    rows = sorted((r.provider, r.retry, r.ok) for r in results)
    assert rows == [
        ("exa", False, True),
        ("tavily", False, False),
        ("tavily", True, False),
        ("you", False, False),
        ("you", True, True),
    ]
    assert len(submitted(results)) == len(router.calls) == 5
    assert sum(r.list_price_usd or 0.0 for r in submitted(results)) == pytest.approx(0.03 + 2 * 0.02 + 2 * 0.01)
    assert [(r.provider, r.retry) for r in failing(results)] == [("tavily", True)]


def test_check_providers_never_sleeps_when_nothing_fails() -> None:
    router = FakeRouter({("search", "exa"): "ok", ("extract", "nimble"): "ok"})
    sleeps = Sleeps()

    results = check_providers(
        router,
        {"search": ["exa"], "extract": ["nimble"]},
        CHECK,
        redact=redact,
        sleep=sleeps,
        estimate=estimate_from({}),
    )

    assert sorted((r.method, r.provider, r.ok, r.known) for r in results) == [
        ("extract", "nimble", True, False),
        ("search", "exa", True, False),
    ]
    assert sleeps.waits == []
    assert len(router.calls) == 2


# --- P3: which failures stop the run ---------------------------------------------------------------------------------


def result(method: str, provider: str, ok: bool | None, *, known: bool = False) -> ProviderResult:
    return ProviderResult(method=method, provider=provider, ok=ok, note="n", seconds=0.1, known=known)


def test_failing_keeps_only_unknown_failures() -> None:
    results = [
        result("search", "exa", True),
        result("search", "brave", False, known=True),
        result("search", "ghost", None),
        result("extract", "firecrawl", False),
        result("research", "you", None, known=True),
        result("browse", "browserbase", False),
    ]

    assert failing(results) == [result("extract", "firecrawl", False), result("browse", "browserbase", False)]
    assert failing([result("search", "brave", False, known=True), result("search", "exa", True)]) == []


# --- P4: the check runs before a WebRouter arm asks anything ---------------------------------------------------------


BROKEN = [
    result("search", "exa", True),
    result("search", "brave", False),
    result("extract", "firecrawl", False),
    result("search", "you", False, known=True),
    result("research", "ghost", None),
]


@pytest.mark.parametrize("arm", [WEBROUTER, NIMBLE_ONLY], ids=["webrouter-mcp", "webrouter-nimble-only"])
def test_ask_harness_stops_before_asking_when_a_provider_fails(tmp_path: Path, arm: HarnessArm) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, arm, limit=1)
    agent = FakeAgent([p.text for p in plan.prompts], server="webrouter")
    environment = FakeEnvironment(results=BROKEN)

    with pytest.raises(ProvidersFailing) as refused:
        ask_harness(root, plan, KEYS, run=agent, environment=environment)

    assert "search:brave" in str(refused.value)
    assert "extract:firecrawl" in str(refused.value)
    assert "search:you" not in str(refused.value)
    assert "research:ghost" not in str(refused.value)
    assert len(environment.checks) == 1
    assert agent.seen == []


@pytest.mark.parametrize("arm", [WEBROUTER, NIMBLE_ONLY], ids=["webrouter-mcp", "webrouter-nimble-only"])
def test_ask_harness_runs_when_only_known_failures_fail(tmp_path: Path, arm: HarnessArm) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, arm, limit=1)
    agent = FakeAgent([p.text for p in plan.prompts], server="webrouter")
    environment = FakeEnvironment(results=[result("search", "exa", True), result("search", "you", False, known=True)])

    tally = ask_harness(root, plan, KEYS, run=agent, environment=environment).tally

    assert len(environment.checks) == 1
    assert len(agent.seen) == 1
    assert tally.answered == 1


def test_ask_harness_never_checks_providers_for_the_nimble_mcp_arm(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, NIMBLE, limit=1)
    agent = FakeAgent([p.text for p in plan.prompts])
    environment = FakeEnvironment(results=BROKEN)

    tally = ask_harness(root, plan, KEYS, run=agent, environment=environment).tally

    assert environment.checks == []
    assert len(agent.seen) == 1
    assert tally.answered == 1


def test_ask_harness_skips_the_provider_check_when_told(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, WEBROUTER, limit=1)
    agent = FakeAgent([p.text for p in plan.prompts], server="webrouter")
    environment = FakeEnvironment(results=BROKEN)

    tally = ask_harness(root, plan, KEYS, run=agent, environment=environment, skip_provider_check=True).tally

    assert environment.checks == []
    assert len(agent.seen) == 1
    assert tally.answered == 1


# --- P5: model prices from the harness settings ----------------------------------------------------------------------


def config_for(model: str, arm: HarnessArm = NIMBLE) -> Any:
    settings = load_harness_settings(ROOT / HARNESS_SETTINGS)
    return harness_config(settings, model, arm, BUILD, "2.1.341 (Claude Code)")


def test_harness_config_takes_model_prices_and_budget_from_the_harness_settings() -> None:
    expected = {
        "claude-sonnet-5-5": (2.0, 10.0, 1.0),  # agent_configs.toml says a $0.36 budget: the harness file wins
        "gpt-6.2-astra": (10.0, 50.0, 1.0),
        "claude-opus-5-5": (4.0, 20.0, 1.0),  # in no [[model]] of agent_configs.toml
        "gpt-6.2-sol": (2.0, 10.0, 1.0),
    }
    for model, prices in expected.items():
        config = config_for(model)
        assert (config.price_in_per_m, config.price_out_per_m, config.budget_usd) == prices, model
        assert (config.max_calls, config.max_turns) == (UNUSED_MAX_CALLS, UNUSED_MAX_TURNS), model
        assert config.model == model


def test_harness_config_refuses_a_model_missing_from_the_harness_settings() -> None:
    with pytest.raises(InvalidAgentConfigs) as refused:
        config_for("gpt-6.1-sol")  # a [[model]] in agent_configs.toml, but not in [models] of harness_configs.toml
    assert "harness_configs.toml" in str(refused.value)
    assert "gpt-6.1-sol" in str(refused.value)


# --- P6, P7: the proxy logs WebRouter's attempts and replaces a job's estimate by its stated cost ---------------------


async def webrouter_records(replies: dict[str, list[Reply]], calls: list[tuple[str, dict[str, Any]]]) -> Any:
    tools = [Tool(name=name, description=name, input_schema={"type": "object", "properties": {}}) for name in replies]
    upstream = FakeUpstream(tools, replies=replies)
    log = CallLog()
    records = log.results
    estimate = estimate_from({("parallel", "research", "pro"): 0.10})
    proxy = await proxy_server(
        upstream, ProxyRules(price="webrouter"), estimate, log, StepClock(1.0), name="webrouter", redact=unredacted
    )
    async with Client(proxy) as client:
        for tool, args in calls:
            await client.call_tool(tool, args)
    return records


async def test_proxy_logs_webrouters_attempts() -> None:
    attempts = [
        {"id": "search:you:fast", "ok": False, "error": "402 Payment Required", "seconds": 0.4},
        {"id": "search:exa:fast", "ok": True, "cost_usd": 0.012, "seconds": 1.1},
    ]
    replies: dict[str, list[Reply]] = {
        "web_run": [
            text_result(
                structured={"tool": "search", "provider": "exa", "cost_usd": 0.012, "decision": {"attempts": attempts}}
            ),
            text_result(structured={"tool": "search", "provider": "exa", "cost_usd": 0.01}),
        ]
    }

    records = await webrouter_records(replies, [("web_run", {}), ("web_run", {})])

    assert len(records) == 2
    assert records[0].model_dump().get("attempts") == attempts
    assert "attempts" in records[1].model_dump()
    assert records[1].model_dump()["attempts"] is None


async def test_proxy_charges_a_jobs_stated_cost_in_place_of_its_start_estimate_once() -> None:
    started = {
        "tool": "research",
        "handle": "r1",
        "job_id": "trun_1",
        "provider": "parallel",
        "state": "running",
        "truncated": False,
        "decision": {"params": {"effort": "pro"}},
    }
    replies: dict[str, list[Reply]] = {
        "web_run": [text_result(structured=started)],
        "research_status": [
            text_result(structured={"handle": "r1", "state": "completed", "cost_usd": 0.13}),
            text_result(structured={"handle": "r1", "state": "completed", "cost_usd": 0.13}),
            text_result(structured={"handle": "r2", "state": "completed", "cost_usd": 0.05}),
        ],
    }
    calls: list[tuple[str, dict[str, Any]]] = [
        ("web_run", {}),
        ("research_status", {"handle": "r1"}),
        ("research_status", {"handle": "r1"}),
        ("research_status", {"handle": "r2"}),
    ]

    records = await webrouter_records(replies, calls)

    assert [record.tool for record in records] == ["web_run", "research_status", "research_status", "research_status"]
    assert [record.price_usd for record in records] == pytest.approx([0.10, 0.03, 0.0, 0.05])
    assert [record.spent_usd for record in records] == pytest.approx([0.10, 0.13, 0.13, 0.18])


# --- P8, P9: the Nimble-only arm -------------------------------------------------------------------------------------


def test_ask_harness_gives_the_nimble_only_arm_only_nimbles_key(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, NIMBLE_ONLY, limit=1)
    agent = FakeAgent([p.text for p in plan.prompts], server="webrouter")
    keys = {**KEYS, "PARALLEL_API_KEY": "parallel-test-6666ffff", "TAVILY_API_KEY": "tvly-test-7777gggg"}

    ask_harness(root, plan, keys, run=agent, environment=FakeEnvironment(results=[result("search", "nimble", True)]))

    assert len(agent.seen) == 1
    env = agent.seen[0].env
    assert env["ANTHROPIC_API_KEY"] == KEYS["ANTHROPIC_API_KEY"]
    assert env["NIMBLE_API_KEY"] == KEYS["NIMBLE_API_KEY"]
    assert not {"EXA_API_KEY", "PARALLEL_API_KEY", "TAVILY_API_KEY", "OPENAI_API_KEY", "VALAR_API_KEY"} & set(env)


def test_nimble_only_router_has_no_local_document_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.endswith(CREDENTIAL_SUFFIXES):
            monkeypatch.delenv(name)
    monkeypatch.setenv("WEB_ROUTER_MCP_ROUTER", "data-driven")
    monkeypatch.setenv("NIMBLE_API_KEY", "test-not-a-key")
    routing = McpRouting.from_environ()

    router = nimble_only_router(routing)
    control = routing.build().get_extract_provider("auto")

    extract = router.get_extract_provider("auto")
    assert isinstance(control, AutoExtractProvider) and control.document_parser == "liteparse"
    assert isinstance(extract, AutoExtractProvider)
    assert extract.document_parser is None
    assert CHAIN_OF["extract"](router, "auto") == ("nimble",)
    assert CHAIN_OF["search"](router, "auto") == ("nimble",)


# --- P10: the evidence fallback --------------------------------------------------------------------------------------


def harness_answer(n: int, *served_by: str) -> ScoreItem:
    """A harness answer to ``question n`` whose web calls were served as ``served_by`` names them."""
    config = agent_config(side=None, name="claude-sonnet-5-5.claude-code.webrouter-mcp")
    steps = [model_turn(), *(web_call(method=s.split(":")[0], served_by=s) for s in served_by), model_turn()]
    answer = agent_response("p1", config, steps=steps).model_copy(update={"text": f"routed answer {n}"})
    return ScoreItem(
        prompt=prompt("p1", text=f"question {n}"), response=answer, vendor="", also_used=vendors_used(answer)
    )


def picks(pick: Callable[[ScoreItem], str], items: list[ScoreItem]) -> list[str]:
    try:
        return [pick(item) for item in items]
    except NoNeutralEvidenceVendor as error:
        pytest.fail(f"an answer that used exa and parallel must be checked with only nimble excluded: {error}")


def test_a_harness_answer_that_used_exa_and_parallel_is_checked_with_only_nimble_excluded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VALAR_API_KEY", raising=False)  # building the scorer makes no call
    scorer = web_evals_scorer(policy=HARNESS_EVIDENCE)
    judge: Any = scorer.judge
    both = [harness_answer(n, "search:exa", "research:parallel", "extract:nimble") for n in range(12)]
    assert both[0].also_used == ("exa", "parallel", "nimble")

    chosen = picks(scorer.evidence_vendor, both)

    assert chosen == [
        judge.evidence_provider_for(to_judge_input(item, as_asked=False), exclude=["nimble"]) for item in both
    ]
    assert set(chosen) <= {"exa", "parallel"}

    only_exa = [harness_answer(n, "search:exa") for n in range(12)]
    assert {scorer.evidence_vendor(item) for item in only_exa} == {"parallel"}

    plain = web_evals_scorer(policy=DEFAULT_POLICY)
    with pytest.raises(NoNeutralEvidenceVendor):
        plain.evidence_vendor(both[0])


PROCESS = ProcessResult(lines=(), timed_out=False, exit_code=0, seconds=3.0)


PENDING = {
    "tool": "research",
    "handle": "r1",
    "job_id": "trun_1",
    "provider": "parallel",
    "state": "running",
    "truncated": False,
    "note": "Still running after 30s: poll it with research_status and handle r1.",
    "decision": {"params": {"effort": "pro"}},
}


def finished(cost_usd: float, handle: str = "r1") -> dict[str, Any]:
    """A finished research status as WebRouter 0.18.0 shapes it (``shape_research``): no ``job_id``, no ``tool``."""
    return {
        "provider": "parallel",
        "query": "q",
        "state": "completed",
        "answer": "a",
        "cost_usd": cost_usd,
        "handle": handle,
        "truncated": False,
    }


async def job_records(settled_usd: float, polls: int = 1) -> list[CallRecord]:
    replies: dict[str, list[Reply]] = {
        "web_run": [text_result(structured=PENDING)],
        "research_status": [text_result(structured=finished(settled_usd)) for _ in range(polls)],
    }
    calls: list[tuple[str, dict[str, Any]]] = [("web_run", {"prompt": "q"})]
    calls += [("research_status", {"handle": "r1"})] * polls
    records: list[CallRecord] = await webrouter_records(replies, calls)
    return records


async def test_a_finished_jobs_stated_cost_settles_by_its_handle_once() -> None:
    records = await job_records(0.13, polls=2)

    assert [record.price_usd for record in records] == pytest.approx([0.10, 0.03, 0.0])
    assert records[-1].spent_usd == pytest.approx(0.13)


async def test_a_job_finished_on_its_start_is_not_charged_again_by_a_later_poll() -> None:
    replies: dict[str, list[Reply]] = {
        "web_run": [text_result(structured=finished(0.13) | {"tool": "research"})],
        "research_status": [text_result(structured=finished(0.13))],
    }

    records = await webrouter_records(replies, [("web_run", {"prompt": "q"}), ("research_status", {"handle": "r1"})])

    assert [record.price_usd for record in records] == pytest.approx([0.13, 0.0])
    assert records[0].handle == "r1"
    assert records[-1].spent_usd == pytest.approx(0.13)


async def test_a_job_settled_below_its_start_price_nets_into_the_start_as_a_reported_fee() -> None:
    records = await job_records(0.06)

    line = answer_line("q1", "claude-code", "webrouter", PROCESS, records, None)

    start, settlement = line.calls
    assert start.fee_usd is not None and math.isclose(start.fee_usd, 0.06)
    assert settlement.fee_usd == 0.0
    assert settlement.fee_source == "reported"
    assert (settlement.served_by, settlement.method) == ("parallel", "research")


class StraddlingRouter(FakeRouter):
    """Fails every search with the key starting a few characters before the error note's cut."""

    def search(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("x" * (NOTE_MAX_CHARS - 5) + SECRET)


def test_a_provider_check_error_is_redacted_before_it_is_cut() -> None:
    results = check_providers(
        StraddlingRouter({}), {"search": ["exa"]}, CHECK, redact=redact, sleep=Sleeps(), estimate=estimate_from({})
    )

    assert SECRET[:5] not in results[0].note
