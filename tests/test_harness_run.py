"""``webench agent --harness`` end to end, offline: the plan (config, questions, folder, budgets), asking each question
with one run of a fake agent process, resuming, the spend cap, the dry run's checks, and the CLI."""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import FakeClock, agent_config
from tests.harness_fakes import (
    BUILD,
    KEYS,
    NIMBLE,
    NIMBLE_TOLD,
    VERSION,
    WEBROUTER,
    FakeAgent,
    FakeEnvironment,
    HarnessApi,
    answer_to,
    claude_stream,
    fake_version,
    harness_command,
    json_lines,
    make_root,
    plan_for,
    process_result,
    question_budgets,
    reference,
)
from tests.v2_root import V2_ROOT
from tests.validation_fakes import data_sets
from webench.agent import prompt as agent_prompt
from webench.api import harness_run
from webench.api.harness_dry_run import harness_checks
from webench.api.harness_run import HARNESS_EVIDENCE, HarnessAsked, HarnessRunPlan, ask_harness, plan_harness
from webench.api.models import Check
from webench.cli.commands import Commands
from webench.cli.settings import AgentRun
from webench.errors import InvalidAgentConfigs
from webench.harness.answer import ProcessResult, answer_line
from webench.harness.arms import HarnessArm
from webench.harness.budgets import BudgetSources
from webench.harness.events import parse_claude_code
from webench.harness.plan import harness_config
from webench.harness.settings import HARNESS_SETTINGS, ModelPrices, load_harness_settings
from webench.hashing import agent_config_hash, validation_run_hash
from webench.models import AgentConfig, Response
from webench.rules import final_responses
from webench.store import RunFolder, append_jsonl, read_jsonl
from webench.validation.manifest import open_validation, read_validation
from webench.validation.records import lost_response
from webench.vendors.keys import JUDGE_KEYS

ROOT = V2_ROOT
CODEX = HarnessArm(harness="codex", server="nimble-mcp")
LETTERS = [
    {"id": letter, "tool": "search", "query": f"Question {word} please?", "split": "test"}
    for letter, word in (("a", "alpha"), ("b", "bravo"), ("c", "charlie"), ("d", "delta"), ("e", "echo"))
]


class Versions:
    """The CLI version callable: records which harness it was asked about."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def __call__(self, harness: str) -> str:
        self.asked.append(harness)
        return VERSION


def files_under(path: Path) -> set[Path]:
    return set(path.rglob("*"))


def finals_of(folder: Path, config: AgentConfig) -> dict[str, Response]:
    config_hash = agent_config_hash(config)
    return {
        prompt_id: response
        for (prompt_id, key), response in final_responses(read_jsonl(RunFolder(folder).responses, Response)).items()
        if key == config_hash
    }


def test_plan_harness_builds_the_config_questions_folder_and_budgets(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    versions = Versions()
    plain = plan_harness(root, model="claude-sonnet-5-5", arm=NIMBLE, suite="fresh", build=BUILD, version=versions)

    assert versions.asked == ["claude-code"]
    settings = load_harness_settings(root / HARNESS_SETTINGS)
    assert plain.config == harness_config(settings, "claude-sonnet-5-5", NIMBLE, BUILD, VERSION)
    assert plain.arm == NIMBLE
    assert plain.settings == settings
    assert plain.suite.name == "fresh"
    assert [p.id for p in plain.prompts] == ["s1", "e1", "r1", "s2"]
    assert plain.budgets == {}
    assert plain.folder.parent == root / "runs" / "agent"
    assert re.fullmatch(rf"fresh-[0-9a-f]{{8}}-{re.escape(plain.config.name)}", plain.folder.name)
    assert not (root / "runs").exists()

    assert [p.id for p in plan_for(root, NIMBLE, ids=["s2", "p1", "s1"]).prompts] == ["s1", "s2"]
    assert [p.id for p in plan_for(root, NIMBLE, ids=["s2", "r1", "s1"], limit=2).prompts] == ["s1", "r1"]
    assert [p.id for p in plan_for(root, NIMBLE, limit=3).prompts] == ["s1", "e1", "r1"]
    named = plan_for(root, NIMBLE, name="try1", limit=1)
    assert named.folder == plain.folder.with_name(plain.folder.name + "-try1")

    ref = reference(tmp_path / "ref")
    drawn = plan_for(root, NIMBLE_TOLD, budgets_from=ref)
    assert drawn.folder.name.endswith("-claude-sonnet-5-5.claude-code.nimble-mcp.cost-told")
    assert not (root / "runs").exists()
    assert drawn.budgets_file is not None and drawn.budgets_file.source == str(ref.resolve())
    assert sorted(drawn.budgets) == ["e1", "r1", "s1", "s2"]
    assert all(budget.cost_usd is not None and budget.time_s is None for budget in drawn.budgets.values())
    kept = question_budgets(drawn.folder, drawn.prompts, NIMBLE_TOLD, BudgetSources(reference=ref), settings)
    assert drawn.budgets == kept


def test_editing_the_agent_loops_limits_keeps_a_harness_configs_hash(tmp_path: Path) -> None:
    """No agent CLI obeys ``agent_configs.toml``'s call and turn limits: editing them must not refuse a resume."""
    root = make_root(tmp_path)
    before = plan_for(root, NIMBLE).config
    settings = root / "agent_configs.toml"
    settings.write_text(
        settings.read_text().replace("max_calls = 10", "max_calls = 3").replace("max_turns = 14", "max_turns = 5")
    )

    assert agent_config_hash(plan_for(root, NIMBLE).config) == agent_config_hash(before)


def assert_stored_answers(plan: HarnessRunPlan, folder: Path, texts: Mapping[str, str]) -> None:
    """One ok response per prompt as the judge reads it: the answer, one model turn, one web call per log line."""
    rows = read_jsonl(RunFolder(folder).responses, Response)
    assert sorted(row.prompt_id for row in rows) == sorted(texts)
    for row in rows:
        assert row.status == "ok"
        assert row.vendor_config == plan.config.name
        assert row.vendor_config_hash == agent_config_hash(plan.config)
        assert row.text == answer_to(texts[row.prompt_id])
        turns = [step for step in row.steps if step.kind == "model_turn"]
        calls = [step for step in row.steps if step.kind == "web_call"]
        assert len(turns) == 1 and len(row.steps) == 3
        assert (turns[0].cost_usd, turns[0].tokens_in, turns[0].tokens_out) == (0.25, 400, 60)
        assert [(call.cost_usd, call.served_by, call.method) for call in calls] == [
            (0.004, "nimble", "search"),
            (0.002, "nimble", "extract"),
        ]
    manifest = read_validation(RunFolder(folder))
    assert manifest.agent_configs == {agent_config_hash(plan.config): plan.config}
    assert RunFolder(folder).prompts.exists()


def test_ask_harness_stores_each_answer_as_responses_the_judge_reads(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, NIMBLE)
    texts = {p.id: p.text for p in plan.prompts}
    assert texts
    agent = FakeAgent(list(texts.values()), together=2)

    asked = ask_harness(root, plan, KEYS, environment=FakeEnvironment(), concurrency=2, run=agent)
    folder, tally = asked.folder, asked.tally

    assert folder == plan.folder
    assert (tally.answered, tally.failed, tally.lost, tally.not_asked) == (4, 0, 0, 0)
    assert agent.asked() == sorted(texts.values())
    assert agent.peak == 2
    assert_stored_answers(plan, folder, texts)
    for seen in agent.seen:
        assert seen.env["ANTHROPIC_API_KEY"] == KEYS["ANTHROPIC_API_KEY"]
        assert seen.env["NIMBLE_API_KEY"] == KEYS["NIMBLE_API_KEY"]
        assert not {"OPENAI_API_KEY", "EXA_API_KEY", "VALAR_API_KEY", "WEBENCH_UNRELATED"} & set(seen.env)

    routed = plan_for(root, WEBROUTER, limit=1)
    routed_agent = FakeAgent([p.text for p in routed.prompts], server="webrouter")
    ask_harness(root, routed, KEYS, environment=FakeEnvironment(), run=routed_agent)
    assert len(routed_agent.seen) == 1
    env = routed_agent.seen[0].env
    assert (env["ANTHROPIC_API_KEY"], env["EXA_API_KEY"], env["NIMBLE_API_KEY"]) == (
        KEYS["ANTHROPIC_API_KEY"],
        KEYS["EXA_API_KEY"],
        KEYS["NIMBLE_API_KEY"],
    )
    assert not {"OPENAI_API_KEY", "VALAR_API_KEY", "WEBENCH_UNRELATED", "TAVILY_API_KEY"} & set(env)


def test_ask_harness_resumes_without_asking_final_answers_again(tmp_path: Path) -> None:
    root = make_root(tmp_path, LETTERS)
    plan = plan_for(root, NIMBLE)
    text = {p.id: p.text for p in plan.prompts}
    assert sorted(text) == ["a", "b", "c", "d", "e"]
    first = FakeAgent(list(text.values()), behaviour={text["a"]: "timeout", text["b"]: "isolation", text["c"]: "raise"})

    asked = ask_harness(root, plan, KEYS, environment=FakeEnvironment(), run=first)
    folder, tally = asked.folder, asked.tally
    assert first.asked() == sorted(text.values())
    assert (tally.answered, tally.failed) == (2, 3)
    finals = finals_of(folder, plan.config)
    assert {key: finals[key].status for key in text} == {
        "a": "vendor_error",
        "b": "vendor_error",
        "c": "vendor_error",
        "d": "ok",
        "e": "ok",
    }
    assert (finals["a"].error or "").startswith("timeout")
    assert (finals["b"].error or "").startswith("isolation")
    assert "OSError" in (finals["c"].error or "")

    config_hash = agent_config_hash(plan.config)
    lost = lost_response("e", plan.config, config_hash, "the worker ended", started_at=finals["e"].started_at)
    append_jsonl(RunFolder(folder).responses, lost)

    resumed = FakeAgent(list(text.values()))
    ask_harness(root, plan, KEYS, environment=FakeEnvironment(), run=resumed)
    assert resumed.asked() == [text["e"]]

    retried = FakeAgent(list(text.values()))
    ask_harness(root, plan, KEYS, environment=FakeEnvironment(), retry_failed=True, run=retried)
    assert retried.asked() == [text["c"]]
    finals = finals_of(folder, plan.config)
    assert {key: finals[key].status for key in text} == {
        "a": "vendor_error",
        "b": "vendor_error",
        "c": "ok",
        "d": "ok",
        "e": "ok",
    }

    again = FakeAgent(list(text.values()))
    ask_harness(root, plan, KEYS, environment=FakeEnvironment(), retry_failed=True, run=again)
    assert again.seen == []


def test_ask_harness_stops_at_the_spend_cap_and_counts_unknown_costs_apart(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, NIMBLE)
    agent = FakeAgent([p.text for p in plan.prompts])

    asked = ask_harness(root, plan, KEYS, environment=FakeEnvironment(), max_usd=0.1, concurrency=1, run=agent)
    folder, tally = asked.folder, asked.tally

    assert len(agent.seen) == 1
    assert (tally.answered, tally.not_asked) == (1, 3)
    assert tally.stopped is not None and "cap" in tally.stopped
    assert tally.spent_usd == pytest.approx(0.256)
    assert len(read_jsonl(RunFolder(folder).responses, Response)) == 1

    auth = tmp_path / "auth.json"
    auth.write_text('{"login": "codex-session"}')
    codex = plan_for(root, CODEX, model="gpt-6.2-astra")
    codex_agent = FakeAgent([p.text for p in codex.prompts], codex=True)

    codex_asked = ask_harness(
        root, codex, KEYS, environment=FakeEnvironment(), max_usd=0.005, concurrency=1, codex_auth=auth, run=codex_agent
    )
    codex_folder, codex_tally = codex_asked.folder, codex_asked.tally

    assert codex_folder != folder
    assert len(codex_agent.seen) == 1
    assert not {"OPENAI_API_KEY", "CODEX_API_KEY"} & set(codex_agent.seen[0].env)
    assert codex_agent.seen[0].env["NIMBLE_API_KEY"] == KEYS["NIMBLE_API_KEY"]
    assert (codex_tally.answered, codex_tally.not_asked) == (1, 3)
    assert codex_tally.stopped is not None and "no known cost" in codex_tally.stopped
    assert codex_tally.spent_usd == pytest.approx(0.006)
    rows = read_jsonl(RunFolder(codex_folder).responses, Response)
    assert len(rows) == 1 and rows[0].status == "ok"
    turns = [step for step in rows[0].steps if step.kind == "model_turn"]
    assert len(turns) == 1 and turns[0].cost_usd is None


def by_name(checks: list[Check]) -> dict[str, Check]:
    assert [check.name for check in checks] == ["cli", "model key", "server key", "budgets"]
    return {check.name: check for check in checks}


def test_harness_checks_report_each_check_without_spending(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    ref = reference(tmp_path / "ref")
    auth = tmp_path / "auth.json"
    auth.write_text('{"login": "codex-session"}')
    nimble = plan_for(root, NIMBLE)
    told = plan_for(root, NIMBLE_TOLD, budgets_from=ref)
    codex = plan_for(root, CODEX, model="gpt-6.2-astra")
    routed = plan_for(root, WEBROUTER)
    keys = {"ANTHROPIC_API_KEY": "sk-ant-1", "NIMBLE_API_KEY": "nim-2"}
    before = files_under(tmp_path)

    ok = by_name(harness_checks(nimble, keys, codex_auth=None))
    assert all(check.ok for check in ok.values())
    assert ok["cli"].detail == VERSION
    assert ok["budgets"].detail == "none"

    no_model = by_name(harness_checks(nimble, {"NIMBLE_API_KEY": "nim-2"}, codex_auth=None))
    assert not no_model["model key"].ok and "ANTHROPIC_API_KEY" in no_model["model key"].detail
    assert no_model["cli"].ok and no_model["server key"].ok and no_model["budgets"].ok

    logged_in = by_name(harness_checks(codex, {"NIMBLE_API_KEY": "n"}, codex_auth=auth))
    assert logged_in["model key"].ok
    no_login = by_name(harness_checks(codex, {"NIMBLE_API_KEY": "n"}, codex_auth=None))
    assert not no_login["model key"].ok and "OPENAI_API_KEY" in no_login["model key"].detail
    assert by_name(harness_checks(codex, {**keys, "OPENAI_API_KEY": "o"}, codex_auth=None))["model key"].ok

    no_server = by_name(harness_checks(nimble, {"ANTHROPIC_API_KEY": "a"}, codex_auth=None))
    assert not no_server["server key"].ok and "NIMBLE_API_KEY" in no_server["server key"].detail
    webrouter_keys = {"ANTHROPIC_API_KEY": "a", "EXA_API_KEY": "e"}
    assert by_name(harness_checks(routed, webrouter_keys, codex_auth=None))["server key"].ok

    assert by_name(harness_checks(told, keys, codex_auth=None))["budgets"].detail == f"from {ref.resolve()}"
    assert files_under(tmp_path) == before

    question_budgets(told.folder, told.prompts, NIMBLE_TOLD, BudgetSources(reference=ref), told.settings)
    kept = by_name(harness_checks(plan_for(root, NIMBLE_TOLD), keys, codex_auth=None))["budgets"]
    assert kept.ok and kept.detail.startswith("kept in ")


def test_agent_command_runs_the_harness_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ref = reference(tmp_path / "ref")
    name = "harness-dry-run-test-7c1e"
    flags = ("--cost-budget", "told", "--budgets-from", str(ref), "--name", name, "--dry-run")
    agent = FakeAgent(["never asked"])
    harness_api = HarnessApi(agent)
    env = {**{key: "set-123456789" for key in JUDGE_KEYS}, "ANTHROPIC_API_KEY": "sk-ant-123456789"}

    code = Commands(harness_api, ROOT, env).agent(harness_command(*flags))
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert code == 0, out
    assert "plan" in harness_api.calls and "ask" not in harness_api.calls and agent.seen == []
    assert "claude-sonnet-5-5.claude-code.nimble-mcp.cost-told" in out
    assert re.search(r"\b2\b[^\n]*question", out)
    assert "cli: ok 2.1.341 (Claude Code)" in lines
    assert any(line.startswith("model key: ok") for line in lines)
    assert any(line.startswith("server key: ok") for line in lines)
    assert any(line.startswith("budgets: ok") for line in lines)

    missing = {key: value for key, value in env.items() if key != "ANTHROPIC_API_KEY"}
    assert Commands(harness_api, ROOT, missing).agent(harness_command(*flags)) == 1
    lines = capsys.readouterr().out.splitlines()
    assert any(line.startswith("model key: NO") and "ANTHROPIC_API_KEY" in line for line in lines)
    assert "ask" not in harness_api.calls and agent.seen == []

    plan = harness_run.plan_harness(
        ROOT,
        model="claude-sonnet-5-5",
        arm=NIMBLE_TOLD,
        suite="v2-search",
        build=BUILD,
        limit=2,
        name=name,
        budgets_from=ref,
        version=fake_version,
    )
    assert str(plan.folder) in out or str(plan.folder.relative_to(ROOT)) in out
    assert not plan.folder.exists()

    with pytest.raises(InvalidAgentConfigs) as refused:
        Commands(harness_api, ROOT, env).agent(harness_command("--dry-run", webrouter=False))
    assert "--webrouter" in str(refused.value) and "--release" in str(refused.value)

    fields = AgentRun.model_fields
    assert fields
    for field_name, field in fields.items():
        assert field.description and field.description.strip(), field_name


def test_harness_answers_are_never_checked_against_nimble() -> None:
    assert "nimble" in HARNESS_EVIDENCE.exclude
    assert HARNESS_EVIDENCE.allow_own is False
    assert HARNESS_EVIDENCE.version_suffix == "+no-nimble+any-left"  # never shares strict --exclude-evidence's file


def test_ask_harness_passes_the_cli_path_and_uv_folders_from_its_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "process-home"))
    monkeypatch.setenv("PATH", "/process/bin")
    root = make_root(tmp_path)
    plan_ = plan_for(root, NIMBLE, limit=1)
    agent = FakeAgent([p.text for p in plan_.prompts])
    env = {**KEYS, "PATH": "/given/bin", "HOME": str(tmp_path / "given-home")}

    ask_harness(root, plan_, env, run=agent, environment=FakeEnvironment())

    seen = agent.seen[0].env
    assert seen["PATH"] == "/given/bin"
    assert seen["HOME"] not in (env["HOME"], str(tmp_path / "process-home"))
    assert seen["UV_CACHE_DIR"] == str(tmp_path / "given-home" / ".cache" / "uv")
    assert seen["UV_PYTHON_INSTALL_DIR"] == str(tmp_path / "given-home" / ".local" / "share" / "uv" / "python")


def test_ask_harness_returns_the_folder_and_tally_as_one_model(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan_ = plan_for(root, NIMBLE, limit=1)

    asked = ask_harness(
        root, plan_, KEYS, run=FakeAgent([p.text for p in plan_.prompts]), environment=FakeEnvironment()
    )

    assert isinstance(asked, HarnessAsked)
    assert asked.folder == plan_.folder
    assert asked.tally.answered == 1


USAGE_1 = {"input_tokens": 100, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 1000, "output_tokens": 50}


USAGE_2 = {"input_tokens": 200, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 30}


def cut_off_stream(server: str) -> tuple[str, ...]:
    """A Claude Code run killed at its time limit: two messages, the first repeated on each of its two content blocks,
    and no result event."""

    def message(message_id: str, block: dict[str, Any], usage: dict[str, int]) -> dict[str, Any]:
        body = {"id": message_id, "role": "assistant", "content": [block], "usage": usage}
        return {"type": "assistant", "message": body}

    tool_use = {"type": "tool_use", "id": "t1", "name": f"mcp__{server}__nimble_search", "input": {"query": "x"}}
    result_block = {"type": "tool_result", "tool_use_id": "t1", "content": "found"}
    return json_lines(
        {
            "type": "system",
            "subtype": "init",
            "tools": [f"mcp__{server}__nimble_search"],
            "mcp_servers": [{"name": server, "status": "connected"}],
            "claude_code_version": "2.1.341",
        },
        message("msg_1", {"type": "text", "text": "Let me search."}, USAGE_1),
        message("msg_1", tool_use, USAGE_1),
        {"type": "user", "message": {"role": "user", "content": [result_block]}},
        message("msg_2", {"type": "text", "text": "Still looking"}, USAGE_2),
    )


class CutOffAgent:
    """The agent process, killed at its time limit every time."""

    def __init__(self) -> None:
        self.runs = 0

    async def __call__(
        self, argv: Sequence[str], *, env: Mapping[str, str], stdin: str, cwd: Path, timeout_s: float
    ) -> ProcessResult:
        self.runs += 1
        return ProcessResult(lines=cut_off_stream("nimble"), timed_out=True, exit_code=None, seconds=120.0)


def test_claude_code_run_cut_off_at_its_time_limit_keeps_its_model_cost(tmp_path: Path) -> None:
    # parse: each message's usage counted once
    run = parse_claude_code(cut_off_stream("nimble"))
    assert (run.tokens_in, run.tokens_cached, run.tokens_out) == (1300, 1000, 80)
    assert run.model_cost_usd is None

    # answer_line: the tokens priced, cached input at 10%
    prices = ModelPrices(price_in_per_m=2.0, price_out_per_m=10.0, budget_usd=1.0, cached_input_share=0.1)
    process = process_result(cut_off_stream("nimble"), seconds=30.0, timed_out=True)
    line = answer_line("q1", "claude-code", "nimble", process, [], prices)
    assert line.ok is False
    assert line.turns[0].cost_usd == pytest.approx(0.0016)
    assert (line.turns[0].tokens_in, line.turns[0].tokens_out) == (1300, 80)

    reported = (*cut_off_stream("nimble"), *claude_stream("nimble", "Done.")[1:])
    assert (
        answer_line("q1", "claude-code", "nimble", process_result(reported, seconds=30.0), [], prices).turns[0].cost_usd
        == 0.25
    )

    # ask_harness: the config's prices reach the session for claude-code too
    root = make_root(tmp_path)
    harness_plan = plan_for(root, NIMBLE, limit=1)
    agent = CutOffAgent()
    folder = ask_harness(root, harness_plan, KEYS, environment=FakeEnvironment(), run=agent).folder
    assert agent.runs == 1
    finals = finals_of(folder, harness_plan.config)
    assert len(finals) == 1
    final = next(iter(finals.values()))
    assert final.status == "vendor_error"
    turns = [step for step in final.steps if step.kind == "model_turn"]
    assert len(turns) == 1
    assert turns[0].cost_usd == pytest.approx(0.0016)


def test_harness_folder_name_and_validation_json_share_one_run_hash(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    harness_plan = plan_for(root, NIMBLE, limit=1)
    folder = ask_harness(root, harness_plan, KEYS, environment=FakeEnvironment(), run=CutOffAgent()).folder
    manifest = read_validation(RunFolder(folder))
    prefix = f"{harness_plan.suite.name}-"
    suffix = f"-{harness_plan.config.name}"
    assert folder.name.startswith(prefix) and folder.name.endswith(suffix)
    named_hash = folder.name[len(prefix) : -len(suffix)]
    assert manifest.run_hash[:8] == named_hash

    again = CutOffAgent()
    resumed = ask_harness(root, harness_plan, KEYS, environment=FakeEnvironment(), retry_failed=True, run=again).folder
    assert resumed == folder

    _, suite = data_sets(tmp_path / "api-loop")
    requirements = ["mcp==2.3.0"]
    api_folder = open_validation(
        tmp_path / "api-run",
        suite,
        prompts=[],
        configs=[agent_config()],
        requirements=requirements,
        versions={"webench": "0.1.0"},
        clock=FakeClock(),
    )
    expected = validation_run_hash(suite, agent_prompt.prompt_sha256(), agent_prompt.LOOP_VERSION, requirements)
    assert read_validation(api_folder).run_hash == expected
