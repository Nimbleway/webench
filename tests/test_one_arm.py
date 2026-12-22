"""One model on one arm: the config the agent harness asks, and that it asks each question once."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic_settings import get_subcommand

from tests.fixtures import FakeClock, prompt
from tests.judge_fakes import FakeJudge
from tests.judge_fakes import scorer as make_scorer
from tests.v2_root import V2_ROOT
from tests.validation_fakes import AgentApi, Workers
from webench.agent import arms
from webench.api.one_arm import ask_one_arm, judge_one_arm, judge_ready, plan_one_arm
from webench.api.runtime import Runtime
from webench.cli import __main__ as cli
from webench.cli.commands import Commands
from webench.cli.settings import AgentRun, Webench
from webench.errors import InvalidAgentConfigs, ScorerNotConfigured
from webench.hashing import agent_config_hash
from webench.models import Response, Verdict
from webench.rules import final_responses
from webench.spend import SpendMeter
from webench.store import RunFolder, read_jsonl
from webench.validation.config import SideBuild, load_agent_settings, one_config
from webench.validation.run import run_validation
from webench.vendors.keys import JUDGE_KEYS

ROOT = V2_ROOT
BUILD = SideBuild(webrouter="webrouter[all]==0.18.0", release="0.18.0")


def test_one_config_is_that_model_on_that_arm_and_no_other() -> None:
    settings = load_agent_settings(ROOT / "agent_configs.toml")
    config = one_config(settings, "claude-sonnet-5-5", "alone")
    assert (config.name, config.arm, config.side, config.webrouter) == ("claude-sonnet-5-5.alone", "alone", None, None)
    assert config.model == "claude-sonnet-5-5"


def test_webrouter_arm_needs_the_build_behind_the_tool() -> None:
    settings = load_agent_settings(ROOT / "agent_configs.toml")
    with pytest.raises(InvalidAgentConfigs, match="webrouter"):
        one_config(settings, "claude-sonnet-5-5", "webrouter")
    config = one_config(settings, "claude-sonnet-5-5", "webrouter", build=BUILD)
    assert config.webrouter == "webrouter[all]==0.18.0" and config.name == "claude-sonnet-5-5.webrouter"


def test_native_arm_is_refused_for_a_model_with_no_built_in_search(tmp_path: Path) -> None:
    path = tmp_path / "agent_configs.toml"
    path.write_text(
        'router = "data-driven"\n[[model]]\nname = "claude-no-search"\n'
        "budget_usd = 0.1\nprice_in_per_m = 1.0\nprice_out_per_m = 1.0\n"
    )
    settings = load_agent_settings(path)
    with pytest.raises(arms.NoNativeSearch, match="claude-no-search"):
        one_config(settings, "claude-no-search", "native")
    repo = load_agent_settings(ROOT / "agent_configs.toml")
    with pytest.raises(InvalidAgentConfigs, match="no model missing"):
        one_config(repo, "missing", "alone")


async def test_one_arm_asks_each_question_once(tmp_path: Path) -> None:
    settings = load_agent_settings(ROOT / "agent_configs.toml")
    config = one_config(settings, "claude-sonnet-5-5", "alone")
    prompts = [prompt("q1"), prompt("q2")]
    workers = Workers()
    folder = RunFolder(tmp_path)
    tally = await run_validation(
        folder,
        prompts,
        {agent_config_hash(config): config},
        start=workers,
        meter=SpendMeter(None),
        clock=FakeClock(),
        redact=lambda text: text,
    )
    finals = final_responses(read_jsonl(folder.responses, Response))
    assert tally.answered == 2 and len(workers.sessions) == 1
    assert [job.prompt_id for job in workers.sessions[config.name].jobs] == ["q1", "q2"]
    assert len(finals) == 2


def test_ask_one_arm_stores_one_answer_per_question(tmp_path: Path) -> None:
    plan = plan_one_arm(ROOT, model="claude-sonnet-5-5", arm="alone", suite="v2-search", limit=2)
    workers = Workers()
    folder, tally = ask_one_arm(ROOT, plan, {}, start=workers, folder=tmp_path)
    assert tally.answered == 2 and folder == tmp_path
    assert len(workers.sessions) == 1 and len(workers.sessions[plan.config.name].jobs) == 2


def test_one_arm_answers_are_judged(tmp_path: Path) -> None:
    plan = plan_one_arm(ROOT, model="claude-sonnet-5-5", arm="alone", suite="v2-search", limit=1)
    path, _ = ask_one_arm(ROOT, plan, {}, start=Workers(), folder=tmp_path)
    judged = judge_one_arm(path, plan, {}, scorer=make_scorer(FakeJudge()))
    assert judged.stopped is None and judged.scored == 1
    version = RunFolder(path).only_scorer_version()
    assert version is not None
    verdicts = read_jsonl(RunFolder(path).verdicts(version), Verdict)
    assert [(row.prompt_id, row.vendor_config_hash) for row in verdicts] == [
        (plan.prompts[0].id, agent_config_hash(plan.config))
    ]


def _agent_command(*extra: str) -> AgentRun:
    settings = Webench(
        _cli_parse_args=[
            "agent",
            "--model",
            "claude-sonnet-5-5",
            "--arm",
            "alone",
            "--suite",
            "v2-search",
            "--limit",
            "1",
            *extra,
        ]
    )
    command = get_subcommand(settings, is_required=True)
    assert isinstance(command, AgentRun)
    return command


def test_a_larger_rerun_scores_the_new_answers(tmp_path: Path) -> None:
    first = plan_one_arm(ROOT, model="claude-sonnet-5-5", arm="alone", suite="v2-search", limit=1)
    ask_one_arm(ROOT, first, {}, start=Workers(), folder=tmp_path)
    assert judge_one_arm(tmp_path, first, {}, scorer=make_scorer(FakeJudge())).scored == 1
    larger = plan_one_arm(ROOT, model="claude-sonnet-5-5", arm="alone", suite="v2-search", limit=2)
    ask_one_arm(ROOT, larger, {}, start=Workers(), folder=tmp_path)
    assert judge_one_arm(tmp_path, larger, {}, scorer=make_scorer(FakeJudge())).scored == 1


def test_agent_exits_1_when_an_answer_could_not_be_judged(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    api = AgentApi(Workers(), FakeJudge(), tmp_path)
    assert Commands(api, ROOT, {}).agent(_agent_command()) == 0
    folder = RunFolder(tmp_path)
    first = folder.prompts.read_text().splitlines()[0]
    folder.prompts.write_text(first + "\n")  # a folder made when it recorded only the asked prompts
    code = Commands(api, ROOT, {}).agent(_agent_command("--limit", "2"))
    out = capsys.readouterr().out
    assert code == 1 and "1 not judged" in out


def test_agent_exits_1_when_an_answer_gets_an_error_verdict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    judge = FakeJudge()
    judge.raises["An answer."] = "prompt too long"
    code = Commands(AgentApi(Workers(), judge, tmp_path), ROOT, {}).agent(_agent_command())
    out = capsys.readouterr().out
    assert code == 1 and "1 not judged" in out and "prompt too long" in out


def test_agent_command_judges_the_stored_answer(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    api = AgentApi(Workers(), FakeJudge(), tmp_path)
    code = Commands(api, ROOT, {}).agent(_agent_command())
    assert code == 0 and api.calls == ["ready", "ask", "judge"] and "1 scored" in capsys.readouterr().out
    assert RunFolder(tmp_path).only_scorer_version() is not None


def test_agent_answers_only_does_not_judge(tmp_path: Path) -> None:
    workers = Workers()
    api = AgentApi(workers, FakeJudge(), tmp_path)
    code = Commands(api, ROOT, {}).agent(_agent_command("--answers-only"))
    assert code == 0 and api.calls == ["ask"] and RunFolder(tmp_path).scorer_versions() == []


def test_judge_ready_names_a_missing_evidence_key_before_building_the_judge() -> None:
    built: list[str] = []

    def build(env: Mapping[str, str], policy: Any) -> Any:
        built.append("judge")
        return make_scorer(FakeJudge())

    env = {name: "set" for name in JUDGE_KEYS if name != "EXA_API_KEY"}
    with pytest.raises(ScorerNotConfigured, match="EXA_API_KEY"):
        judge_ready(env, Runtime(scorer=build))
    assert built == []
    assert judge_ready({name: "set" for name in JUDGE_KEYS}, Runtime(scorer=build)) is not None


def test_a_missing_judge_key_asks_nothing(tmp_path: Path) -> None:
    workers = Workers()
    judge = FakeJudge()
    judge.not_configured = "VALAR_API_KEY is not set"
    api = AgentApi(workers, judge, tmp_path)
    with pytest.raises(ScorerNotConfigured, match="VALAR_API_KEY"):
        Commands(api, ROOT, {}).agent(_agent_command())
    assert api.calls == ["ready"] and workers.sessions == {}


def test_agent_exits_1_when_judging_stops(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    judge = FakeJudge()
    judge.fatal["An answer."] = "out of credit"
    code = Commands(AgentApi(Workers(), judge, tmp_path), ROOT, {}).agent(_agent_command())
    out = capsys.readouterr().out
    assert code == 1 and "stopped judging:" in out and "out of credit" in out


def test_agent_dry_run_names_only_that_arm(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.run(
        [
            "agent",
            "--model",
            "claude-sonnet-5-5",
            "--arm",
            "alone",
            "--suite",
            "v2-search",
            "--dry-run",
            "--answers-only",
        ],
        ROOT,
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "claude-sonnet-5-5.alone" in out and "gpt-6" not in out


def test_agent_dry_run_fails_on_a_missing_judge_key(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    api = AgentApi(Workers(), FakeJudge(), tmp_path)
    env = {name: "set" for name in JUDGE_KEYS if name != "EXA_API_KEY"}
    code = Commands(api, ROOT, env).agent(_agent_command("--dry-run"))
    assert code == 1 and "EXA_API_KEY" in capsys.readouterr().out and api.calls == []
    full = {name: "set" for name in JUDGE_KEYS}
    assert Commands(api, ROOT, full).agent(_agent_command("--dry-run")) == 0 and api.calls == []
