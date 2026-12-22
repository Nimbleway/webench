"""A resume whose harness config differs from the one its folder holds under the same name (a new CLI version, say)
is refused before anything is set up or asked: it would add a second config, ask every question again and leave a
folder ``load_run`` refuses. With nothing left to ask (a judge-only rerun), the answers are judged under the config
they were stored under."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic_settings import get_subcommand

from tests.harness_fakes import BUILD, KEYS, NIMBLE, FakeAgent, FakeEnvironment, HarnessApi, make_root
from tests.judge_fakes import FakeJudge
from tests.judge_fakes import scorer as make_scorer
from webench.api.harness_run import HarnessRunPlan, ask_harness, plan_harness
from webench.api.one_arm import judge_one_arm
from webench.cli.commands import Commands
from webench.cli.settings import AgentRun, Webench
from webench.errors import HarnessConfigChanged
from webench.store import RunFolder
from webench.validation.manifest import read_validation

OLD_VERSION = "2.1.341 (Claude Code)"
NEW_VERSION = "2.2.0 (Claude Code)"


def plan_with(root: Path, cli_version: str, limit: int = 1) -> HarnessRunPlan:
    return plan_harness(
        root,
        model="claude-sonnet-5-5",
        arm=NIMBLE,
        suite="fresh",
        build=BUILD,
        limit=limit,
        version=lambda harness: cli_version,
    )


def test_a_resume_under_a_changed_config_is_refused_before_anything_is_asked(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    old = plan_with(root, OLD_VERSION)
    ask_harness(root, old, KEYS, run=FakeAgent([p.text for p in old.prompts]), environment=FakeEnvironment())
    new = plan_with(root, NEW_VERSION, limit=2)
    agent = FakeAgent([p.text for p in new.prompts])
    environment = FakeEnvironment()

    with pytest.raises(HarnessConfigChanged) as refused:
        ask_harness(root, new, KEYS, run=agent, environment=environment)

    message = str(refused.value)
    assert new.folder == old.folder
    assert "cli_version" in message and OLD_VERSION in message and NEW_VERSION in message
    assert "--name" in message
    assert agent.seen == [] and environment.installed == [] and environment.checks == []
    assert len(read_validation(RunFolder(old.folder)).agent_configs) == 1


def test_a_judge_only_rerun_after_a_cli_update_judges_the_answers_under_their_stored_config(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    old = plan_with(root, OLD_VERSION)
    ask_harness(root, old, KEYS, run=FakeAgent([p.text for p in old.prompts]), environment=FakeEnvironment())
    new = plan_with(root, NEW_VERSION)
    agent = FakeAgent([p.text for p in new.prompts])
    environment = FakeEnvironment()

    asked = ask_harness(root, new, {}, run=agent, environment=environment)
    judged = judge_one_arm(asked.folder, asked.plan, {}, scorer=make_scorer(FakeJudge()))

    assert asked.plan.config == old.config
    assert agent.seen == [] and environment.installed == []
    assert (judged.scored, judged.unscored) == (1, 0)
    assert len(read_validation(RunFolder(old.folder)).agent_configs) == 1


class JudgingApi(HarnessApi):
    def judge_ready(self, env: Mapping[str, str], **_: Any) -> Any:
        return make_scorer(FakeJudge())


def test_the_agent_command_judges_a_judge_only_rerun_after_a_cli_update(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_root(tmp_path)
    old = plan_with(root, OLD_VERSION)
    ask_harness(root, old, KEYS, run=FakeAgent([p.text for p in old.prompts]), environment=FakeEnvironment())
    args = ["agent", "--harness", "claude-code", "--model", "claude-sonnet-5-5", "--arm", "nimble-mcp", "--suite"]
    args += ["fresh", "--webrouter", BUILD.webrouter, "--release", BUILD.release, "--limit", "1"]
    command = get_subcommand(Webench(_cli_parse_args=args), is_required=True)
    assert isinstance(command, AgentRun)

    code = Commands(JudgingApi(FakeAgent([]), version=lambda harness: NEW_VERSION), root, {}).agent(command)

    out = capsys.readouterr().out
    assert code == 0, out
    assert "1 scored" in out.splitlines()
