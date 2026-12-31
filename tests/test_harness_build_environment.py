"""The WebRouter build's environment: installed once per ask before any question, its programs run from it, its
own key names reach the server and the provider check, the Nimble-only arm checks Nimble alone, and builds a
harness can't install are refused before anything is set up."""

import json
import subprocess
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.harness_fakes import BUILD, KEYS, CheckAsked, FakeAgent, FakeEnvironment, make_root, method_row, plan_for
from webench.api.harness_run import ask_harness, plan_harness
from webench.errors import InvalidAgentConfigs
from webench.harness.answer import ProcessResult
from webench.harness.arms import HarnessArm
from webench.harness.environment import MCP_REQUIREMENT, programs
from webench.harness.providers import provider_table
from webench.harness.settings import ProviderCheckSettings
from webench.validation.config import SideBuild

ROOT = Path(__file__).resolve().parents[1]
WEBROUTER = HarnessArm(harness="claude-code", server="webrouter-mcp")
NIMBLE_ONLY = HarnessArm(harness="claude-code", server="webrouter-nimble-only")
CHECK = ProviderCheckSettings(
    query="Who won the 2026 cup?",
    url="https://example.com/report.html",
    extra_search=["parallel-mcp", "exa-mcp"],
    workers=3,
    retry_wait_s=2.5,
    known_fail=[],
)


class ConfigReadingAgent(FakeAgent):
    """``FakeAgent`` that also keeps the MCP config each run's home was given."""

    def __init__(self, questions: Sequence[str], **extra: Any) -> None:
        super().__init__(questions, **extra)
        self.mcp_configs: list[dict[str, Any]] = []

    async def __call__(
        self, argv: Sequence[str], *, env: Mapping[str, str], stdin: str, cwd: Path, timeout_s: float
    ) -> ProcessResult:
        self.mcp_configs.append(json.loads((cwd / "mcp.json").read_text()))
        return await super().__call__(argv, env=env, stdin=stdin, cwd=cwd, timeout_s=timeout_s)


def test_the_build_is_installed_once_per_ask_and_the_servers_run_from_it(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, WEBROUTER, limit=2)
    agent = ConfigReadingAgent([p.text for p in plan.prompts], server="webrouter")
    environment = FakeEnvironment()

    ask_harness(root, plan, KEYS, run=agent, environment=environment)

    assert environment.installed == [BUILD.webrouter]
    (installed,) = set(environment.key_name_reads)
    prefix = ["env", f"PYTHONPATH={root}"]
    assert len(agent.mcp_configs) == 2
    for config in agent.mcp_configs:
        server = config["mcpServers"]["webrouter"]
        assert [server["command"], *server["args"][:3]] == [*prefix, str(installed / "bin" / "python"), "-m"]
        upstream = json.loads(server["args"][server["args"].index("--upstream-cmd") + 1])
        assert upstream == [*prefix, str(installed / "bin" / "web-router-mcp")]


def test_the_webrouter_arm_gets_the_keys_its_build_names_not_webenchs_own(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, WEBROUTER, limit=1)
    agent = FakeAgent([p.text for p in plan.prompts], server="webrouter")
    environment = FakeEnvironment(key_names=("TAVILY_API_KEY", "SERPER_API_KEY"))
    env = {**KEYS, "TAVILY_API_KEY": "tvly-test-7777gggg"}

    ask_harness(root, plan, env, run=agent, environment=environment)

    assert len(environment.key_name_reads) == 1
    assert environment.checks == [CheckAsked(only=None, keys=("TAVILY_API_KEY",))]
    seen = agent.seen[0].env
    assert seen["TAVILY_API_KEY"] == env["TAVILY_API_KEY"]
    assert "EXA_API_KEY" not in seen and "NIMBLE_API_KEY" not in seen


def test_the_nimble_only_arm_checks_only_nimble_with_only_nimbles_key(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, NIMBLE_ONLY, limit=1)
    agent = FakeAgent([p.text for p in plan.prompts], server="webrouter")
    environment = FakeEnvironment()
    env = {**KEYS, "PARALLEL_API_KEY": "parallel-test-6666ffff"}

    ask_harness(root, plan, env, run=agent, environment=environment)

    assert environment.checks == [CheckAsked(only="nimble", keys=("NIMBLE_API_KEY",))]
    assert environment.key_name_reads == []
    assert len(agent.seen) == 1


def test_provider_table_limited_to_one_provider_keeps_only_its_rows() -> None:
    rows = [
        method_row("search", "exa"),
        method_row("search", "nimble"),
        method_row("extract", "nimble"),
        method_row("research", "parallel"),
        method_row("browse", "browserbase"),
    ]

    assert provider_table(rows, CHECK, only="nimble") == {"search": ["nimble"], "extract": ["nimble"]}
    assert provider_table(rows, CHECK)["search"] == ["exa", "exa-mcp", "nimble", "parallel-mcp"]


@pytest.mark.parametrize("webrouter", ["git:4d10a65aad51", "built:0.18.0+c0ffee"])
def test_plan_harness_refuses_a_build_the_harness_cant_install(tmp_path: Path, webrouter: str) -> None:
    root = make_root(tmp_path)

    with pytest.raises(InvalidAgentConfigs) as refused:
        plan_harness(
            root,
            model="claude-sonnet-5-5",
            arm=WEBROUTER,
            suite="fresh",
            build=SideBuild(webrouter=webrouter, release="0.18.0"),
            version=lambda harness: "2.1.341 (Claude Code)",
        )

    assert webrouter in str(refused.value)
    assert "webrouter[all]==0.18.0" in str(refused.value)
    assert "webrouter @ git+https://" in str(refused.value)


def test_the_build_environment_gets_the_mcp_library_the_project_pins() -> None:
    """The proxy runs on the project's own mcp in tests and on the build environment's in a run: one pin for both."""
    dependencies = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    assert MCP_REQUIREMENT in dependencies


def test_the_proxy_is_found_on_the_path_its_command_sets(tmp_path: Path) -> None:
    variable = programs(ROOT, tmp_path).proxy[1]
    command = ["env", "-i", variable, sys.executable, "-S", "-c", "import webench"]
    found = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert found.returncode == 0, found.stderr
