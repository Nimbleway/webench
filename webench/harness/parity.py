"""The parity check of a harness run: the WebRouter server as the agent CLI starts it, our proxy in front, against
the same build as a user installs it."""

from pathlib import Path

from webench.harness.arms import HarnessArm, QuestionBudget
from webench.harness.environment import BuildEnvironment, programs
from webench.harness.launch import MAX_COST_SETTING, TIME_LIMIT_SETTING, server_launch
from webench.harness.settings import HarnessSettings
from webench.models import AgentConfig
from webench.parity.check import ParityReport, judge_server, refuse_unnamed
from webench.parity.facts import Facts, ProbeAsk, providers_line
from webench.parity.rules import PARITY_RULES, load_parity_rules

HOSTED_SERVERS = frozenset({"nimble-mcp", "exa-mcp", "parallel-mcp"})
NIMBLE_ONLY_SERVER = "webrouter-nimble-only"
PER_QUESTION = "each question's budget"


def _some_budget(arm: HarnessArm) -> QuestionBudget:
    """What the server is started with to be read: a budget of each kind the arm has, since any amount shows what
    having one changes."""
    return QuestionBudget(
        cost_usd=None if arm.cost_budget == "none" else 1.0, time_s=None if arm.time_budget == "none" else 600.0
    )


def _client(arm: HarnessArm, settings: HarnessSettings) -> Facts:
    """What the harness changes for the agent itself."""
    facts = {
        "client.own_web_tools": "off",
        "client.resources": "not offered",
        "client.timeout_s": f"{settings.timeout_s:.0f}",
    }
    if arm.server == NIMBLE_ONLY_SERVER:
        facts["client.providers"] = "nimble only"  # its start-up code limits them; the server doesn't report it
    if arm.cost_budget != "none":
        facts |= {f"setting.{MAX_COST_SETTING}": PER_QUESTION, "routing.ceiling": PER_QUESTION}
    if arm.time_budget != "none":
        facts |= {f"setting.{TIME_LIMIT_SETTING}": PER_QUESTION, "routing.ceiling": PER_QUESTION}
    return facts


def check_harness_parity(
    root: Path,
    config: AgentConfig,
    arm: HarnessArm,
    settings: HarnessSettings,
    setup: str,
    *,
    environment: BuildEnvironment,
    installed: Path,
    key_names: list[str],
) -> ParityReport:
    """ServerDiffersFromDefault when the arm's WebRouter server differs from a default installation in a way the run
    rules don't name for ``setup``. A server its company hosts isn't ours to install, so its arm has nothing to
    compare."""
    if arm.server in HOSTED_SERVERS:
        return ParityReport()
    run_programs = programs(root, installed)
    calls = installed / "parity-calls.jsonl"  # the proxy's log; the check asks it for no call
    launch = server_launch(arm, _some_budget(arm), settings, run_programs, calls, key_names)
    upstream = run_programs.nimble_only if arm.server == NIMBLE_ONLY_SERVER else run_programs.webrouter_mcp
    ask = ProbeAsk(settings=launch.env, server=list(upstream), proxy=list(launch.command))
    run = environment.server_facts(installed, ask)
    default = environment.default_facts(config.web_tool().webrouter)
    path = root / PARITY_RULES
    rules = load_parity_rules(path, "harness", setup)
    report = ParityReport(
        providers={config.name: providers_line(run)},
        judged=judge_server(config, run, default, rules, _client(arm, settings)),
    )
    refuse_unnamed(report, path)
    return report
