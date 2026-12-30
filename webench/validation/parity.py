"""The parity check of a validation: each side's server as its worker starts it, against the same build as a user
installs it. What the candidate's default installation changes of the baseline's is listed too, and stops nothing."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from webench.models import AgentConfig
from webench.parity.check import WEB_TOOL, ParityReport, Probe, default_install, judge_server, refuse_unnamed
from webench.parity.facts import Difference, Facts, ProbeAsk, differences, providers_line
from webench.parity.rules import PARITY_RULES, judged, load_parity_rules
from webench.validation.environments import CandidateInstall, build_args

SIDES = 2
ROUTER_ON = (("WEB_ROUTER_MCP_ROUTER", "data-driven"),)
"""The one server setting the run rules name for ``validate``: the router of a release that ships it off."""


def _client(config: AgentConfig) -> Facts:
    """What our agent loop adds of its own: a user's agent has none of it."""
    return {
        "client.max_calls": str(config.max_calls),
        "client.max_turns": str(config.max_turns),
        "client.budget": f"no new call that buys something past ${config.budget_usd:g}",
        "client.resources": "not offered",
    }


def _installs(config: AgentConfig, requirements: Sequence[str], install: CandidateInstall) -> list[list[str]]:
    """``uv run``'s arguments for the worker's environment, then for a user's."""
    build = build_args(config.name, config.web_tool().webrouter, install=install)
    packages = [part for requirement in requirements for part in ("--with", requirement)]
    return [[*build, *packages], [default_install(part) for part in build]]


def check_parity(
    root: Path, configs: Sequence[AgentConfig], requirements: Sequence[str], install: CandidateInstall, probe: Probe
) -> ParityReport:
    """The check of the ``webrouter`` configs to ask, one per build: ServerDiffersFromDefault when a difference isn't
    in the run rules, ParityCheckFailed when a server can't be read. Nothing is probed when there are none."""
    path = root / PARITY_RULES
    by_side = {config.side: config for config in configs if config.arm == "webrouter"}
    if not by_side:
        return ParityReport()
    rules = {
        config.name: load_parity_rules(
            path, "validate", "router-on" if config.server_settings == ROUTER_ON else "default"
        )
        for config in by_side.values()
    }
    served = {side: config for side, config in by_side.items() if config.tool_source == "mcp"}
    asks = [
        (args, ProbeAsk(settings=settings))
        for config in served.values()
        for args, settings in zip(
            _installs(config, requirements, install), (dict(config.server_settings), {}), strict=True
        )
    ]
    with ThreadPoolExecutor(SIDES * 2) as pool:
        facts = list(pool.map(lambda ask: probe(*ask), asks))
    found, providers = [], {}
    defaults = dict(zip(served, facts[1::2], strict=True))
    for (side, config), run in zip(served.items(), facts[::2], strict=True):
        providers[config.name] = providers_line(run)
        found += judge_server(config, run, defaults[side], rules[config.name], _client(config))
    for config in by_side.values():
        if config.tool_source == "direct":
            ours = Difference(name=WEB_TOOL, run="direct", default="web-router-mcp")
            found += judged(config.name, [ours], rules[config.name])
    changes = differences(defaults["candidate"], defaults["base"]) if len(defaults) == SIDES else []
    report = ParityReport(providers=providers, judged=found, candidate_changes=changes)
    refuse_unnamed(report, path)
    return report
