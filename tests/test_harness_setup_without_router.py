"""A server setup that names its tools and no router: WebRouter's server refuses to start when it gets a router config
while no built-in router is named."""

from pathlib import Path

import pytest

from tests.harness_fakes import make_root
from webench.harness.arms import HarnessArm, QuestionBudget
from webench.harness.launch import Programs, server_launch
from webench.harness.settings import HARNESS_SETTINGS, load_harness_settings, with_setup

PROGRAMS = Programs(proxy=("proxy",), webrouter_mcp=("web-router-mcp",), nimble_only=("nimble-only",))
SETUP = """
[webrouter_setups.{name}]
router = "{router}"
router_config = {config}
served = {served}
hidden = []
strip = {{}}
"""
ROUTER, TOOLS, CONFIG = "WEB_ROUTER_MCP_ROUTER", "WEB_ROUTER_MCP_TOOLS", "WEB_ROUTER_MCP_ROUTER_CONFIG"


@pytest.mark.parametrize("router", ["off", "data-driven"])
def test_a_setup_gets_a_router_config_only_when_it_has_one_and_nothing_when_it_names_no_tools(
    tmp_path: Path, router: str
) -> None:
    root = make_root(tmp_path)
    setups = {
        "no-config": ("{}", '["search", "extract"]'),
        "with-config": ("{ browse = true }", '["search", "extract"]'),
        "no-tools": ("{}", "[]"),
    }
    with (root / HARNESS_SETTINGS).open("a") as file:
        for name, (config, served) in setups.items():
            file.write(SETUP.format(name=name, router=router, config=config, served=served))
    settings = load_harness_settings(root / HARNESS_SETTINGS)
    arm = HarnessArm(harness="claude-code", server="webrouter-mcp", cost_budget="enforced")

    given, passed_on = {}, {}
    for name in setups:
        server = server_launch(
            arm, QuestionBudget(cost_usd=0.08), with_setup(settings, name), PROGRAMS, Path("/l"), ["EXA_API_KEY"]
        )
        given[name] = server.env
        names = server.command[server.command.index("--pass-env") + 1].split(",")
        passed_on[name] = {ROUTER, TOOLS, CONFIG} & set(names)

    budget = {"WEB_ROUTER_MCP_MAX_COST_USD": "0.080000"}
    named = {ROUTER: router, TOOLS: "search,extract", **budget}
    assert given == {"no-config": named, "with-config": {**named, CONFIG: '{"browse": true}'}, "no-tools": budget}
    assert passed_on == {"no-config": {ROUTER, TOOLS}, "with-config": {ROUTER, TOOLS, CONFIG}, "no-tools": set()}
