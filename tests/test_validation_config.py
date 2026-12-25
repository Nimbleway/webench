"""The agent settings file and the agent configs it gives."""

from pathlib import Path

import pytest

from webench.agent import prompt
from webench.errors import InvalidAgentConfigs
from webench.hashing import agent_config_hash
from webench.models import AgentConfig
from webench.validation.config import SideBuild, agent_configs, arm_config, load_agent_settings

REPO_SETTINGS = Path(__file__).resolve().parents[1] / "agent_configs.toml"
BASE = SideBuild(webrouter="webrouter[all]==0.18.0", release="0.1.3")
CANDIDATE = SideBuild(webrouter="git:0123abc", release="0.2.0")
SETTINGS = """
router = "data-driven"
requirements = ["anthropic==2.18.0"]

[[model]]
name = "claude-sonnet-5-5"
budget_usd = 0.36
price_in_per_m = 2.0
price_out_per_m = 10.0

[[model]]
name = "gpt-6.1-sol"
budget_usd = 0.083
price_in_per_m = 2.0
price_out_per_m = 10.0
"""


def settings_file(tmp_path: Path, text: str = SETTINGS) -> Path:
    path = tmp_path / "agent_configs.toml"
    path.write_text(text)
    return path


def test_each_model_gets_a_config_on_each_side_and_alone(tmp_path: Path) -> None:
    configs = agent_configs(load_agent_settings(settings_file(tmp_path)), base=BASE, candidate=CANDIDATE)
    assert [config.name for config in configs] == [
        "claude-sonnet-5-5@base",
        "claude-sonnet-5-5@candidate",
        "claude-sonnet-5-5@alone",
        "gpt-6.1-sol@base",
        "gpt-6.1-sol@candidate",
        "gpt-6.1-sol@alone",
    ]
    sonnet_base, sonnet_candidate, sonnet_alone, sol_base, _, sol_alone = configs
    assert (sonnet_alone.arm, sonnet_alone.webrouter, sonnet_alone.router) == ("alone", None, None)
    assert (sol_alone.budget_usd, sol_alone.prompt_sha256) == (0.083, prompt.prompt_sha256("alone"))
    assert len({agent_config_hash(config) for config in configs}) == 6
    configs = [config for config in configs if config.arm == "webrouter"]
    assert (sonnet_base.webrouter, sonnet_base.release) == ("webrouter[all]==0.18.0", "0.1.3")
    assert (sonnet_candidate.webrouter, sonnet_candidate.release) == ("git:0123abc", "0.2.0")
    assert (sol_base.budget_usd, sol_base.price_in_per_m, sol_base.price_out_per_m) == (5.0, 2.0, 10.0)
    assert sol_base.guide_usd() == 0.083
    assert {(c.router, c.max_calls, c.max_turns) for c in configs} == {("data-driven", 60, 60)}
    assert {(c.tool_source, c.server_settings) for c in configs} == {("mcp", ())}
    told = prompt.prompt_sha256(server_tools=True)
    assert {(c.prompt_sha256, c.loop) for c in configs} == {(told, prompt.LOOP_VERSION)}


def test_our_own_web_tool_keeps_the_config_hash_it_had_before_the_server(tmp_path: Path) -> None:
    settings = load_agent_settings(settings_file(tmp_path)).model_copy(update={"web_tool": "direct"})
    base, *_ = agent_configs(settings, base=BASE, candidate=CANDIDATE)
    assert (base.max_calls, base.max_turns, base.budget_usd) == (10, 14, 0.36)
    assert (base.tool_source, base.prompt_sha256) == ("direct", prompt.prompt_sha256())
    before = base.model_dump(exclude={"tool_source", "server_settings"})
    assert agent_config_hash(AgentConfig.model_validate(before)) == agent_config_hash(base)


def test_the_repos_settings_are_the_three_models_of_the_published_comparison() -> None:
    settings = load_agent_settings(REPO_SETTINGS)
    assert [(m.name, m.budget_usd) for m in settings.models] == [
        ("claude-sonnet-5-5", 0.36),
        ("gpt-6.2-astra", 0.188),
        ("gpt-6.1-sol", 0.083),
    ]
    assert settings.router == "data-driven" and (settings.max_calls, settings.max_turns) == (10, 14)
    assert all("==" in requirement for requirement in settings.requirements)  # every SDK pinned


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("router = [", "agent_configs.toml"),
        (SETTINGS + "\nsurprise = 1\n", "surprise"),
        ('router = "data-driven"\n', "at least one"),
        (SETTINGS.replace("budget_usd = 0.36", "budget_usd = 0"), "budget_usd"),
        (SETTINGS + SETTINGS.split("[[model]]")[1].join(["[[model]]", ""]), "twice"),
    ],
)
def test_settings_that_cant_be_used_are_refused(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(InvalidAgentConfigs, match=match):
        load_agent_settings(settings_file(tmp_path, text))


def test_a_missing_settings_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidAgentConfigs, match="doesn't exist"):
        load_agent_settings(tmp_path / "nowhere.toml")


ARMS_SETTINGS = (
    SETTINGS.replace('["anthropic==2.18.0"]', '["anthropic==2.18.0", "boto3==1.40.0"]').replace(
        'price_out_per_m = 10.0\n\n[[model]]\nname = "gpt-6.1-sol"',
        'price_out_per_m = 10.0\narms = ["alone", "native", "webrouter"]\n\n[[model]]\nname = "gpt-6.1-sol"',
    )
    + '\n[[model]]\nname = "nova-pro"\nbudget_usd = 0.05\nprice_in_per_m = 0.8\nprice_out_per_m = 3.2\n'
    + 'arms = ["alone"]\n'
)


def test_a_model_names_its_arms_and_validate_runs_the_webrouter_ones_with_alone(tmp_path: Path) -> None:
    settings = load_agent_settings(settings_file(tmp_path, ARMS_SETTINGS))
    sonnet, sol, nova = settings.models
    assert (sonnet.arms, sol.arms, nova.arms) == (["alone", "native", "webrouter"], ["webrouter"], ["alone"])
    names = [config.name for config in agent_configs(settings, base=BASE, candidate=CANDIDATE)]
    assert names == [
        "claude-sonnet-5-5@base",
        "claude-sonnet-5-5@candidate",
        "claude-sonnet-5-5@alone",
        "gpt-6.1-sol@base",
        "gpt-6.1-sol@candidate",
        "gpt-6.1-sol@alone",
    ]


@pytest.mark.parametrize(
    ("arm", "expected"),
    [
        ("alone", (None, None, 0.0, prompt.prompt_sha256("alone"))),
        ("native", (None, None, 0.01, prompt.prompt_sha256("native"))),
    ],
)
def test_an_arm_config_holds_that_arms_prompt_and_fee_and_no_build(
    tmp_path: Path, arm: str, expected: tuple[object, ...]
) -> None:
    settings = load_agent_settings(settings_file(tmp_path, ARMS_SETTINGS))
    config = arm_config(settings, settings.models[0], arm)
    assert config.name == f"claude-sonnet-5-5.{arm}" and config.arm == arm
    assert (config.webrouter, config.side, config.search_fee_usd, config.prompt_sha256) == expected


@pytest.mark.parametrize(
    ("arms", "match"), [('["search"]', r"'search'.*nova-pro"), ('["native"]', r"nova-pro.*native")]
)
def test_an_arm_a_model_cant_run_is_refused_naming_both(tmp_path: Path, arms: str, match: str) -> None:
    text = ARMS_SETTINGS.replace('arms = ["alone"]', f"arms = {arms}")
    with pytest.raises(InvalidAgentConfigs, match=match):
        load_agent_settings(settings_file(tmp_path, text))


def test_a_bedrock_model_needs_boto3_among_the_workers_packages(tmp_path: Path) -> None:
    without = ARMS_SETTINGS.replace(', "boto3==1.40.0"', "")
    assert without != ARMS_SETTINGS
    with pytest.raises(InvalidAgentConfigs, match=r"nova-pro.*boto3.*requirements"):
        load_agent_settings(settings_file(tmp_path, without))
    assert load_agent_settings(settings_file(tmp_path, ARMS_SETTINGS)).models[-1].name == "nova-pro"


@pytest.mark.parametrize(
    "requirement", ["boto3", "Boto3>=1.34", "boto3[crt]==1.40.0", "boto3 @ file:///wheels/boto3.whl"]
)
def test_boto3_is_found_however_its_requirement_is_written(tmp_path: Path, requirement: str) -> None:
    text = ARMS_SETTINGS.replace('"boto3==1.40.0"', f'"{requirement}"')
    assert load_agent_settings(settings_file(tmp_path, text)).requirements[-1] == requirement


def test_settings_with_no_bedrock_model_need_no_boto3(tmp_path: Path) -> None:
    assert "boto3" not in SETTINGS
    assert load_agent_settings(settings_file(tmp_path, SETTINGS)).models


def test_webrouter_on_a_bedrock_model_with_no_tool_calling_is_refused_in_the_settings(tmp_path: Path) -> None:
    text = ARMS_SETTINGS.replace('name = "nova-pro"', 'name = "gemma-3-27b"').replace(
        'arms = ["alone"]', 'arms = ["alone", "webrouter"]'
    )
    with pytest.raises(InvalidAgentConfigs, match=r"gemma-3-27b.*webrouter"):
        load_agent_settings(settings_file(tmp_path, text))


def test_settings_with_no_model_on_the_webrouter_arm_give_validate_nothing_to_run(tmp_path: Path) -> None:
    text = ARMS_SETTINGS.replace('arms = ["alone", "native", "webrouter"]', 'arms = ["alone"]').replace(
        'name = "gpt-6.1-sol"', 'name = "gpt-6.1-sol"\narms = ["native"]'
    )
    settings = load_agent_settings(settings_file(tmp_path, text))
    with pytest.raises(InvalidAgentConfigs, match="webrouter"):
        agent_configs(settings, base=BASE, candidate=CANDIDATE)
