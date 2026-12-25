"""The agent config hash."""

import re
from typing import Any

import pytest
from pydantic import ValidationError

from tests.fixtures import agent_config
from webench.hashing import agent_config_hash
from webench.models import AgentConfig, HarnessSetup

OTHER_VALUES: dict[str, Any] = {
    "model": "gpt-6.1-sol",
    "side": "candidate",
    "budget_usd": 0.083,
    "price_in_per_m": 10.0,
    "price_out_per_m": 50.0,
    "webrouter": "webrouter[all]==0.17.0",
    "router": "rules",
    "release": "0.1.4",
    "max_calls": 5,
    "max_turns": 7,
    "prompt_sha256": "2" * 64,
    "loop": "1",
    "arm": "native",
    "search_fee_usd": 0.01,
    "tool_source": "mcp",
    "server_settings": (("WEB_ROUTER_MCP_MAX_CHARS", "4000"),),
    "harness": HarnessSetup(
        harness="claude-code", server="nimble-mcp", cli_version="2.1.341 (Claude Code)", settings_sha256="3" * 64
    ),
}
"""Per hashed field, a value the fixture's base config doesn't have."""


def test_agent_config_hash_is_16_hex() -> None:
    assert re.fullmatch(r"[0-9a-f]{16}", agent_config_hash(agent_config()))


@pytest.mark.parametrize("unhashed", [{"name": "renamed"}, {"expected_usd": 0.2}])
def test_agent_config_hash_ignores_the_name_and_the_expected_cost(unhashed: dict[str, object]) -> None:
    config = agent_config()
    assert agent_config_hash(config) == agent_config_hash(config.model_copy(update=unhashed))


def test_every_other_agent_config_field_changes_the_hash() -> None:
    """A field added to AgentConfig is hashed unless it is left out on purpose: then this test needs its value."""
    config = agent_config()
    hashed = set(AgentConfig.model_fields) - {"name", "expected_usd"}
    assert hashed == set(OTHER_VALUES)
    for field, value in OTHER_VALUES.items():
        assert getattr(config, field) != value
        changed = config.model_copy(update={field: value})
        assert agent_config_hash(changed) != agent_config_hash(config), field


def test_both_sides_of_one_build_are_two_configs() -> None:
    base = agent_config(side="base")
    same_build = base.model_copy(update={"side": "candidate"})
    assert agent_config_hash(base) != agent_config_hash(same_build)


def test_a_webrouter_config_keeps_the_hash_it_had_before_arms() -> None:
    """Answers stored before configs named an arm stay theirs: the default arm and fee are left out of the hash."""
    assert agent_config_hash(agent_config(loop="1")) == "1b9a449884ac9a46"
    assert agent_config_hash(agent_config()) != "1b9a449884ac9a46"


def test_answers_of_different_arms_never_share_a_config() -> None:
    alone = agent_config(arm="alone", webrouter=None, router=None, release=None)
    native = agent_config(arm="native", webrouter=None, router=None, release=None, search_fee_usd=0.01)
    assert len({agent_config_hash(config) for config in (agent_config(), alone, native)}) == 3


@pytest.mark.parametrize(
    ("over", "message"),
    [({"arm": "search"}, "arm"), ({"arm": "alone"}, "no web tool"), ({"webrouter": None}, "webrouter")],
)
def test_an_agent_config_with_invalid_arm_fields_is_refused(over: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        agent_config(**over)
