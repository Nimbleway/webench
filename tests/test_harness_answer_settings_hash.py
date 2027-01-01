"""A harness config's hash covers the harness settings its arm sends and nothing else in ``harness_configs.toml``, so
pruning ``[provider_check]`` or pricing another model never orphans a run's answers."""

from pathlib import Path
from typing import Any

import pytest

from webench.harness.arms import HarnessArm
from webench.harness.plan import harness_config
from webench.harness.settings import HarnessSettings, load_harness_settings
from webench.hashing import agent_config_hash
from webench.validation.config import SideBuild

ROOT = Path(__file__).resolve().parents[1]
BUILD = SideBuild(webrouter="webrouter[all]==0.18.0", release="0.18.0")
MODEL = "claude-sonnet-5-5"
NIMBLE = HarnessArm(harness="claude-code", server="nimble-mcp")
WEBROUTER = HarnessArm(harness="claude-code", server="webrouter-mcp")
NIMBLE_ONLY = HarnessArm(harness="claude-code", server="webrouter-nimble-only")
CODEX_COST_TOLD = HarnessArm(harness="codex", server="nimble-mcp", cost_budget="told")
TIME_TOLD = HarnessArm(harness="claude-code", server="nimble-mcp", time_budget="told")
SETTINGS = load_harness_settings(ROOT / "harness_configs.toml")


def _edited(section: str, **changes: Any) -> HarnessSettings:
    return SETTINGS.model_copy(update={section: getattr(SETTINGS, section).model_copy(update=changes)})


def _priced(model: str, **changes: float) -> HarnessSettings:
    prices = SETTINGS.models[model].model_copy(update=changes or {"price_in_per_m": 99.0})
    return SETTINGS.model_copy(update={"models": {**SETTINGS.models, model: prices}})


def _with_time_seed(seed: int) -> HarnessSettings:
    budgets = SETTINGS.budgets.model_copy(update={"time": SETTINGS.budgets.time.model_copy(update={"seed": seed})})
    return SETTINGS.model_copy(update={"budgets": budgets})


def _hash(arm: HarnessArm, settings: HarnessSettings = SETTINGS) -> str:
    config = harness_config(settings, MODEL, arm, BUILD, "2.1.341")
    return agent_config_hash(config)


UNSENT = {
    "provider_check": (NIMBLE, _edited("provider_check", known_fail=[])),
    "another model's prices": (NIMBLE, _priced("gpt-6.2-sol")),
    "the webrouter server, on nimble-mcp": (NIMBLE, _edited("webrouter", served=["web_search"])),
    "the nimble server, on webrouter-mcp": (WEBROUTER, _edited("nimble", blocked_tools=[])),
    "the nimble-only server, on webrouter-mcp": (WEBROUTER, _edited("nimble_only", strip={})),
    "codex settings, on claude-code": (NIMBLE, _edited("codex", tool_timeout_s=1)),
    "claude code settings, on codex": (CODEX_COST_TOLD, _edited("claude_code", native_off=[])),
    "the time draw, on a cost-only arm": (CODEX_COST_TOLD, _with_time_seed(7)),
}
SENT = {
    "the wording": (NIMBLE, _edited("wording", safety="Be careful.")),
    "this model's prices": (NIMBLE, _priced(MODEL)),
    "this model's cached input share": (NIMBLE, _priced(MODEL, cached_input_share=0.5)),
    "the longest reply": (WEBROUTER, _edited("webrouter", max_chars=14000)),
    "timeout_s": (NIMBLE, SETTINGS.model_copy(update={"timeout_s": 1.0})),
    "the nimble server, on nimble-mcp": (NIMBLE, _edited("nimble", blocked_tools=[])),
    "the webrouter server, on webrouter-mcp": (WEBROUTER, _edited("webrouter", served=["web_search"])),
    "the webrouter server, on webrouter-nimble-only": (NIMBLE_ONLY, _edited("webrouter", hidden=[])),
    "the nimble-only server, on webrouter-nimble-only": (NIMBLE_ONLY, _edited("nimble_only", strip={})),
    "claude code settings, on claude-code": (NIMBLE, _edited("claude_code", native_off=[])),
    "codex settings, on codex": (CODEX_COST_TOLD, _edited("codex", tool_timeout_s=1)),
    "the time draw, on a time-told arm": (TIME_TOLD, _with_time_seed(7)),
}


@pytest.mark.parametrize(("arm", "edited"), UNSENT.values(), ids=UNSENT.keys())
def test_editing_a_setting_the_arm_never_sends_keeps_its_hash(arm: HarnessArm, edited: HarnessSettings) -> None:
    assert _hash(arm, edited) == _hash(arm)


@pytest.mark.parametrize(("arm", "edited"), SENT.values(), ids=SENT.keys())
def test_editing_a_setting_the_arm_sends_changes_its_hash(arm: HarnessArm, edited: HarnessSettings) -> None:
    assert _hash(arm, edited) != _hash(arm)
