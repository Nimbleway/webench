"""The harness settings file (``harness_configs.toml``): the agent's wording, time limits, and each arm's server."""

from pathlib import Path
from typing import Any

from webench.errors import InvalidHarnessSettings
from webench.models import Record
from webench.toml_files import load_toml_model


class Wording(Record):
    prompt: str  # holds {q}
    safety: str
    budget_told: str  # holds {b}
    time_told: str  # holds {t} and {cap}


class NimblePrices(Record):
    """Nimble's published list prices (USD), for a Nimble MCP call WebRouter's price list has no row for."""

    search_fast_usd: float
    search_lite_usd: float
    search_per_result_usd: float
    search_default_results: int
    extract_usd: float
    extract_driver_usd: float
    template_run_usd: float
    agent_run_tier_usd: float
    agent_run_unknown_usd: float
    max_run_usd: float
    map_usd: float
    crawl_page_usd: float
    crawl_default_limit: int


class NimbleServer(Record):
    url: str
    bearer_env: str
    blocked_tools: list[str]
    max_reply_bytes: int
    prices: NimblePrices


class WebRouterServer(Record):
    """How the WebRouter server is set up. With nothing in ``served`` it gets none of these settings: a default
    installation."""

    router: str
    router_config: dict[str, Any]
    served: list[str]
    hidden: list[str]
    strip: dict[str, list[str]]


class NimbleOnlyServer(Record):
    router_config: dict[str, Any]
    strip: dict[str, list[str]]


class ClaudeCodeSettings(Record):
    native_off: list[str]


class CodexSettings(Record):
    features_off: list[str]
    startup_timeout_s: int
    tool_timeout_s: int


class DrawSettings(Record):
    """How one kind of per-question budget is drawn (``webench.harness.budgets.draw``)."""

    seed: int
    u_low: float
    u_high: float
    scale_to_mean: bool
    decimals: int


class BudgetSettings(Record):
    cost: DrawSettings
    time: DrawSettings


class ModelPrices(Record):
    """A model's token prices (USD per 1M), the share of the input price a cached input token is billed at, and the
    agent config's nominal budget."""

    price_in_per_m: float
    price_out_per_m: float
    cached_input_share: float
    budget_usd: float


class ProviderCheckSettings(Record):
    query: str
    url: str
    extra_search: list[str]
    workers: int
    retry_wait_s: float
    known_fail: list[str]  # "method:provider"


class HarnessSettings(Record):
    timeout_s: float
    time_cap_x: float
    wording: Wording
    nimble: NimbleServer
    webrouter: WebRouterServer
    webrouter_setups: dict[str, WebRouterServer] = {}
    nimble_only: NimbleOnlyServer
    claude_code: ClaudeCodeSettings
    codex: CodexSettings
    budgets: BudgetSettings
    models: dict[str, ModelPrices]
    provider_check: ProviderCheckSettings


HARNESS_SETTINGS = "harness_configs.toml"  # at the repo root


def load_harness_settings(path: Path) -> HarnessSettings:
    """The settings in ``path``. InvalidHarnessSettings when the file is missing, isn't TOML, or has a setting
    webench doesn't know."""
    return load_toml_model(
        path,
        HarnessSettings,
        lambda reason: InvalidHarnessSettings(
            f"{path}: {reason}; fix those settings, or pass the harness settings file"
        ),
    )


DEFAULT_SETUP = "default"  # the [webrouter] section


def with_setup(settings: HarnessSettings, name: str) -> HarnessSettings:
    """``settings`` with the WebRouter server set up as ``[webrouter_setups.<name>]``. InvalidHarnessSettings for a
    name the file doesn't have."""
    if name == DEFAULT_SETUP:
        return settings
    if name not in settings.webrouter_setups:
        known = ", ".join([DEFAULT_SETUP, *settings.webrouter_setups])
        raise InvalidHarnessSettings(f"{HARNESS_SETTINGS} has no WebRouter setup {name}; it has {known}")
    return settings.model_copy(update={"webrouter": settings.webrouter_setups[name]})
