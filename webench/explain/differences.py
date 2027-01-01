"""What differs between two arms of webench's own runs, from the settings their configs record."""

from collections.abc import Mapping, Sequence
from types import MappingProxyType

from webench.models import AgentConfig, HarnessSetup, ManifestVendorConfig

RunConfig = AgentConfig | ManifestVendorConfig

AGENT_SETTINGS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "the web tool": ("arm", "search_fee_usd"),
        "the WebRouter build and its router release": ("webrouter", "router", "release"),
        "the agent's prompt": ("prompt_sha256",),
        "the agent loop": ("loop",),
        "the budget per question": ("budget_usd",),
        "the limits on calls and turns": ("max_calls", "max_turns"),
        "the model's token prices": ("price_in_per_m", "price_out_per_m"),
    }
)
"""An agent config's fields by what a reader calls them. Its model is the setup, which the arms of a pair share."""

HARNESS_SETTINGS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "the MCP server": ("server",),
        "the web budget": ("cost_budget",),
        "the time budget": ("time_budget",),
        "the CLI version": ("cli_version",),
        "the harness settings": ("settings_sha256",),
    }
)


def is_plain(config: ManifestVendorConfig) -> bool:
    """Whether the config is its vendor's tier and nothing more, not a variant of it."""
    return config.name == f"{config.vendor}.{config.tool}@{config.tier}"


def _changed(
    settings: Mapping[str, tuple[str, ...]], one: AgentConfig | HarnessSetup, other: AgentConfig | HarnessSetup
) -> list[str]:
    return [
        what
        for what, fields in settings.items()
        if any(getattr(one, field) != getattr(other, field) for field in fields)
    ]


def _of_agents(one: AgentConfig, other: AgentConfig) -> list[str]:
    changed = _changed(AGENT_SETTINGS, one, other)
    if one.harness is not None and other.harness is not None:
        return [*_changed(HARNESS_SETTINGS, one.harness, other.harness), *changed]
    return changed


def _of_vendors(one: ManifestVendorConfig, other: ManifestVendorConfig) -> list[str]:
    checks = {
        "the vendor": one.vendor != other.vendor,
        "the tool": one.tool != other.tool,
        "the effort tier": one.tier != other.tier,
        # two plain tiers have other parameters because the tier sets them
        "the vendor settings": one.params != other.params
        if one.name == other.name
        else not (is_plain(one) and is_plain(other)),
    }
    return [what for what, differs in checks.items() if differs]


def differing(pairs: Sequence[tuple[RunConfig, RunConfig]]) -> list[str]:
    """Every setting that differs within any of ``pairs``, the two arms' configs of one setup, each once."""
    found: list[str] = []
    for one, other in pairs:
        if isinstance(one, AgentConfig) and isinstance(other, AgentConfig):
            found += _of_agents(one, other)
        elif isinstance(one, ManifestVendorConfig) and isinstance(other, ManifestVendorConfig):
            found += _of_vendors(one, other)
        else:
            found.append("the kind of run")
    return list(dict.fromkeys(found))
