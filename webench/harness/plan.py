"""What a harness run is set up from: its agent config, which failed answers a resume asks again, and the agent
CLI's version."""

import subprocess
from collections.abc import Callable, Mapping
from types import MappingProxyType

from webench.errors import HarnessCliMissing, InvalidAgentConfigs
from webench.harness.answer import FINAL_ERRORS
from webench.harness.arms import HarnessArm
from webench.harness.kinds import HARNESSES
from webench.harness.settings import DEFAULT_SETUP, HarnessSettings
from webench.hashing import canonical_json, sha256_hex
from webench.models import AgentConfig, Harness, HarnessSetup, Response, Server
from webench.validation.config import SideBuild

CLI_VERSION_TIMEOUT_S = 30.0  # a generous bound: `--version` answers in seconds; past it the CLI is taken as hung
HARNESS_LOOP = "harness-1"
UNUSED_MAX_CALLS, UNUSED_MAX_TURNS = 10, 14
"""A harness config's ``max_calls`` and ``max_turns``: no agent CLI obeys them; they are set only because
``AgentConfig`` requires them. Fixed here (at the agent loop's values when harness runs began, so their hashes hold),
not read from ``agent_configs.toml``, so editing the agent loop's limits never changes a harness config's hash."""
SERVER_SECTIONS: Mapping[Server, tuple[str, ...]] = MappingProxyType(
    {"nimble-mcp": ("nimble",), "webrouter-mcp": ("webrouter",), "webrouter-nimble-only": ("webrouter", "nimble_only")}
)
"""The ``harness_configs.toml`` sections each server's launch reads."""
NIMBLE_ONLY_BASE = "planned-methods"  # the setup the nimble-only arm's own settings go over


def setup_of(arm: HarnessArm, server_setup: str) -> str:
    """The setup (``settings.with_setup``) the server of ``arm`` starts from when ``server_setup`` is asked for.
    InvalidAgentConfigs when another than the default one is asked for the nimble-only arm, which has its own."""
    if arm.server != "webrouter-nimble-only":
        return server_setup
    if server_setup != DEFAULT_SETUP:
        raise InvalidAgentConfigs(f"--server-setup {server_setup} is for webrouter-mcp; {arm.server} has its own")
    return NIMBLE_ONLY_BASE


def answer_settings_sha256(settings: HarnessSettings, arm: HarnessArm, model: str) -> str:
    """The digest of the harness settings that change what ``model`` on ``arm`` answers: the wording, the time
    limits, its server's and its CLI's sections, the draw of each budget kind it has, and the model's prices."""
    sent = settings.model_dump(
        include={
            "wording",
            "timeout_s",
            "time_cap_x",
            *SERVER_SECTIONS[arm.server],
            HARNESSES[arm.harness].settings_section,
        }
    )
    kinds = (("cost", arm.cost_budget), ("time", arm.time_budget))
    sent["budgets"] = {kind: getattr(settings.budgets, kind).model_dump() for kind, set_to in kinds if set_to != "none"}
    sent["model"] = settings.models[model].model_dump()
    return sha256_hex(canonical_json(sent))


def harness_config(
    settings: HarnessSettings, model: str, arm: HarnessArm, build: SideBuild, cli_version: str
) -> AgentConfig:
    """The agent config of ``model`` answering through ``arm``: its token prices and budget from the harness
    settings' ``[models]``. InvalidAgentConfigs when ``model`` isn't in ``[models]``."""
    priced = settings.models.get(model)
    if priced is None:
        raise InvalidAgentConfigs(
            f"{model} isn't in [models] of the harness settings; add its prices to harness_configs.toml"
        )
    name = f"{model}.{arm.harness}.{arm.server}"
    if arm.cost_budget != "none":
        name += f".cost-{arm.cost_budget}"
    if arm.time_budget != "none":
        name += f".time-{arm.time_budget}"
    return AgentConfig(
        name=name,
        model=model,
        budget_usd=priced.budget_usd,
        price_in_per_m=priced.price_in_per_m,
        price_out_per_m=priced.price_out_per_m,
        webrouter=build.webrouter,
        router=settings.webrouter.router,
        release=build.release,
        max_calls=UNUSED_MAX_CALLS,
        max_turns=UNUSED_MAX_TURNS,
        prompt_sha256=sha256_hex(settings.wording.prompt.encode()),
        loop=HARNESS_LOOP,
        harness=HarnessSetup(
            harness=arm.harness,
            server=arm.server,
            cost_budget=arm.cost_budget,
            time_budget=arm.time_budget,
            cli_version=cli_version,
            settings_sha256=answer_settings_sha256(settings, arm, model),
        ),
    )


def redo(response: Response, *, retry_failed: bool) -> bool:
    """Whether a resume asks a question again whose final response is ``response``."""
    if response.status == "ok":
        return False
    if response.status == "vendor_error":
        return retry_failed and not (response.error or "").startswith(FINAL_ERRORS)
    return True


def cli_version(harness: Harness, run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run) -> str:
    """The installed CLI's version line (``claude --version``, ``codex --version``). HarnessCliMissing when it isn't
    installed, fails, or prints nothing."""
    cli = HARNESSES[harness].cli
    try:
        done = run([cli, "--version"], capture_output=True, text=True, timeout=CLI_VERSION_TIMEOUT_S, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        raise HarnessCliMissing(f"`{cli} --version` didn't run ({error}); install {cli} and put it on PATH") from error
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        raise HarnessCliMissing(
            f"`{cli} --version` exited {done.returncode} printing {done.stdout.strip()!r}; install a working {cli}"
        )
    return lines[0].strip()
