"""Installing a harness run's WebRouter build and checking it before anything is asked: the keys its processes get,
and for a WebRouter arm the provider check, its results kept in the run folder."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

from pydantic import Field

from webench.errors import ProvidersFailing
from webench.harness.arms import NIMBLE, HarnessArm
from webench.harness.environment import BuildEnvironment
from webench.harness.kinds import HARNESSES
from webench.harness.providers import ProviderResult, failing
from webench.harness.settings import HarnessSettings
from webench.models import Record
from webench.ports import Clock
from webench.store import RunFolder
from webench.vendors.keys import KeyNeed, is_set, require_keys

CHECKED_SERVERS: Mapping[str, str | None] = MappingProxyType({"webrouter-mcp": None, "webrouter-nimble-only": NIMBLE})
"""The servers the provider check runs for, and the one provider each is held to (None: every backend)."""


def model_keys(arm: HarnessArm, codex_auth: Path | None) -> tuple[str, ...]:
    """The model key the CLI needs: none for Codex with a login."""
    return () if arm.harness == "codex" and codex_auth is not None else (HARNESSES[arm.harness].model_key,)


def server_keys(arm: HarnessArm, settings: HarnessSettings, build_key_names: tuple[str, ...]) -> tuple[str, ...]:
    """The keys the arm's MCP server reads: every key ``build_key_names`` gives for WebRouter's, a hosted server's
    own, else Nimble's (the Nimble MCP's bearer, and the Nimble-only router's one provider)."""
    if arm.server == "webrouter-mcp":
        return build_key_names
    hosted = {"exa-mcp": settings.exa, "parallel-mcp": settings.parallel}.get(arm.server)
    return (hosted.key_env if hosted else settings.nimble.bearer_env,)


def any_of(names: Sequence[str]) -> KeyNeed:
    return tuple((name,) for name in names)


class CheckedBuild(Record):
    """The build's environment, installed and checked, and the keys the run's processes get."""

    installed: Path
    keys: dict[str, str]
    server_key_names: list[str]  # those of ``keys`` the arm's MCP server reads
    provider_check: list[ProviderResult] = Field(default_factory=list)  # empty when no check ran


def checked_build(
    arm: HarnessArm,
    settings: HarnessSettings,
    webrouter: str,
    folder: Path,
    env: Mapping[str, str],
    *,
    environment: BuildEnvironment,
    into: Path,
    codex_auth: Path | None,
    skip_provider_check: bool,
    clock: Clock,
    verify: Callable[[Path, list[str]], None],
) -> CheckedBuild:
    """``environment`` installs ``webrouter`` at ``into``; MissingKeys when no key its server reads is set; then
    ``verify`` gets the environment and the server's key names, before anything is paid for; then a
    WebRouter arm runs the provider check (``CHECKED_SERVERS``) unless ``skip_provider_check``, its results kept in
    the run ``folder`` and returned: ProvidersFailing when a backend not on the known-fail list fails."""
    installed = environment.install(webrouter, into)
    build_key_names = environment.key_names(installed) if arm.server == "webrouter-mcp" else ()
    needed = server_keys(arm, settings, build_key_names)
    require_keys([any_of(needed)], env)
    keys = {name: env[name] for name in (*model_keys(arm, codex_auth), *needed) if is_set(name, env)}
    server_key_names = [name for name in needed if name in keys]
    verify(installed, server_key_names)
    if skip_provider_check or arm.server not in CHECKED_SERVERS:
        return CheckedBuild(installed=installed, keys=keys, server_key_names=server_key_names)
    out = RunFolder(folder).provider_check(clock.now())
    out.parent.mkdir(parents=True, exist_ok=True)
    server = {name: keys[name] for name in server_key_names}
    results = environment.check_providers(installed, server, CHECKED_SERVERS[arm.server], out)
    _refuse_failing(results)
    return CheckedBuild(installed=installed, keys=keys, server_key_names=server_key_names, provider_check=results)


def _refuse_failing(results: list[ProviderResult]) -> None:
    if bad := failing(results):
        known = sum(r.ok is False and r.known for r in results)
        tolerated = f" ({known} on the known-fail list tolerated)" if known else ""
        raise ProvidersFailing(
            f"the provider check failed for {', '.join(f'{r.method}:{r.provider}' for r in bad)}{tolerated}; fix "
            "those backends, add them to known_fail in harness_configs.toml with the reason, or pass "
            "--skip-provider-check"
        )
