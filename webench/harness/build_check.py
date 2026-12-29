"""Installing a harness run's WebRouter build and checking it before anything is asked: the keys its processes get,
and for a WebRouter arm the provider check, its results kept in the run folder."""

from collections.abc import Mapping, Sequence
from datetime import timedelta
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
    """The keys the arm's MCP server reads: every key ``build_key_names`` gives for WebRouter's, else Nimble's (the
    Nimble MCP's bearer, and the Nimble-only router's one provider)."""
    return build_key_names if arm.server == "webrouter-mcp" else (settings.nimble.bearer_env,)


def any_of(names: Sequence[str]) -> KeyNeed:
    return tuple((name,) for name in names)


class CheckedBuild(Record):
    """The build's environment, installed, with what its provider check found, and the keys the run's processes get."""

    installed: Path
    keys: dict[str, str]
    server_key_names: list[str]  # those of ``keys`` the arm's MCP server reads
    provider_check: list[ProviderResult] = Field(default_factory=list)  # empty when no check ran


def unchecked_build(
    arm: HarnessArm,
    settings: HarnessSettings,
    installed: Path,
    env: Mapping[str, str],
    *,
    environment: BuildEnvironment,
    codex_auth: Path | None,
) -> CheckedBuild:
    """The build that ``environment`` installed at ``installed``, with the keys the run's processes get. Calls no
    provider. MissingKeys when no key its server reads is set."""
    build_key_names = environment.key_names(installed) if arm.server == "webrouter-mcp" else ()
    needed = server_keys(arm, settings, build_key_names)
    require_keys([any_of(needed)], env)
    keys = {name: env[name] for name in (*model_keys(arm, codex_auth), *needed) if is_set(name, env)}
    return CheckedBuild(installed=installed, keys=keys, server_key_names=[name for name in needed if name in keys])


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
) -> CheckedBuild:
    """``environment`` installs ``webrouter`` at ``into``; MissingKeys when no key its server reads is set; then a
    WebRouter arm runs the provider check (``CHECKED_SERVERS``) unless ``skip_provider_check``, its results kept in
    the run ``folder`` and returned: ProvidersFailing when a backend not on the known-fail list fails."""
    installed = environment.install(webrouter, into)
    build = unchecked_build(arm, settings, installed, env, environment=environment, codex_auth=codex_auth)
    if skip_provider_check or arm.server not in CHECKED_SERVERS:
        return build
    results = check_providers(build, arm, RunFolder(folder), environment=environment, clock=clock)
    return build.model_copy(update={"provider_check": results})


def check_providers(
    build: CheckedBuild, arm: HarnessArm, folder: RunFolder, *, environment: BuildEnvironment, clock: Clock
) -> list[ProviderResult]:
    """The provider check of ``arm``, whose server is one of ``CHECKED_SERVERS``. It bills, so its results stay in
    ``folder``, beside those of other checks. ProvidersFailing when a backend not on the known-fail list fails."""
    at = clock.now()
    while (out := folder.provider_check(at)).exists():
        at += timedelta(microseconds=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    server = {name: build.keys[name] for name in build.server_key_names}
    results = environment.check_providers(build.installed, server, CHECKED_SERVERS[arm.server], out)
    _refuse_failing(results)
    return results


def _refuse_failing(results: list[ProviderResult]) -> None:
    if bad := failing(results):
        known = sum(r.ok is False and r.known for r in results)
        tolerated = f" ({known} on the known-fail list tolerated)" if known else ""
        raise ProvidersFailing(
            f"the provider check failed for {', '.join(f'{r.method}:{r.provider}' for r in bad)}{tolerated}; fix "
            "those backends, add them to known_fail in harness_configs.toml with the reason, or pass "
            "--skip-provider-check"
        )
