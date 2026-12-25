"""The WebRouter build's environment a harness run uses, made once per ask before any question: a venv with the build
and the MCP library installed. Our proxy, WebRouter's MCP server and the nimble-only launcher run from it, so a
question's timed run sets nothing up; the build's provider key names and the provider check are read from it too."""

import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

from webench.errors import HarnessEnvironmentFailed, ProviderCheckDidNotFinish
from webench.harness.launch import Programs, inherited_env
from webench.harness.providers import RESULTS, ProviderResult
from webench.harness.settings import HARNESS_SETTINGS
from webench.parity.check import UvProbe, default_install
from webench.parity.facts import Facts, ProbeAsk
from webench.validation.environments import CandidateInstall, build_args

MCP_REQUIREMENT = "mcp==2.3.0"
"""The MCP library the proxy and the nimble-only launcher are written against; pyproject.toml pins the same."""
PROXY_REQUIREMENTS = (MCP_REQUIREMENT,)  # what the build's environment gets besides the build
INSTALL_TIMEOUT_S = 900.0  # each of making the venv and installing the build into it
KEY_NAMES_TIMEOUT_S = 120.0  # importing the build and reading its credential tables
PROVIDER_CHECK_TIMEOUT_S = 900.0  # one small call to each backend, 12 at a time


class BuildEnvironment(Protocol):
    """The seam to the build's environment."""

    def install(self, webrouter: str, into: Path) -> Path:
        """Makes the environment with ``webrouter`` (a requirement or a candidate build) at ``into``; its folder."""
        ...

    def key_names(self, environment: Path) -> tuple[str, ...]:
        """The env names of the build's provider keys (``python -m webench.harness.providers --key-names``)."""
        ...

    def server_facts(self, environment: Path, ask: ProbeAsk) -> Facts:
        """The facts of the server ``ask`` describes, started in ``environment``."""
        ...

    def default_facts(self, webrouter: str) -> Facts:
        """The facts of ``webrouter`` as a user installs it, in an environment of its own."""
        ...

    def check_providers(
        self, environment: Path, keys: Mapping[str, str], only: str | None, out: Path
    ) -> list[ProviderResult]:
        """The provider check with ``keys``, of ``only``'s backends when given; every result is written to ``out``."""
        ...


def _python(environment: Path) -> Path:
    return environment / "bin" / "python"


def programs(root: Path, environment: Path) -> Programs:
    """Our proxy, WebRouter's MCP server and the nimble-only launcher, run from ``environment`` with this repo's
    root on the path."""
    on_path = ("env", f"PYTHONPATH={root}")
    python = str(_python(environment))
    return Programs(
        proxy=(*on_path, python, "-m", "webench.harness.proxy"),
        webrouter_mcp=(*on_path, str(environment / "bin" / "web-router-mcp")),
        nimble_only=(*on_path, python, "-m", "webench.harness.nimble_only"),
    )


class UvEnvironment:
    """The build's environment made with uv. Every process gets ``inherited_env`` of the command's env, and only the
    provider check gets keys."""

    def __init__(self, root: Path, env: Mapping[str, str], candidate: CandidateInstall | None = None) -> None:
        """``candidate``: where a ``git:`` or ``built:`` build is installed from."""
        self._root = root
        self._inherited = inherited_env(env)
        self._probe = UvProbe(root, env)
        self._candidate = candidate

    def _build_args(self, webrouter: str) -> list[str]:
        return build_args(webrouter, webrouter, install=self._candidate)

    def _run(self, argv: Sequence[str], *, timeout_s: float, what: str) -> str:
        """``argv``'s stdout, with this repo's root on the path; its stderr shows as it runs."""
        on_path = {**self._inherited, "PYTHONPATH": str(self._root)}
        try:
            done = subprocess.run(argv, env=on_path, stdout=subprocess.PIPE, text=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired as error:
            raise HarnessEnvironmentFailed(f"{what} ran past {timeout_s:.0f}s; run again") from error
        if done.returncode != 0:
            raise HarnessEnvironmentFailed(f"{what} exited {done.returncode} (its output is above); fix it, run again")
        return done.stdout

    def install(self, webrouter: str, into: Path) -> Path:
        self._run(("uv", "venv", "--quiet", str(into)), timeout_s=INSTALL_TIMEOUT_S, what="`uv venv`")
        build = ["--editable" if arg == "--with-editable" else arg for arg in self._build_args(webrouter)]
        build = [arg for arg in build if arg != "--with"]
        self._run(
            ("uv", "pip", "install", "--quiet", "--python", str(_python(into)), *build, *PROXY_REQUIREMENTS),
            timeout_s=INSTALL_TIMEOUT_S,
            what=f"installing {webrouter}",
        )
        return into

    def key_names(self, environment: Path) -> tuple[str, ...]:
        printed = self._run(
            (str(_python(environment)), "-m", "webench.harness.providers", "--key-names"),
            timeout_s=KEY_NAMES_TIMEOUT_S,
            what="reading the build's key names",
        )
        return tuple(line.strip() for line in printed.splitlines() if line.strip())

    def server_facts(self, environment: Path, ask: ProbeAsk) -> Facts:
        return self._probe.in_environment(_python(environment), ask)

    def default_facts(self, webrouter: str) -> Facts:
        return self._probe([default_install(arg) for arg in self._build_args(webrouter)], ProbeAsk())

    def check_providers(
        self, environment: Path, keys: Mapping[str, str], only: str | None, out: Path
    ) -> list[ProviderResult]:
        """ProviderCheckDidNotFinish when it runs past ``PROVIDER_CHECK_TIMEOUT_S`` or writes no results."""
        argv = (
            *(str(_python(environment)), "-m", "webench.harness.providers"),
            *("--settings", str(self._root / HARNESS_SETTINGS), "--out", str(out)),
            *(() if only is None else ("--only", only)),
        )
        passed = {**keys, **self._inherited, "PYTHONPATH": str(self._root)}
        try:
            done = subprocess.run(argv, env=passed, timeout=PROVIDER_CHECK_TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired as error:
            raise ProviderCheckDidNotFinish(
                f"the provider check ran past {PROVIDER_CHECK_TIMEOUT_S:.0f}s; run again, or pass --skip-provider-check"
            ) from error
        if not out.exists():
            raise ProviderCheckDidNotFinish(
                f"the provider check exited {done.returncode} without results (its output is above); fix it, or "
                "pass --skip-provider-check"
            )
        return RESULTS.validate_json(out.read_bytes())
