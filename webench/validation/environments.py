"""The command that starts an agent config's worker in its own throwaway environment.

Base and candidate need different WebRouter builds, and webench itself pins a third, so each worker runs under
``uv run --isolated --no-project`` with exactly: its WebRouter build, the pinned SDKs, and this repo's ``src`` on
the path for the agent package. A released build is installed by its requirement. A candidate is installed from a
checkout, which must be at the commit the agent config names with nothing uncommitted (the config's hash says which
code answered), or from the wheel ``candidate_build`` made of a candidate folder over a release: a WebRouter wheel
alone, or a ``webrouter-data-driven`` wheel beside the baseline WebRouter release that pins it.
"""

import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from webench.errors import CandidateBuildFailed, CandidateCheckoutMismatch
from webench.models import AgentConfig, Record
from webench.validation.candidate_build import BUILT, TABLES_PACKAGE

WORKER_MODULE = "webench.agent.worker"
GIT_BUILD = "git:"  # an agent config's ``webrouter`` for a build from a checkout: "git:<commit>"
CHECKOUT_EXTRAS = "[all]"  # every provider's client, as a released "webrouter[all]" has


class CandidateInstall(Record):
    """Where the candidate side's WebRouter comes from: a checkout (``git:`` builds) or a built wheel (``built:``)."""

    checkout: Path | None = None
    wheel: Path | None = None
    beside: str | None = None  # for a webrouter-data-driven wheel: the released WebRouter it installs beside


def _git(checkout: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(checkout), *args], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise CandidateCheckoutMismatch(f"{checkout} isn't a git checkout git can read: {done.stderr.strip()}")
    return done.stdout.strip()


def checkout_commit(checkout: Path) -> str:
    """The commit a checkout is at. CandidateCheckoutMismatch when git can't read it."""
    return _git(checkout, "rev-parse", "HEAD")


def _checked(name: str, webrouter: str, checkout: Path | None) -> Path:
    """The checkout, once it is at the build's commit with nothing uncommitted."""
    commit = webrouter.removeprefix(GIT_BUILD)
    if checkout is None:
        raise CandidateCheckoutMismatch(
            f"{name} is built from commit {commit}: pass the WebRouter checkout that is at it"
        )
    if not (head := _git(checkout, "rev-parse", "HEAD")).startswith(commit):
        raise CandidateCheckoutMismatch(
            f"{checkout} is at {head[:12]}, but {name} names commit {commit}: check that commit out"
        )
    # An untracked file is installed with the checkout too (a new module, say): it counts as a change.
    if changed := _git(checkout, "status", "--porcelain"):
        raise CandidateCheckoutMismatch(
            f"{checkout} has uncommitted changes ({changed.splitlines()[0].strip()}, ...): the answers wouldn't be "
            f"commit {commit}'s. Commit or stash them"
        )
    return checkout


def check_candidate_checkout(config: AgentConfig, checkout: Path | None) -> None:
    """CandidateCheckoutMismatch unless a ``git:`` build's checkout is at its commit with nothing uncommitted. A
    released build is installed by its requirement and needs no checkout. Run before anything is asked, so a wrong
    checkout costs nothing."""
    if config.arm == "webrouter" and config.web_tool().webrouter.startswith(GIT_BUILD):
        _checked(config.name, config.web_tool().webrouter, checkout)


def build_args(name: str, webrouter: str, *, install: CandidateInstall | None = None) -> list[str]:
    """``uv run``'s arguments that install one WebRouter build: a ``git:`` build from its checkout, a ``built:`` one
    from its wheel (beside the release it names, for a webrouter-data-driven wheel), a release by its requirement.
    ``name`` is what an error calls the build's user."""
    install = install or CandidateInstall()
    checkout, wheel = install.checkout, install.wheel
    if webrouter.startswith(GIT_BUILD):
        return ["--with-editable", f"{_checked(name, webrouter, checkout)}{CHECKOUT_EXTRAS}"]
    if webrouter.startswith(BUILT):
        if wheel is None or not wheel.is_file():
            raise CandidateBuildFailed(f"{name} is the built WebRouter {webrouter}; its wheel isn't there")
        if install.beside is not None:
            return ["--with", install.beside, "--with", f"{TABLES_PACKAGE} @ {wheel.resolve().as_uri()}"]
        return ["--with", f"webrouter{CHECKOUT_EXTRAS} @ {wheel.resolve().as_uri()}"]
    return ["--with", webrouter]


def worker_command(
    config: AgentConfig, *, requirements: Sequence[str], concurrency: int, install: CandidateInstall | None = None
) -> list[str]:
    """The command for ``config``'s worker, answering ``concurrency`` questions at once: as many as the parent keeps
    out to it, so neither waits on the other. CandidateCheckoutMismatch when a ``git:`` build has no checkout at that
    commit, clean; CandidateBuildFailed when a ``built:`` build has no wheel. An arm with no web tool of ours gets no
    WebRouter build."""
    build: list[str] = []
    router: list[str] = []
    if config.arm == "webrouter":
        tool = config.web_tool()
        router = ["--router", tool.router]
        if config.tool_source == "mcp":
            router += ["--server", json.dumps(dict(config.server_settings))]
        build = build_args(config.name, tool.webrouter, install=install)
    packages = [part for requirement in requirements for part in ("--with", requirement)]
    worker = [*("python", "-m", WORKER_MODULE), *router, *("--concurrency", str(concurrency))]
    return ["uv", "run", "--no-project", "--isolated", *build, *packages, *worker]


def worker_env(env: Mapping[str, str], *, src: Path) -> dict[str, str]:
    """The worker's environment: the caller's (it holds the keys), with only this repo's root on the Python
    path, so the agent package is found and nothing else of the caller's is."""
    return {**env, "PYTHONPATH": str(src)}
