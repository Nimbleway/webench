"""The parity check of a run: its server's facts against a default installation's, and the refusal."""

import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

from pydantic import TypeAdapter

from webench.errors import ParityCheckFailed, ServerDiffersFromDefault
from webench.harness.launch import inherited_env
from webench.models import AgentConfig, Record
from webench.parity.facts import Difference, Facts, ProbeAsk, differences
from webench.parity.rules import Allowed, Judged, judged
from webench.vendors.keys import is_set

PROBE_MODULE = "webench.parity.probe"
PROBE_TIMEOUT_S = 900.0  # installing a build the machine has never seen
DEFAULT_EXTRA = "[mcp]"  # the documented install: uvx --from "webrouter[mcp]" web-router-mcp
FACTS: TypeAdapter[dict[str, str]] = TypeAdapter(dict[str, str])
WEB_TOOL = "client.web_tool"


class ParityReport(Record):
    """What the check found: each difference with its reason, and what the candidate changes for its users."""

    providers: dict[str, str] = {}  # per agent config: what its server can pick from, since a missing key changes it
    judged: list[Judged] = []
    candidate_changes: list[Difference] = []

    @property
    def lines(self) -> list[str]:
        """The report as printed: each server's providers, the run's differences, then the candidate's."""
        found = [
            *(f"differs from a default installation: {line}" for line in self.judged),
            *(f"the candidate changes: {change.name}" for change in self.candidate_changes),
        ] or ["the same as a default installation"]
        return [*(f"providers of {name}: {line}" for name, line in self.providers.items()), *found]


class Probe(Protocol):
    """The seam to a build's server: installs the build by ``install`` (``uv run``'s arguments) and returns the
    facts of the server ``ask`` describes."""

    def __call__(self, install: Sequence[str], ask: ProbeAsk) -> Facts: ...


class UvProbe:
    """``Probe`` in a throwaway environment, made as a worker's is."""

    def __init__(self, root: Path, env: Mapping[str, str]) -> None:
        self._root = root
        self._env = inherited_env(env)
        self._set_names = sorted(name for name in env if is_set(name, env))

    def __call__(self, install: Sequence[str], ask: ProbeAsk) -> Facts:
        return self._facts(["uv", "run", "--no-project", "--isolated", *install, "python"], ask)

    def in_environment(self, python: Path, ask: ProbeAsk) -> Facts:
        """The same, in an environment that has the build already."""
        return self._facts([str(python)], ask)

    def _facts(self, python: Sequence[str], ask: ProbeAsk) -> Facts:
        command = [*python, "-m", PROBE_MODULE]
        named = ask.model_copy(update={"set_names": self._set_names})
        return run_probe(command, named, {**self._env, "PYTHONPATH": str(self._root)})


def run_probe(command: Sequence[str], ask: ProbeAsk, env: Mapping[str, str]) -> Facts:
    """The facts ``command``, a probe, prints. ParityCheckFailed when it doesn't."""
    try:
        done = subprocess.run(
            command,
            input=ask.model_dump_json(),
            env=dict(env),
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise ParityCheckFailed(f"the parity check ran past {PROBE_TIMEOUT_S:.0f}s; run again") from error
    if done.returncode != 0:
        raise ParityCheckFailed(f"the parity check couldn't read the server: {_last_line(done.stderr)}")
    return FACTS.validate_python(json.loads(done.stdout))


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "it printed no error"


def default_install(build: str) -> str:
    """The same build as its users install it: with the MCP extra alone."""
    named = re.sub(r"^webrouter(\[[^\]]*\])?(?=$|[ =@<>~!])", f"webrouter{DEFAULT_EXTRA}", build)
    return re.sub(r"\[all\]$", DEFAULT_EXTRA, named)


def wrong_release(run: Facts, default: Facts, config: AgentConfig) -> list[Difference]:
    """The router and release the server plans with, when the config names others: its answers would be refused at the
    gate, once they are paid for."""
    tool = config.web_tool()
    named = f"{tool.router} {tool.release}"
    if run["router.release"] == named:
        return []
    name = f"the run names {named}, but web_run plans with"
    return [Difference(name=name, run=run["router.release"], default=default["router.release"])]


def refuse_unnamed(report: ParityReport, rules_file: Path) -> None:
    """ServerDiffersFromDefault when a difference isn't in the run rules, naming every one."""
    if unnamed := [each for each in report.judged if each.reason is None]:
        raise ServerDiffersFromDefault(
            "nothing was asked: the server this run would test isn't the one a user gets.\n"
            + "\n".join(f"  {line}" for line in unnamed)
            + f"\nMake them the same, or name each in {rules_file} with its value and the reason"
        )


def judge_server(
    config: AgentConfig, run: Facts, default: Facts, rules: Sequence[Allowed], client: Facts
) -> list[Judged]:
    """``config``'s differences: its server's, and its ``client``'s, which a user's agent has none of."""
    release = [Judged(subject=config.name, difference=d, reason=None) for d in wrong_release(run, default, config)]
    return release + judged(config.name, differences({**run, **client}, default), rules)
