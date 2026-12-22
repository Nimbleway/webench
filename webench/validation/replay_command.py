"""``webench validate replay``: the free stage, start to finish.

Set up the two builds as the paid stages do (``setup.sides_of``), read the logged web calls from ``--calls`` (a
validation folder, local or ``s3://``), plan every call with each build in its own environment (``replay_planner``),
and write ``replay.json`` under ``runs/validation/replay/``. Nothing is asked, judged or paid for.
"""

from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field

from webench.errors import NoLoggedCalls
from webench.hashing import sha256_hex
from webench.models import Record
from webench.storage import fetch_folder
from webench.store import RunFolder, atomic_write, folder_name
from webench.validation.candidate_build import BuildPorts
from webench.validation.config import SideBuild
from webench.validation.environments import CandidateInstall
from webench.validation.replay import Planner, ReplayReport, logged_calls, replay
from webench.validation.replay_planner import ProcessPlanner, planner_command, planner_env
from webench.validation.setup import RUNS, CandidateInputs, check_inputs, sides_of

Env = Mapping[str, str]
REPLAYS = RUNS / "replay"
REPORT = "replay.json"
SRC = Path(__file__).resolve().parents[2]  # this repo's root, where the worker package is


class ReplayRequest(CandidateInputs):
    calls: str  # a validation folder whose answers' web calls are replayed: a folder or s3://
    models: list[str] | None = None  # only these models' answers; all of them if unset
    name: str | None = None
    min_tool_agreement: float | None = Field(default=None, ge=0, le=1)  # unset, replay never gates


class ReplayOutcome(Record):
    report_path: Path
    report: ReplayReport

    @property
    def exit_code(self) -> Literal[0, 1]:
        return 0 if self.report.passed else 1


StartPlanner = Callable[[SideBuild, CandidateInstall | None, Env, Path], Planner]
"""``(side's build, the candidate's install or None for a release, env, log file) -> a started planner``."""


def process_planner(side: SideBuild, install: CandidateInstall | None, env: Env, log: Path) -> Planner:
    """The production planner: ``replay_worker`` under ``uv run`` with the side's build, keys taken out."""
    command = planner_command(side, install)
    return ProcessPlanner(command, env=planner_env(env, src=SRC), webrouter=side.webrouter, log=log).start()


@dataclass(frozen=True)
class ReplayRuntime:
    builds: BuildPorts
    planner: StartPlanner = process_planner


def _calls_name(calls: str) -> str:
    return calls.rstrip("/").rsplit("/", 1)[-1] or "calls"


def replay_stage(root: Path, request: ReplayRequest, env: Env, runtime: ReplayRuntime) -> ReplayOutcome:
    """Plan every logged web call of ``request.calls`` with both builds and write the report. NoLoggedCalls when the
    folder's answers made no web call."""
    check_inputs(request)
    sides = sides_of(request, runtime.builds)
    with fetch_folder(request.calls, cache=request.cache / "calls", store=runtime.builds.store) as local:
        calls = logged_calls(RunFolder(local), models=request.models)
    if not calls:
        raise NoLoggedCalls(f"{request.calls}: its answers logged no web call, so there is nothing to replay")
    # Everything that decides the report, so another folder of the same name or another --models has its own.
    replayed = [request.calls, sides.base.webrouter, sides.candidate.webrouter, *sorted(request.models or [])]
    out = (
        root / REPLAYS / folder_name(_calls_name(request.calls), sha256_hex("\n".join(replayed).encode()), request.name)
    )
    logs = out / "logs" / uuid4().hex
    with (
        closing(runtime.planner(sides.base, None, env, logs / "base.log")) as base,
        closing(runtime.planner(sides.candidate, sides.install, env, logs / "candidate.log")) as candidate,
    ):
        report = replay(calls, base, candidate, min_tool_agreement=request.min_tool_agreement)
    report = report.model_copy(update={"logs": str(logs.relative_to(out))})
    out.mkdir(parents=True, exist_ok=True)
    atomic_write(out / REPORT, (report.model_dump_json(indent=2) + "\n").encode("utf-8"))
    return ReplayOutcome(report_path=out / REPORT, report=report)
