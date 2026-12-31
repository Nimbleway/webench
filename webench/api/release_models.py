"""``webench release run``: what it is asked, and what it and its dry run give back."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from webench.api.release_record import ReleaseTarget
from webench.models import Record
from webench.validation.candidate_build import id_in_release
from webench.validation.commands import ValidatePlan
from webench.validation.stages import Stage

ReleaseVerdict = Literal["passed", "gate_failed", "incomplete", "unchanged"]
FINISHED = ("passed", "unchanged")
"""The results with nothing left to fix: exit code 0. ``gate_failed`` is as final, and exits 1."""


class ReleaseRunRequest(Record):
    datasets: str
    """The training dataset: a folder or ``s3://<bucket>/<prefix>`` with a manifest.toml."""
    datasets_manifest_sha256: str | None = None
    suite: str
    """The pilot's questions: a suite in data_sets/suites/, or a dataset location."""
    out: Path
    depth: bool = False
    """Build the depth model (stage2.json) too."""
    boards: tuple[str, ...] = ()
    """Judged boards; when given, the provider table (method_table.json) is built from them."""
    benchmark: Path | None = None
    """A finished ``webench release benchmark`` folder: its boards build the provider table, and its cost and result
    are kept in the run folder. Not with ``boards``."""
    baseline: str | None = None
    """The released WebRouter compared against; the newest on PyPI when unset."""
    models: list[str] | None = None
    release: Path | None = None
    """The release file; the repo's release.toml when unset."""
    max_usd: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    results: str | None = None
    cache: Path = Path(".cache")

    @property
    def targets(self) -> tuple[ReleaseTarget, ...]:
        depth: tuple[ReleaseTarget, ...] = ("stage2",) if self.depth else ()
        providers: tuple[ReleaseTarget, ...] = ("method_table",) if self.boards or self.benchmark else ()
        return ("tool_table", *depth, *providers)


class ReleaseResult(Record):
    """``release_result.json``."""

    schema_version: Literal[1] = 1
    result: ReleaseVerdict
    failures: list[str] = []
    """The gate's reasons."""
    notes: list[str] = Field(default=[], exclude_if=lambda notes: not notes)
    """The gate's notes, over every stage the result covers."""
    stopped: str | None = None
    failed: int = Field(default=0, exclude_if=lambda failed: not failed)
    """Final failures among the questions of the stage the result tells of: no command asks them again."""
    lost: int = 0
    not_asked: int = 0
    baseline: str
    candidate_release: str | None = None
    """The router release the candidate logs; None when it was unchanged, so never built into a WebRouter."""
    unchanged_candidate: str | None = Field(default=None, exclude_if=lambda candidate: candidate is None)
    """The id of an unchanged candidate, which no release names; None in a result from before it was recorded."""
    tables_release: str | None = Field(default=None, exclude_if=lambda release: release is None)
    """The ``webrouter-data-driven`` version the candidate was compared with; None when WebRouter ships its own tables,
    and in a result from before it was recorded."""
    replaced: list[str] = []
    kept: list[str] = []
    spent_usd: float = 0.0
    """What every stage the result covers spent on answers and judging, over every attempt."""
    budget_bound_usd: float = 0.0
    """The bound on it, before it ran."""
    stages: list[Stage] = []
    """The validation stages the result covers, in order: ``release run`` writes the pilot's, ``release report``
    every stage's. A release needs ``passed`` over all of them, full included."""

    @property
    def candidate_id(self) -> str | None:
        """The id of the candidate the result is about; None for an unchanged one from before it was recorded."""
        return self.unchanged_candidate if self.candidate_release is None else id_in_release(self.candidate_release)


class ReleaseRunOutcome(Record):
    out: Path
    result: ReleaseResult

    @property
    def exit_code(self) -> Literal[0, 1]:
        return 0 if self.result.result in FINISHED else 1


class ReleaseRunPlan(Record):
    out: Path
    baseline: str
    pilot: ValidatePlan | None
    """What the pilot would ask and cost; None when the candidate is unchanged, so there is none."""
    later: list[ValidatePlan] = []
    """What half and then full would ask and cost, each planned as if run now, so each counts the questions the
    stages before it will have answered; empty when the candidate is unchanged."""
