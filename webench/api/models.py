"""What the CLI sends the API and what it gets back: pydantic models only, so the CLI formats them."""

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import Field

from webench.dry_run.report import EstimateSource
from webench.models import Record, Split, Tool, Vertical

Env = Mapping[str, str]
"""The merged environment the CLI passes in (process env over ~/.config/webrouter/*.env and the repo's .env)."""

ExitCode = Literal[0, 1, 2]
"""0: everything asked was done. 1: it ran, but left work undone. 2: nothing ran (usage or setup error)."""


class RunRequest(Record):
    tool: Vertical
    suite: str | None = None
    vendor_configs: list[str] | None = None
    limit: int = 0
    ids: Path | None = None
    labels: list[str] | None = None
    tier_hint: bool = False
    split: Split = "test"
    name: str | None = None
    run: Path | None = None
    retry_failed: bool = False
    max_usd: float | None = None
    runs: Path | None = None  # where a new run's folder goes; runs/v3/ when unset


class StatusCounts(Record):
    """Vendor calls by final status."""

    ok: int = 0
    vendor_error: int = 0
    our_error: int = 0
    pending: int = 0


class VendorConfigPlan(Record):
    vendor_config: str
    calls: int
    estimated_cost_usd: float | None
    estimated_seconds: float | None
    estimated_cost_source: EstimateSource = "none"  # past runs, else the config's price_usd, else WebRouter's


class Plan(Record):
    run_dir: Path
    rows: list[VendorConfigPlan]
    already_done: StatusCounts
    answer_writer: str | None = None  # "{vendor}/{model}", for search
    answer_writer_calls: int = 0
    answer_writer_estimated_cost_usd: float | None = None
    answer_writer_estimated_cost_source: EstimateSource = "none"  # past runs, else litellm's token prices
    named_folder: str | None = None  # as RunOutcome's
    total_estimated_cost_usd: float | None = None  # the known estimates' sum: a lower bound when any is unknown


class VendorConfigOutcome(Record):
    vendor_config: str
    counts: StatusCounts
    cost_usd: float | None
    first_our_error: str | None = None  # where and why its first ``our_error`` call failed, redacted


class RunOutcome(Record):
    run_dir: Path
    counts: StatusCounts
    rows: list[VendorConfigOutcome]
    cost_usd: float | None
    not_run: int = 0  # vendor calls asked for that left no record: the run was cancelled, or their vendor paused
    stopped: str | None = None  # why no new vendor call started: the spend cap was reached
    spent_usd: float = 0  # this call's known spend (vendor and answer writer); an earlier one's isn't in it
    needs_retry_failed: int = 0  # the our_error calls a resume asks again only with ``--retry-failed``
    first_blank_error: str | None = None  # why the first of those failed, redacted
    # the new folder ``--name`` asked for, when ``run_dir`` is an earlier one of the same questions, resumed instead
    named_folder: str | None = None


JudgePassName = Literal["first", "repeat"]
"""The run's own judge pass, or the repeat pass on a sample of its scored answers (``scoring.repeat``)."""


class JudgeWithout(Record):
    """Judging the run without the evidence vendor that refused, or any other with no key: a verdict file of its own,
    so the answers already scored are judged again."""

    exclude_evidence: list[str]  # what ``--exclude-evidence`` takes: those vendors and the ones already left out
    answers: int  # how many it would judge
    scored_again: int = 0  # of those, how many already have a score from the policy that was refused
    no_neutral: int = 0  # answers it can't judge: written by the only evidence vendor left
    other_scorer_versions: list[str] = Field(default_factory=list)  # with verdicts here too, so a board must name one


class JudgeOutcome(Record):
    run_dir: Path
    scorer_version: str
    scored: int
    unscored: int
    first_error: str | None = None
    judge_pass: JudgePassName = "first"
    spent_usd: float = 0  # this call's known judge spend; an earlier one's isn't in it
    # when an evidence vendor has no key, or refused its key or account; None when leaving it out wouldn't help
    without_refused: JudgeWithout | None = None


class JudgePlan(Record):
    """What ``judge`` would do, with no call: the answers it would judge in that pass and their estimated cost
    (None when unknown)."""

    run_dir: Path
    scorer_version: str
    judge_pass: JudgePassName
    calls: int
    estimated_cost_usd: float | None
    estimated_cost_source: str


class CheckOutcome(Record):
    """What a ``judge-check`` did: its report files (none before anything is judged), the asks or verdicts it has and
    still lacks, why it stopped early, and what its model calls cost (judge spend is in the verdicts)."""

    check: str
    run_dir: Path
    report_json: Path | None = None
    report_md: Path | None = None
    done: int
    not_done: int
    stopped: str | None = None
    first_error: str | None = None
    cost_usd: float = 0.0


class CheckPlan(Record):
    """What a ``judge-check`` would do, with no call: its model calls and judge calls and their estimated cost (None
    when unknown)."""

    check: str
    run_dir: Path
    model_calls: int = 0
    model_cost_usd: float | None = 0.0
    model_cost_source: str = ""
    judge_calls: int = 0
    judge_cost_usd: float | None = 0.0
    judge_cost_source: str = ""


class BoardOutcome(Record):
    run_dir: Path
    scorer_version: str | None
    board_json: Path
    summary_md: Path
    # board-<label>.json and summary-<label>.md, per label asked for
    label_files: list[Path] = Field(default_factory=list)
    judge_noise: Path | None = None  # judge_noise.json, when the run has a repeat judge pass


CheckName = Literal[
    "vendor keys",
    "live keys",
    "answer writer",
    "judge",
    "judge keys",
    "suite",
    "run folder",
    "cli",
    "model key",
    "server key",
    "budgets",
]
"""``run``'s dry-run checks, then ``agent --harness``'s."""


class Check(Record):
    """One dry-run check line: ``ok`` or ``NO``."""

    name: CheckName
    ok: bool
    detail: str


class SuiteInfo(Record):
    name: str
    tools: list[Tool]
    rows_by_split: dict[Split, int]
    sha256_ok: bool
