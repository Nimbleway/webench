"""check.json: health, gates, the effort check and question quality for one run, with the thresholds used."""

from datetime import datetime
from typing import Literal

from webench.check.data import CheckData
from webench.check.effort import EffortCheck, LadderOrder, effort_checks, ladder_orders
from webench.check.gates import GateResult, question_gates, run_gates
from webench.check.health import ConfigHealth, config_health
from webench.check.quality import ToolQuality, tool_quality
from webench.check.thresholds import CheckThresholds
from webench.models import Record, Split
from webench.rules import select_prompts
from webench.store import RunFolder, atomic_write
from webench.store.locks import directory_lock

CHECK_JSON = "check.json"
CHECK_MD = "CHECK.md"


class CheckReport(Record):
    schema_version: Literal[1] = 1
    run_hash: str
    scorer_version: str | None
    split: Split | None  # None: every prompt in the run
    stage: str | None
    thresholds: CheckThresholds
    in_progress: bool  # a run holds the folder's lock, or some call is still pending
    running: bool  # a run holds the folder's lock
    pending: int
    # calls with no response at all: a run still going (a call in flight leaves no record), or one cut by --limit
    not_asked: int
    passed: bool
    gates: list[GateResult]
    health: list[ConfigHealth]
    effort: list[EffortCheck]
    ladders: list[LadderOrder]
    quality: list[ToolQuality]
    seed: int
    created_at: datetime


def check_of(
    data: CheckData,
    thresholds: CheckThresholds,
    *,
    created_at: datetime,
    split: Split | None = None,
    stage: str | None = None,
    seed: int = 0,
) -> CheckReport:
    """The check of a run's data: every vendor config by name, every gate in ``gates.GATES``, and the question gates
    whose limit is set."""
    prompts = select_prompts(data.prompts, split=split)
    configs = data.manifest.vendor_configs
    by_hash = {config_hash: config_health(data, prompts, config_hash) for config_hash in configs}
    health = sorted(by_hash.values(), key=lambda row: (row.vendor_config, row.vendor_config_hash))
    pending = sum(row.pending for row in health)
    tools = sorted({entry.tool for entry in configs.values()})
    quality = [tool_quality(data, prompts, tool, seed=seed) for tool in tools]
    asked = {prompt.vertical for prompt in prompts}
    gates = run_gates(health, thresholds) + question_gates([q for q in quality if q.tool in asked], thresholds)
    return CheckReport(
        run_hash=data.manifest.run_hash,
        scorer_version=data.scorer_version,
        split=split,
        stage=stage,
        thresholds=thresholds,
        in_progress=data.running or pending > 0,
        running=data.running,
        pending=pending,
        not_asked=sum(row.not_asked for row in health),
        passed=all(gate.passed for gate in gates),
        gates=gates,
        health=health,
        effort=effort_checks(data, prompts, thresholds),
        ladders=ladder_orders(data, by_hash),
        quality=quality,
        seed=seed,
        created_at=created_at,
    )


def write_check(folder: RunFolder, report: CheckReport, markdown: str) -> None:
    """Publish both reports under one writer lock, replacing each file atomically."""
    folder.root.mkdir(parents=True, exist_ok=True)
    with directory_lock(folder.root):
        atomic_write(folder.root / CHECK_JSON, (report.model_dump_json(indent=2) + "\n").encode("utf-8"))
        atomic_write(folder.root / CHECK_MD, markdown.encode("utf-8"))
