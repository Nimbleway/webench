"""The gate's thresholds and the agent configs, fixed for a candidate by its first run past the pilot: a limit moved, or
a model left out, after a result is known could turn a failed release into a passed one."""

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import Field

from webench.errors import CheckedModelsChanged, GateThresholdsChanged
from webench.models import Record
from webench.ports import Clock
from webench.store import RUN_OWNER, FileLock, RunFolder, atomic_write, read_json_record
from webench.validation.stages import Stage
from webench.validation.thresholds import Thresholds

FIXED_FILE = "fixed_thresholds.json"


class FixedThresholds(Record):
    """What one candidate is held to at half and full, and the run that fixed it."""

    candidate: str
    """The candidate side's build, as its agent config names it."""
    stage: Stage
    """The stage whose run fixed them."""
    fixed_at: datetime
    thresholds: Thresholds
    agent_configs: dict[str, str] = Field(min_length=1)
    """Every agent config that run was set up with, by name: its hash."""


class FixedThresholdsFile(Record):
    """``fixed_thresholds.json`` in a validation folder: an entry per candidate that ran past the pilot there."""

    schema_version: Literal[1] = 1
    candidates: tuple[FixedThresholds, ...] = Field(min_length=1)


def _changed(fixed: Thresholds, asked: Thresholds) -> list[str]:
    """Each threshold that differs, with its value in both."""
    changed = []
    for name in Thresholds.model_fields:
        then, now = ("not set" if value is None else value for value in (getattr(fixed, name), getattr(asked, name)))
        if then != now:
            changed.append(f"{name} was {then}, now {now}")
    return changed


def _changed_configs(fixed: Mapping[str, str], asked: Mapping[str, str]) -> list[str]:
    """The names of the agent configs that differ, by what happened to them."""
    changed = {
        "left out": [name for name in fixed if name not in asked],
        "added": [name for name in asked if name not in fixed],
        "changed": [name for name in fixed if name in asked and asked[name] != fixed[name]],
    }
    return [f"{what}: {', '.join(names)}" for what, names in changed.items() if names]


def fixed_for(
    root: Path, candidate: str, thresholds: Thresholds, agent_configs: Mapping[str, str]
) -> FixedThresholds | None:
    """What the validation folder at ``root`` fixed for ``candidate``; None before its first run past the pilot.
    GateThresholdsChanged when ``thresholds`` differ from it, CheckedModelsChanged when ``agent_configs`` (each one's
    hash, by name) do. A file that can't be read stops the run (CorruptRecord, or UnknownSchemaVersion for a version
    this code doesn't know): what it fixed is unknown."""
    path = root / FIXED_FILE
    stored = read_json_record(path, FixedThresholdsFile)
    fixed = next((entry for entry in stored.candidates if entry.candidate == candidate), None) if stored else None
    if fixed is None:
        return None
    if changed := _changed(fixed.thresholds, thresholds):
        raise GateThresholdsChanged(str(path), candidate, fixed.stage, changed)
    if changed := _changed_configs(fixed.agent_configs, agent_configs):
        raise CheckedModelsChanged(str(path), candidate, fixed.stage, changed)
    return fixed


def fix_thresholds(
    folder: RunFolder,
    candidate: str,
    stage: Stage,
    thresholds: Thresholds,
    agent_configs: Mapping[str, str],
    clock: Clock,
) -> None:
    """Hold ``candidate`` to ``thresholds`` and ``agent_configs`` from now on, unless an earlier run already did.
    Takes the lock a run asks under, so nothing is fixed while another run holds it (LockHeld). It is free again
    before this run takes it to ask: a run refused only then has fixed them."""
    path = folder.root / FIXED_FILE
    with FileLock(folder.responses, owner=RUN_OWNER, clock=clock):
        if fixed_for(folder.root, candidate, thresholds, agent_configs) is not None:
            return
        entry = FixedThresholds(
            candidate=candidate,
            stage=stage,
            fixed_at=clock.now(),
            thresholds=thresholds,
            agent_configs=dict(agent_configs),
        )
        stored = read_json_record(path, FixedThresholdsFile)
        written = FixedThresholdsFile(candidates=(*(stored.candidates if stored else ()), entry))
        atomic_write(path, (written.model_dump_json(indent=2) + "\n").encode("utf-8"))
