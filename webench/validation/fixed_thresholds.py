"""The gate's thresholds, fixed for a candidate by its first run past the pilot: a limit moved after a result is known
could turn a failed release into a passed one."""

from datetime import datetime
from pathlib import Path
from typing import Literal

from webench.errors import GateThresholdsChanged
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


class FixedThresholdsFile(Record):
    """``fixed_thresholds.json`` in a validation folder: an entry per candidate that ran past the pilot there."""

    schema_version: Literal[1] = 1
    candidates: tuple[FixedThresholds, ...] = ()


def _changed(fixed: Thresholds, asked: Thresholds) -> list[str]:
    """Each threshold that differs, with its value in both."""
    changed = []
    for name in Thresholds.model_fields:
        then, now = ("not set" if value is None else value for value in (getattr(fixed, name), getattr(asked, name)))
        if then != now:
            changed.append(f"{name} was {then}, now {now}")
    return changed


def fixed_for(root: Path, candidate: str, asked: Thresholds) -> FixedThresholds | None:
    """What the validation folder at ``root`` fixed for ``candidate``; None before its first run past the pilot.
    GateThresholdsChanged when ``asked`` differs from it. A file that can't be read stops the run (CorruptRecord, or
    UnknownSchemaVersion for a version this code doesn't know): what it fixed is unknown."""
    path = root / FIXED_FILE
    stored = read_json_record(path, FixedThresholdsFile) or FixedThresholdsFile()
    fixed = next((entry for entry in stored.candidates if entry.candidate == candidate), None)
    if fixed is not None and (changed := _changed(fixed.thresholds, asked)):
        raise GateThresholdsChanged(str(path), candidate, fixed.stage, changed)
    return fixed


def fix_thresholds(folder: RunFolder, candidate: str, stage: Stage, thresholds: Thresholds, clock: Clock) -> None:
    """Hold ``candidate`` to ``thresholds`` from now on, unless an earlier run already did. Takes the lock a run asks
    under, so one refused because another is asking (LockHeld) fixes nothing."""
    path = folder.root / FIXED_FILE
    with FileLock(folder.responses, owner=RUN_OWNER, clock=clock):
        if fixed_for(folder.root, candidate, thresholds) is not None:
            return
        entry = FixedThresholds(candidate=candidate, stage=stage, fixed_at=clock.now(), thresholds=thresholds)
        stored = read_json_record(path, FixedThresholdsFile) or FixedThresholdsFile()
        written = FixedThresholdsFile(candidates=(*stored.candidates, entry))
        atomic_write(path, (written.model_dump_json(indent=2) + "\n").encode("utf-8"))
