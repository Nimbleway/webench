"""``release_run.json``: what a release run's folder was started with, and whether a folder can be started or continued.

Files are compared by their sha256, not their path. The spend cap, ``--results`` and ``--cache`` aren't recorded: they
may change between attempts.
"""

from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import Field

from webench.errors import NotARunFolder, ReleaseInputsChanged
from webench.models import Record
from webench.store import read_json_record
from webench.store.files import why_not_creatable
from webench.validation.manifest import is_leftover

RECORD_FILE = "release_run.json"
ReleaseTarget = Literal["tool_table", "stage2", "method_table"]


class ReleaseInputs(Record):
    """What was asked for, and the sha256 of every file it was read from."""

    targets: tuple[ReleaseTarget, ...]
    """The router files built."""
    models: tuple[str, ...]
    datasets_manifest: str
    release_file: str
    suite: tuple[str, ...]
    """The question files in the order they are asked, then the suite's ids file if it has one."""
    agent_configs: str
    boards: tuple[str, ...]
    vendor_configs: str | None
    """Read only with boards."""
    libraries: dict[str, str]
    """The versions of the packages the files are trained with: the score retrains them, so it needs the same ones."""
    depth_model: str | None = Field(default=None, exclude_if=lambda sha256: sha256 is None)
    """The sha256 of the stage2.json given; None when the run trains it, or has none."""


class ReleaseRecord(Record):
    schema_version: Literal[1] = 1
    trained_at: date
    """The training date of the files the run trains, the tool table and the depth model: a later day's would make
    another candidate. A depth model given with ``--depth-model`` keeps its own date, in ``candidate.json``, and the
    provider table is dated by its boards."""
    baseline: str
    inputs: ReleaseInputs


def accepted_record(out: Path, inputs: ReleaseInputs, baseline: str | None) -> ReleaseRecord | None:
    """The folder's record; None for a new or empty folder. NotARunFolder when it can't be a release run's,
    ReleaseInputsChanged when ``inputs``, or a ``baseline`` given, isn't what it records."""
    if (reason := why_not_creatable(out)) is not None:
        raise NotARunFolder(f"--out {out}: {reason}; give a new or empty folder")
    if (record := read_json_record(out / RECORD_FILE, ReleaseRecord)) is None:
        # A run stopped before its record was written leaves its locks and a temp file of the record.
        if out.is_dir() and any(
            entry.name != "locks" and not entry.name.startswith(f".{RECORD_FILE}.") and not is_leftover(entry.name)
            for entry in out.iterdir()
        ):
            raise NotARunFolder(f"--out {out} holds files but no {RECORD_FILE}: give a new or empty folder")
        return None
    changed = [name for name in ReleaseInputs.model_fields if getattr(inputs, name) != getattr(record.inputs, name)]
    if baseline is not None and baseline != record.baseline:
        changed.append("baseline")
    if changed:
        raise ReleaseInputsChanged(str(out / RECORD_FILE), changed)
    return record
