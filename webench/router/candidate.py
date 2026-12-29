"""The candidate folder's ``candidate.json``: what each built file is, what built it, and each one's sha256.

One entry per artifact, each written by its own build command. A command replaces only its own entry and keeps the
others whose file is still there unchanged (a changed one is refused, never re-recorded), so the commands can run in any
order into one folder. Every file is written whole (a temp file, then a rename) with the mode the umask gives a new
file, and candidate.json last. ``evaluations`` holds the sha256 of each evaluation of these files written into the
folder (``router_eval.json``); a build drops it, since it no longer describes the files.
"""

import fcntl
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from pydantic import Field

from webench.errors import CandidateFileChanged, UnreadableCandidate
from webench.hashing import file_sha256
from webench.models import Record

CANDIDATE_FILE = "candidate.json"
CANDIDATE_SCHEMA = 2
"""Build manifests retain the schema read by the released validator."""
EVALUATED_CANDIDATE_SCHEMA = 3
SUPPORTED_CANDIDATE_SCHEMAS = (1, CANDIDATE_SCHEMA, EVALUATED_CANDIDATE_SCHEMA)
"""The schema_versions this code reads."""


class MeasuredDays(Record):
    first_day: date
    last_day: date


class Artifact(Record):
    """One built file of the candidate."""

    fit_libraries: dict[str, str] = Field(default_factory=dict)
    scorer_version: str | None = None
    measured_rows: int | None = None
    carried: dict[str, int] = Field(default_factory=dict)
    carried_from_sha256: str | None = None
    carried_arms: tuple[str, ...] = ()
    """The arms whose rows were copied from the previous table, not measured."""
    carried_from_version: str | None = None
    """The WebRouter release whose table the carried rows came from; None for a table given only as a file."""
    measured_on: dict[str, MeasuredDays] = Field(default_factory=dict, exclude_if=lambda value: not value)
    """When each arm with new numbers was asked, for a table that keeps the numbers of its other arms."""
    file: str
    version: str
    trained_at: date
    inputs: dict[str, str]
    """Each input file's name and the sha256 of the bytes read."""
    datasets_manifest_sha256: str | None = None
    """The dataset manifest's sha256 for dataset-backed artifacts; None for board inputs."""
    release_sha256: str
    """The sha256 of the release.toml bytes it was built under."""
    training_settings_sha256: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """The parsed training section. Older builds only pin the full release."""
    web_router_version: str
    """The web_router whose features (and code) it was built with."""
    webench_commit: str | None
    """This repo's git commit, when it ran from webench's own git checkout."""
    webench_dirty: bool | None
    """Whether that checkout had changes the commit doesn't hold; None with no commit."""

    @property
    def libraries(self) -> dict[str, str]:
        """The version of every library it was built with."""
        return {**self.fit_libraries, "webrouter": self.web_router_version}


class Candidate(Record):
    schema_version: int = CANDIDATE_SCHEMA
    artifacts: dict[str, Artifact]
    files: dict[str, str]
    """Each artifact's file, by name, with its sha256."""
    evaluations: dict[str, str] = Field(default_factory=dict)
    """Each evaluation file of these artifacts, by name, with its sha256. Never built into WebRouter."""

    def to_bytes(self) -> bytes:
        exclude = None if self.evaluations else {"evaluations"}
        return (self.model_dump_json(indent=2, exclude=exclude) + "\n").encode()


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field in candidate manifest")
    return fields


def parse_candidate(data: bytes) -> Candidate:
    """Read the shared builder and validator contract, including the one-to-one artifact/digest map."""
    candidate = Candidate.model_validate(json.loads(data, object_pairs_hook=_unique_fields))
    if candidate.schema_version not in SUPPORTED_CANDIDATE_SCHEMAS:
        supported = ", ".join(map(str, SUPPORTED_CANDIDATE_SCHEMAS))
        raise ValueError(f"schema_version {candidate.schema_version}; this webench reads schema_version {supported}")
    names = [artifact.file for artifact in candidate.artifacts.values()]
    if len(names) != len(set(names)) or set(names) != candidate.files.keys():
        raise ValueError("each artifact file needs exactly one digest and owner")
    return candidate


def read_candidate(folder: Path) -> Candidate | None:
    """The folder's candidate.json, or None when it has none yet."""
    path = folder / CANDIDATE_FILE
    if not path.is_file():
        return None
    try:
        return parse_candidate(path.read_bytes())
    except ValueError as e:
        raise UnreadableCandidate(str(path), f"not a candidate.json ({e})") from e


@contextmanager
def candidate_lock(folder: Path) -> Iterator[None]:
    """Hold the folder's lock: one writer of a candidate folder at a time."""
    directory = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        yield
    finally:
        os.close(directory)


def _new_file_mode() -> int:
    """The mode ``open`` would give a new file: 0o666 less the process's umask (mkstemp's own is 0o600)."""
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def write_atomically(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` whole: a reader sees the old file or the new one, never part of one."""
    descriptor, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(data)
        os.chmod(temp, _new_file_mode())
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def write_recorded(folder: Path, name: str, data: bytes, index: bytes) -> None:
    """Write ``data`` as the folder's ``name``, then ``index`` as its candidate.json. When candidate.json can't be
    written, ``name`` is put back as it was, so candidate.json never records a sha256 its file doesn't have."""
    path = folder / name
    prior_data = path.read_bytes() if path.is_file() else None
    write_atomically(path, data)
    try:
        write_atomically(folder / CANDIDATE_FILE, index)
    except OSError:
        if prior_data is None:
            path.unlink()
        else:
            write_atomically(path, prior_data)
        raise


def _kept_artifacts(folder: Path, previous: Candidate | None, name: str) -> dict[str, Artifact]:
    """``previous``'s artifacts other than ``name`` whose file is still in the folder; CandidateFileChanged when one's
    file no longer has the sha256 recorded for it."""
    if previous is None:
        return {}
    kept = {}
    for key, entry in previous.artifacts.items():
        path = folder / entry.file
        if key == name or not path.is_file():
            continue
        if previous.files.get(entry.file) != file_sha256(path):
            raise CandidateFileChanged(str(path), key)
        # Pre-release builds also wrote a section hash under schema 2. Preserve the
        # original release digest while returning to the released build format.
        kept[key] = entry.model_copy(update={"training_settings_sha256": None})
    return kept


def write_candidate(
    *, folder: Path, previous: Candidate | None, name: str, artifact: Artifact, sha256: str, data: bytes | None = None
) -> Candidate:
    """Record ``artifact`` as ``name``, its file's bytes hashing to ``sha256``, in the folder's candidate.json, keeping
    ``previous``'s other artifacts whose file is still in the folder as it recorded them."""
    kept = _kept_artifacts(folder, previous, name)
    recorded = previous.files if previous else {}
    artifacts = dict(sorted({**kept, name: artifact}.items()))
    files = {entry.file: recorded[entry.file] for entry in kept.values()} | {artifact.file: sha256}
    candidate = Candidate(artifacts=artifacts, files=dict(sorted(files.items())))
    index = candidate.to_bytes()
    if data is None:
        write_atomically(folder / CANDIDATE_FILE, index)
        return candidate
    write_recorded(folder, artifact.file, data, index)
    return candidate
