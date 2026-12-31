"""Building the candidate WebRouter from a candidate folder (what ``webench router build`` wrote) and a released
WebRouter's source, before any question is asked.

1. The candidate folder is read (a local folder, or an ``s3://`` upload by its index), and every file checked against
   the sha256 its ``candidate.json`` records.
2. The baseline's source is the PyPI sdist of the package that ships that release's tables, checked against the
   sha256 PyPI publishes (``BaselineSource``): WebRouter's own up to 0.19, else the ``webrouter-data-driven``
   version the release pins.
3. Each candidate file replaces the baseline's file of the same name in a copy of that source. A file the baseline's
   manifest doesn't name is refused: that WebRouter couldn't read it. A file the candidate lacks is kept.
4. ``manifest.json`` is rewritten: each replaced file's entry gets the new sha256 (and what the entry records from the
   file, re-read from it, as WebRouter's importer does), and the release gets its own name,
   ``<baseline release>+<candidate id>``, which every call it routes logs.
5. A wheel is built from that tree (``WheelBuilder``) into the cache, with ``build.json`` beside it; the same
   candidate on the same baseline and the same version of its tables reuses it.
6. The wheel is smoke-checked: installed alone, it loads its router and reports the candidate's release.

WebRouter checks each data file's sha256 when its router is built, which is why the manifest is rewritten rather
than the files copied in alone.
"""

import fcntl
import json
import re
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol

from pydantic import ValidationError

from webench.errors import (
    BaselineCannotRead,
    BaselineUnavailable,
    CandidateBuildFailed,
    CandidateFolderUnusable,
    IdenticalCandidate,
)
from webench.hashing import canonical_json, file_sha256, sha256_hex
from webench.models import Record
from webench.router.candidate import CANDIDATE_FILE, Candidate, parse_candidate, write_atomically
from webench.storage.folder import fetch_folder
from webench.storage.objects import ObjectStore

DATA_DIR = Path("src", "web_router", "data", "data_driven")  # where a WebRouter source up to 0.19 keeps its release
Package = Literal["webrouter", "webrouter-data-driven"]
WEBROUTER_PACKAGE: Final[Package] = "webrouter"
TABLES_PACKAGE: Final[Package] = "webrouter-data-driven"  # the package that ships a later release's tables
TABLES_DATA_DIR = Path("src", "webrouter_data_driven", "data")
DATA_DIRS = MappingProxyType({WEBROUTER_PACKAGE: DATA_DIR, TABLES_PACKAGE: TABLES_DATA_DIR})
MANIFEST = "manifest.json"
RELEASE_VERSION = re.compile(r"[0-9][0-9A-Za-z.+!-]*")  # one released version, as 0.18.0
BUILD_FILE = "build.json"
CANDIDATE_ID_CHARS = 12
BUILT = "built:"  # an agent config's ``webrouter`` for a candidate built here: "built:<baseline>+<candidate id>"
_FROM_FILE = ("file", "sha256")  # an entry's keys that aren't re-read from the file itself


class Baseline(Record):
    """The source of a released WebRouter's tables, unpacked: ``tree`` is the sdist of ``package``, WebRouter's own
    (``src/web_router``) or ``webrouter-data-driven``'s (``src/webrouter_data_driven``)."""

    version: str  # the WebRouter release
    sdist_sha256: str
    tree: Path
    package: Package
    sdist_version: str  # ``version`` for WebRouter's own sdist; the pinned version for webrouter-data-driven's

    @property
    def data(self) -> Path:
        return self.tree / self.data_dir

    @property
    def data_dir(self) -> Path:
        return DATA_DIRS[self.package]

    def manifest(self) -> dict[str, Any]:
        """The release's ``manifest.json``; BaselineUnavailable when the sdist has none to read."""
        try:
            manifest = json.loads((self.data / MANIFEST).read_bytes())
        except (OSError, ValueError) as error:
            raise BaselineUnavailable(f"{self.sdist_label}'s sdist has no readable {MANIFEST}") from error
        if not isinstance(manifest, dict) or not isinstance(manifest.get("version"), str):
            raise BaselineUnavailable(f"{self.sdist_label}'s {MANIFEST} names no release version")
        return manifest

    @property
    def sdist_label(self) -> str:
        """The sdist ``tree`` came from, as an error names it."""
        return f"{self.package} {self.sdist_version}"

    @property
    def release(self) -> str:
        """The router release this baseline logs on every call."""
        return str(self.manifest()["version"])

    @property
    def tables_release(self) -> str | None:
        """The ``webrouter-data-driven`` version that ships its tables: the same WebRouter can resolve to a newer one
        later. None when WebRouter ships its own."""
        return self.sdist_version if self.package == TABLES_PACKAGE else None


class BaselineSource(Protocol):
    """Where a released WebRouter's table source comes from (PyPI in production)."""

    def latest(self) -> str:
        """The newest release's version."""
        ...

    def fetch(self, version: str, cache: Path) -> Baseline:
        """The sdist that ships that release's tables, checked against its published sha256 and unpacked under
        ``cache``."""
        ...


@dataclass(frozen=True)
class FetchedBaseline:
    """A ``BaselineSource`` of the one ``baseline`` already fetched, for a command whose steps must all be about the
    same release of its tables: PyPI can publish a newer one between two of them."""

    baseline: Baseline

    def latest(self) -> str:
        return self.baseline.version

    def fetch(self, version: str, cache: Path) -> Baseline:
        return self.baseline


class WheelBuilder(Protocol):
    def build(self, tree: Path, out: Path) -> Path:
        """Build a wheel of the source ``tree`` into ``out``; its path."""
        ...

    def release_of(self, wheel: Path, package: Package) -> str:
        """Install ``wheel``, a build of ``package``, alone in a throwaway environment, load its data-driven tables,
        and return the release it reports. CandidateBuildFailed when it can't."""
        ...


@dataclass(frozen=True)
class BuildPorts:
    baseline: BaselineSource
    wheels: WheelBuilder
    store: ObjectStore | None = None  # for an s3:// candidate; S3 itself when None


class FileChange(Record):
    old_sha256: str
    new_sha256: str


class CandidateBuild(Record):
    """``build.json``: what the candidate WebRouter was built from and what changed in it."""

    schema_version: Literal[1] = 1
    candidate_id: str
    baseline_version: str
    sdist_sha256: str
    sdist_package: Package = WEBROUTER_PACKAGE
    sdist_version: str | None = None  # None in a build.json written before it was recorded
    base_release: str
    candidate_release: str
    replaced: dict[str, FileChange]  # every candidate file, by name: the baseline's sha256 and the candidate's
    kept: list[str]  # the baseline's files the candidate doesn't have, kept as they shipped
    identical: bool  # every candidate file is the baseline's own: an A/A check
    features_web_router: dict[str, str]  # each candidate artifact's web_router version, whose features built it
    wheel: str
    wheel_sha256: str


@dataclass(frozen=True)
class BuiltCandidate:
    build: CandidateBuild
    wheel: Path
    files: Mapping[str, bytes]  # the checked snapshot used for the build and its published evidence

    @property
    def webrouter(self) -> str:
        """The agent config's ``webrouter``: which baseline, and which candidate files over it."""
        return f"{BUILT}{self.build.baseline_version}+{self.build.candidate_id}"


def checked_candidate(folder: Path) -> tuple[Candidate, Mapping[str, bytes]]:
    """The candidate and a snapshot of the exact bytes checked, retained through build and publication."""
    try:
        manifest = (folder / CANDIDATE_FILE).read_bytes()
        candidate = parse_candidate(manifest)
    except (OSError, ValidationError) as error:
        raise CandidateFolderUnusable(str(folder), f"no {CANDIDATE_FILE} that can be read") from error
    except ValueError as error:
        raise CandidateFolderUnusable(str(folder / CANDIDATE_FILE), str(error)) from error
    files = {CANDIDATE_FILE: manifest}
    for name, sha256 in candidate.files.items():
        if Path(name).name != name or name in (".", "..", CANDIDATE_FILE):
            raise CandidateFolderUnusable(str(folder / CANDIDATE_FILE), f"{name!r} isn't an artifact file name")
        path = folder / name
        try:
            data = path.read_bytes()
        except OSError as error:
            raise CandidateFolderUnusable(str(path), "missing or unreadable artifact") from error
        if sha256_hex(data) != sha256:
            raise CandidateFolderUnusable(str(path), f"not the file {CANDIDATE_FILE} records")
        files[name] = data
    return candidate, MappingProxyType(files)


def _entries(manifest: dict[str, Any]) -> dict[str, str]:
    """Each data file the manifest names, by file name, with its entry's key."""
    return {entry["file"]: key for key, entry in manifest.items() if isinstance(entry, dict) and "file" in entry}


def check_baseline_reads(baseline: Baseline, names: Iterable[str]) -> None:
    """BaselineCannotRead for a file of ``names`` the baseline's manifest doesn't name."""
    if unread := sorted(set(names) - set(_entries(baseline.manifest()))):
        raise BaselineCannotRead(unread[0], baseline.version)


def _entry(entry: dict[str, Any], data: bytes) -> dict[str, Any]:
    """A manifest entry for a replaced file: its sha256, and what else the entry records re-read from the file
    (``requests`` is the table's total, the rest the file's own keys)."""
    parsed = json.loads(data)
    updated = {**entry, "sha256": sha256_hex(data)}
    for key in entry:
        if key == "requests" and "tables" in parsed:
            updated[key] = parsed["tables"][0][""][-1]
        elif (
            entry["file"] == "stage2.json"
            and key in ("features", "terms")
            and isinstance(parsed.get(key), (list, dict))
        ):
            updated[key] = len(parsed[key])
        elif key not in _FROM_FILE and key in parsed:
            updated[key] = parsed[key]
    return updated


def rewritten_manifest(manifest: dict[str, Any], files: dict[str, bytes], release: str) -> bytes:
    """``manifest`` with each of ``files``' entries naming its new bytes, and ``release`` as its version."""
    names = _entries(manifest)
    updated = {**manifest, "version": release}
    for name, data in files.items():
        updated[names[name]] = _entry(manifest[names[name]], data)
    return (json.dumps(updated, indent=2) + "\n").encode()


def candidate_id(baseline_version: str, files: dict[str, str]) -> str:
    """The first hex of the sha256 over the baseline version and each candidate file's sha256."""
    body = {"baseline": baseline_version, "files": dict(sorted(files.items()))}
    return sha256_hex(canonical_json(body))[:CANDIDATE_ID_CHARS]


def id_in_release(release: str) -> str:
    """The candidate id in a ``release`` that ``build_candidate`` named; no id for a checkout's own release."""
    return release.rpartition("+")[2]


def _reused(out: Path) -> tuple[CandidateBuild, Path] | None:
    """The build already in ``out``, when its wheel is still the one build.json records."""
    try:
        build = CandidateBuild.model_validate_json((out / BUILD_FILE).read_bytes())
    except (OSError, ValueError):
        return None
    wheel = out / build.wheel
    return (build, wheel) if wheel.is_file() and file_sha256(wheel) == build.wheel_sha256 else None


def _build_wheel(baseline: Baseline, files: dict[str, bytes], release: str, out: Path, wheels: WheelBuilder) -> Path:
    """The candidate's tree (the baseline's, with ``files`` and the new manifest) built into a wheel in ``out``."""
    tree = out / "tree"
    shutil.copytree(baseline.tree, tree)
    for name, data in files.items():
        (tree / baseline.data_dir / name).write_bytes(data)
    (tree / baseline.data_dir / MANIFEST).write_bytes(rewritten_manifest(baseline.manifest(), files, release))
    wheel = wheels.build(tree, out)
    if (reported := wheels.release_of(wheel, baseline.package)) != release:
        raise CandidateBuildFailed(f"the built WebRouter reports release {reported!r}, not {release!r}")
    return wheel


def build_candidate(
    candidate_uri: str, baseline: Baseline, *, cache: Path, allow_identical: bool, ports: BuildPorts
) -> BuiltCandidate:
    """The candidate WebRouter: ``candidate_uri``'s files over ``baseline``, built into a wheel under ``cache`` and
    smoke-checked; the same build when it is already there."""
    with fetch_folder(candidate_uri, cache=cache / "candidate-folders", store=ports.store) as folder:
        candidate, snapshot = checked_candidate(folder)
    check_baseline_reads(baseline, candidate.files)
    shipped = _entries(baseline.manifest())
    old = {name: file_sha256(baseline.data / name) for name in candidate.files}
    identical = all(old[name] == sha256 for name, sha256 in candidate.files.items())
    if identical and not allow_identical:
        raise IdenticalCandidate(baseline.version)
    new_id = candidate_id(baseline.version, candidate.files)
    # The same files over the tables of another sdist are another build under the same id.
    out = cache / "candidates" / f"{new_id}-{baseline.sdist_version}"
    features = {key: artifact.web_router_version for key, artifact in candidate.artifacts.items()}
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (reused := _reused(out)) is not None:
            build, wheel = reused
            if build.features_web_router != features:
                build = build.model_copy(update={"features_web_router": features})
                write_atomically(out / BUILD_FILE, (build.model_dump_json(indent=2) + "\n").encode())
            return BuiltCandidate(build=build, wheel=wheel, files=snapshot)
        release = f"{baseline.release}+{new_id}"
        data = {name: snapshot[name] for name in candidate.files}
        with TemporaryDirectory(prefix=".build-", dir=out) as temp:
            staged = _build_wheel(baseline, data, release, Path(temp), ports.wheels)
            wheel = staged.replace(out / staged.name)
        build = CandidateBuild(
            candidate_id=new_id,
            baseline_version=baseline.version,
            sdist_sha256=baseline.sdist_sha256,
            sdist_package=baseline.package,
            sdist_version=baseline.sdist_version,
            base_release=baseline.release,
            candidate_release=release,
            replaced={name: FileChange(old_sha256=old[name], new_sha256=sha) for name, sha in candidate.files.items()},
            kept=sorted(set(shipped) - set(candidate.files)),
            identical=identical,
            features_web_router=features,
            wheel=wheel.name,
            wheel_sha256=file_sha256(wheel),
        )
        write_atomically(out / BUILD_FILE, (build.model_dump_json(indent=2) + "\n").encode())
        return BuiltCandidate(build=build, wheel=wheel, files=snapshot)


def record_candidate(built: BuiltCandidate, run_dir: Path) -> Path:
    """Copy the candidate's files and ``build.json`` into ``run_dir/candidate/<id>/``; that folder."""
    target = run_dir / "candidate" / built.build.candidate_id
    target.mkdir(parents=True, exist_ok=True)
    for name, data in built.files.items():
        write_atomically(target / name, data)
    write_atomically(target / BUILD_FILE, (built.build.model_dump_json(indent=2) + "\n").encode())
    return target
