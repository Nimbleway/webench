"""``webench router build``: build a router file from a dataset (a folder or ``s3://``) into a candidate
folder. No keys.

The ``results`` location is checked before anything is built; the release is read once (the bytes parsed are the bytes
hashed) and the git state taken before anything is written; the dataset is fetched once and every input checked
against its manifest when it's read. With ``results`` set, candidate.json and the files it lists are uploaded at the
end: with an index when the build succeeded, and without one when it failed, so a failed run never looks finished.
"""

import subprocess
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import Literal

from webench.errors import ReleaseTargetMissing, UnreadableCandidate
from webench.hashing import sha256_hex
from webench.models import Record
from webench.release import Release, TrainingRowsRelease, parse_release, read_release_bytes
from webench.router.candidate import CANDIDATE_FILE, Artifact, candidate_lock, read_candidate, write_candidate
from webench.router.rows import TrainingInput, training_inputs, training_rows
from webench.router.stage2 import STAGE2_FILE, fit_depth, fit_library_versions
from webench.router.stage2_rows import stage2_inputs, stage2_rows, weighted_rows
from webench.router.tool_table import TOOL_TABLE_FILE, tool_table_from_rows
from webench.storage import Dataset, fetch_dataset, upload_folder
from webench.storage.locations import parse_location
from webench.storage.objects import ObjectStore
from webench.storage.results import refuse_upload_onto_itself, uploaded_on_error

TOOL_TABLE_ARTIFACT = "tool_table"
GIT_TIMEOUT_S = 10


class CandidateDestination(Record):
    out: Path
    release: Path
    results: str | None = None


class BuildToolTableRequest(CandidateDestination):
    datasets: str
    """A dataset folder or ``s3://<bucket>/<prefix>``, whose manifest.toml pins the release's input files."""
    datasets_manifest_sha256: str | None = None
    """When set, the dataset's manifest.toml must have this sha256."""
    cache: Path
    """Where an ``s3://`` dataset is downloaded to."""
    trained_at: date | None = None
    """The date stamped on the table; today when unset."""


class BuiltArtifact(Record):
    out: Path
    file: Path
    sha256: str
    requests: int


class BuildOutcome(BuiltArtifact):
    sources: int


class Stage2Outcome(BuiltArtifact):
    terms: int


def web_router_version() -> str:
    return version("webrouter")


def _git(root: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=True, timeout=GIT_TIMEOUT_S
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip()


def git_state(root: Path) -> tuple[str | None, bool | None]:
    """The HEAD commit of webench's own checkout at ``root`` and whether a tracked file differs from it (untracked
    files, such as a candidate folder built inside the checkout, don't count); (None, None) when ``root`` isn't the
    top of a git checkout (outside git, or inside another repo) or git doesn't answer in time."""
    toplevel = _git(root, "rev-parse", "--show-toplevel")
    if not toplevel or Path(toplevel).resolve() != root.resolve():
        return None, None
    commit, status = _git(root, "rev-parse", "HEAD"), _git(root, "status", "--porcelain", "--untracked-files=no")
    if not commit or status is None:
        return None, None
    return commit, bool(status)


class _CandidateBuild(Record):
    settings: Release
    release_sha256: str
    dataset: Dataset
    trained_at: date
    commit: str | None
    dirty: bool | None

    def record(
        self,
        request: CandidateDestination,
        store: ObjectStore | None,
        *,
        name: str,
        filename: str,
        data: bytes,
        config: TrainingRowsRelease,
        inputs: tuple[TrainingInput, ...],
        fit_libraries: dict[str, str] | None = None,
    ) -> str:
        artifact = Artifact(
            file=filename,
            version=config.version,
            trained_at=self.trained_at,
            inputs={item.name: item.sha256 for item in inputs},
            datasets_manifest_sha256=self.dataset.manifest_sha256,
            release_sha256=self.release_sha256,
            web_router_version=web_router_version(),
            webench_commit=self.commit,
            webench_dirty=self.dirty,
            fit_libraries=fit_libraries or {},
        )
        sha256 = sha256_hex(data)
        with candidate_build(request, store):
            write_candidate(
                folder=request.out,
                previous=read_candidate(request.out),
                name=name,
                artifact=artifact,
                sha256=sha256,
                data=data,
            )
        return sha256


def _refuse_unusable_results(request: CandidateDestination) -> None:
    """InvalidLocation when ``results`` isn't a location; UploadOntoItself when it's the out folder or inside it."""
    if request.results is not None and isinstance(location := parse_location(request.results), Path):
        refuse_upload_onto_itself(request.out, location)


def _candidate_names(out: Path) -> tuple[str, ...]:
    """candidate.json and the files it lists; none when the folder has no candidate.json that can be read."""
    try:
        candidate = read_candidate(out)
    except UnreadableCandidate:
        return ()
    return () if candidate is None else (CANDIDATE_FILE, *candidate.files)


def _upload(request: CandidateDestination, store: ObjectStore | None, *, complete: bool, locked: bool) -> None:
    if request.results is not None:
        # Without the lock, only invalidate the destination marker; another build may be changing the files.
        names = _candidate_names(request.out) if locked else ()
        upload_folder(request.out, request.results, store=store, names=names, complete=complete)


@contextmanager
def candidate_build(request: CandidateDestination, store: ObjectStore | None) -> Iterator[None]:
    """Serialize publication and its upload under the same candidate-folder lock for every target."""
    _refuse_unusable_results(request)
    with ExitStack() as lock:
        locked = False
        with uploaded_on_error(
            lambda: _upload(request, store, complete=False, locked=locked), f"{request.out} to {request.results}"
        ):
            request.out.mkdir(parents=True, exist_ok=True)
            lock.enter_context(candidate_lock(request.out))
            locked = True
            yield
        _upload(request, store, complete=True, locked=True)


def _publish_preparation_failure(request: CandidateDestination, store: ObjectStore | None) -> None:
    """Publish a locked snapshot if available, otherwise only invalidate the results marker."""
    if request.results is None:
        return
    with ExitStack() as lock:
        locked = False
        try:
            if request.out.is_dir():
                lock.enter_context(candidate_lock(request.out))
                locked = True
        finally:
            _upload(request, store, complete=False, locked=locked)


@contextmanager
def _prepare_build(
    root: Path, request: BuildToolTableRequest, store: ObjectStore | None, target: Literal["stage2", "tool_table"]
) -> Iterator[_CandidateBuild]:
    _refuse_unusable_results(request)
    with uploaded_on_error(lambda: _publish_preparation_failure(request, store), f"{request.out} to {request.results}"):
        raw = read_release_bytes(request.release)
        settings = parse_release(raw, request.release)
        if getattr(settings, target) is None:
            raise ReleaseTargetMissing(str(request.release), target)
        commit, dirty = git_state(root)
        dataset = fetch_dataset(
            request.datasets, cache=request.cache, manifest_sha256=request.datasets_manifest_sha256, store=store
        )
        yield _CandidateBuild(
            settings=settings,
            release_sha256=sha256_hex(raw),
            dataset=dataset,
            trained_at=request.trained_at or date.today(),
            commit=commit,
            dirty=dirty,
        )


def build_tool_table(root: Path, request: BuildToolTableRequest, store: ObjectStore | None = None) -> BuildOutcome:
    """Build the tool table and record/upload its candidate."""
    with _prepare_build(root, request, store, "tool_table") as build:
        config = build.settings.tool_table
        assert config is not None
        inputs = training_inputs(build.dataset, config)
        table = tool_table_from_rows(training_rows(inputs, config), config, build.trained_at)
        data = table.to_bytes()
    digest = build.record(
        request, store, name=TOOL_TABLE_ARTIFACT, filename=TOOL_TABLE_FILE, data=data, config=config, inputs=inputs
    )
    return BuildOutcome(
        out=request.out,
        file=request.out / TOOL_TABLE_FILE,
        sha256=digest,
        requests=table.requests,
        sources=len(table.sources),
    )


def build_stage2(root: Path, request: BuildToolTableRequest, store: ObjectStore | None = None) -> Stage2Outcome:
    """Fit the depth model, verify runtime scores, and record/upload its candidate."""
    with _prepare_build(root, request, store, "stage2") as build:
        config = build.settings.stage2
        assert config is not None
        inputs = stage2_inputs(build.dataset, config)
        rows = weighted_rows(stage2_rows(inputs, config), config)
        model = fit_depth(rows, config)
        data = model.to_bytes()
        fit_libraries = fit_library_versions()
    digest = build.record(
        request,
        store,
        name="stage2",
        filename=STAGE2_FILE,
        data=data,
        config=config,
        inputs=inputs.all,
        fit_libraries=fit_libraries,
    )
    return Stage2Outcome(
        out=request.out, file=request.out / STAGE2_FILE, sha256=digest, requests=len(rows), terms=len(model.terms)
    )
