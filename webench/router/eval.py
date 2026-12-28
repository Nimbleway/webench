"""``webench router eval``: how well a candidate's files pick the tool, on labelled sets. No keys, no paid call.

Two routers are scored, both with WebRouter's own code reading the candidate's files: ``table`` (the tool table's
most common tool for the request's row, as ``DataDrivenRouter`` ranks it) and, when the candidate has a depth model,
``two_stage`` (the table, then the depth model re-deciding search against research). The rules that depend on a call
(URLs it may read, budget, ``browse`` opt-in) are left out: they don't depend on the files.

The sets: the benchmark's test rows; the same rows with each source held out of training (the table rebuilt by the
build's own code without that source's rows, and the depth model refitted the same way), the closest thing to
traffic from a source never seen; and each set ``[router_eval.sets]`` or ``--sets`` names. The result is
``router_eval.json`` in the candidate folder, recorded in its ``candidate.json``. As in the build, no error holds a
row's content.
"""

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date
from functools import cached_property
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field, model_validator
from web_router.exceptions import ConfigurationError
from web_router.routing.contract import RouteRequest
from web_router.routing.data_driven import DataDrivenRouter
from web_router.routing.data_driven.stage2 import Stage2, checked_stage2
from web_router.routing.data_driven.table import ToolTable, checked_table

from webench.errors import (
    CandidateFileChanged,
    CandidateFolderUnusable,
    CandidateInputsMismatch,
    CandidateRefitVersionMismatch,
    CandidateReleaseMismatch,
    LabelsNotScored,
    NoRowsToScore,
    NotACandidate,
    ReleaseTargetMissing,
    ReservedSetName,
    Stage2FitFailed,
    UnknownTrainingLabel,
    UnknownTrainingSource,
)
from webench.hashing import sha256_hex
from webench.models import Record
from webench.release import (
    BENCHMARK_SETS,
    Release,
    RouterEvalRelease,
    Stage2Release,
    ToolTableRelease,
    TrainingRowsRelease,
    parse_release,
    read_release_bytes,
)
from webench.router.candidate import (
    CANDIDATE_FILE,
    EVALUATED_CANDIDATE_SCHEMA,
    Candidate,
    candidate_lock,
    read_candidate,
    write_recorded,
)
from webench.router.metrics import ORDER, SetScore, score
from webench.router.rows import (
    TrainingInput,
    TrainingRow,
    parse_row,
    pinned_inputs,
    read_lines,
    training_inputs,
    training_rows,
)
from webench.router.stage2 import fit_depth, fit_library_versions
from webench.router.stage2_rows import (
    Stage2Inputs,
    Stage2Row,
    question_rows,
    same_question,
    stage2_inputs,
    v1_rows,
    weighted_rows,
)
from webench.router.tool_table import tool_table_from_rows
from webench.storage import Dataset, fetch_dataset

# fit_depth and tool_table_from_rows are named here so a test can swap the builders it calls.
__all__ = [
    "ROUTER_EVAL_FILE",
    "STAGE2_ARTIFACT",
    "LabelledSet",
    "RouterEval",
    "RouterEvalOutcome",
    "RouterEvalRequest",
    "Routers",
    "evaluate_router",
    "fit_depth",
    "labelled_set",
    "load_routers",
    "pick_tool",
    "tool_table_from_rows",
    "unusable_when_unreadable",
]

ROUTER_EVAL_FILE = "router_eval.json"
ROUTER_EVAL_SCHEMA = 1
TOOL_TABLE_ARTIFACT = "tool_table"
STAGE2_ARTIFACT = "stage2"
TEST_SPLIT = "test"
BENCHMARK_TEST, HELD_OUT = BENCHMARK_SETS
DEPTH_TOOLS = ("search", "research")
"""The tools the depth model decides between, as DataDrivenRouter applies it."""
RouterName = Literal["table", "two_stage"]


class RouterEvalRequest(Record):
    candidate: Path
    """A candidate folder ``webench router build`` wrote: router_eval.json is written into it."""
    datasets: str
    """A dataset folder or ``s3://<bucket>/<prefix>`` whose manifest.toml pins every file scored or trained on."""
    datasets_manifest_sha256: str | None = None
    cache: Path
    release: Path
    tool_table_release: Path | None = None
    stage2_release: Path | None = None
    eval_release: Path | None = None
    sets: tuple[str, ...] = ()
    """More labelled files in the dataset, each scored as a set of its own, named by its path."""


class ScoredRow(Record):
    query: str
    label: str
    source: str | None = None


class LabelledSet(Record):
    name: str
    rows: tuple[ScoredRow, ...]


class _LabelledRow(Record):
    """A row of a labelled set: its label is ``vertical`` (V1 files) or ``tool`` (question runs)."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    query: str
    vertical: str | None = None
    tool: str | None = None

    @model_validator(mode="after")
    def _has_a_label(self) -> "_LabelledRow":
        if self.vertical is None and self.tool is None:
            raise ValueError("a labelled row needs vertical or tool")
        return self

    @property
    def label(self) -> str:
        return self.vertical or self.tool or ""


class SetResult(Record):
    set: str
    router: RouterName
    score: SetScore


class UnavailableFold(Record):
    set: str = HELD_OUT
    router: RouterName
    source: str
    reason: str


class RouterEval(Record):
    schema_version: int = ROUTER_EVAL_SCHEMA
    candidate_files: dict[str, str]
    """The candidate's files evaluated, with their sha256."""
    release_sha256: str
    eval_release_sha256: str
    build_releases: dict[str, str]
    """Original release digests recorded by the candidate builder."""
    refit_releases: dict[str, str]
    """Digests of the supplied release files used for held-out refits."""
    datasets_manifest_sha256: str
    web_router_version: str
    seed: int
    resamples: int
    sets: dict[str, tuple[str, ...]]
    """Each scored set's files in the dataset."""
    results: tuple[SetResult, ...]
    unavailable: tuple[UnavailableFold, ...] = Field(default=(), exclude_if=lambda folds: not folds)
    """Folds that prevented a complete held-out score for their router."""

    def to_bytes(self) -> bytes:
        return (self.model_dump_json(indent=2) + "\n").encode()


class RouterEvalOutcome(Record):
    file: Path
    sha256: str
    evaluation: RouterEval


class Routers(Record):
    """The candidate's routers: the tool table and, when it has one, the depth model."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    table: ToolTable
    depth: Stage2 | None = None
    browse: bool = True
    """Whether browse is ranked. WebRouter's own default holds it back: the row's next tool runs, and the depth model is
    asked when that is search or research."""

    @cached_property
    def _router(self) -> DataDrivenRouter:
        router = DataDrivenRouter(browse=self.browse)
        router.table = self.table
        router.stage2 = self.depth
        return router

    def route(self, query: str) -> dict[RouterName, str]:
        request = RouteRequest(prompt=query, candidates=(), deadline_s=60.0)
        row = self.table.row(query)
        picked = self._router._ranked(row, request)[0]
        routed: dict[RouterName, str] = {"table": picked}
        if self.depth is not None:
            # Only the search/research decision uses depth. Keep extract/browse as ranked by
            # the table: labelled rows have no caller-supplied URL permissions or browse intent.
            routed["two_stage"] = self._router._chosen(row, request)[0][0] if picked in DEPTH_TOOLS else picked
        return routed


def pick_tool(table: ToolTable, query: str) -> str:
    """Rank a query using WebRouter and this candidate's table."""
    return Routers(table=table).route(query)["table"]


# --- what is evaluated ------------------------------------------------------------------------------------------------


class _Settings(Record):
    refit_releases: dict[str, str]
    eval_release_sha256: str
    tool_table: ToolTableRelease
    router_eval: RouterEvalRelease
    stage2: Stage2Release | None


def _refuse_labels_not_scored(path: Path, labels: tuple[str, ...], *, depth: bool) -> None:
    """LabelsNotScored for a label the ordinal scores can't place, or a depth model that could route to a tool the
    confusion matrix has no column for."""
    if unranked := [label for label in labels if label not in ORDER]:
        scale = " < ".join(ORDER)
        raise LabelsNotScored(str(path), f"hold {unranked}, which the ordinal scale {scale} has no place for; drop it")
    if depth and (missing := [tool for tool in DEPTH_TOOLS if tool not in labels]):
        raise LabelsNotScored(str(path), f"lack {missing}, which the candidate's depth model routes to; add it")


def _settings(
    path: Path,
    *,
    depth: bool,
    tool_table_release: Path | None = None,
    stage2_release: Path | None = None,
    eval_release: Path | None = None,
) -> _Settings:
    table_path = tool_table_release or path
    depth_path = stage2_release or path
    scoring_path = eval_release or path
    paths = (table_path, scoring_path, depth_path) if depth else (table_path, scoring_path)
    raw = {source: read_release_bytes(source) for source in dict.fromkeys(paths)}
    releases = {source: parse_release(data, source) for source, data in raw.items()}

    table = releases[table_path].tool_table
    if table is None:
        raise ReleaseTargetMissing(str(table_path), "tool_table")
    scoring = releases[scoring_path].router_eval
    if scoring is None:
        raise ReleaseTargetMissing(str(scoring_path), "router_eval")
    stage2 = releases[depth_path].stage2 if depth else None
    refit_releases = {TOOL_TABLE_ARTIFACT: sha256_hex(raw[table_path])}
    if depth:
        if stage2 is None:
            raise ReleaseTargetMissing(str(depth_path), "stage2")
        refit_releases[STAGE2_ARTIFACT] = sha256_hex(raw[depth_path])
    _refuse_labels_not_scored(table_path, table.labels, depth=depth)
    return _Settings(
        refit_releases=refit_releases,
        tool_table=table,
        eval_release_sha256=sha256_hex(raw[scoring_path]),
        router_eval=scoring,
        stage2=stage2,
    )


def _recorded_file(folder: Path, candidate: Candidate, key: str) -> tuple[Path, bytes]:
    """The file candidate.json records as ``key`` and its bytes, read once and checked against the sha256 recorded
    for it: the bytes scored are the bytes hashed. CandidateFileChanged when it's gone or has another sha256;
    CandidateFolderUnusable when the name recorded isn't one a build writes."""
    name = candidate.artifacts[key].file
    path = folder / name
    # A build writes each file by its bare name: any other name could read outside the folder, or be the report's.
    if Path(name).name != name or name.casefold() in (CANDIDATE_FILE, ROUTER_EVAL_FILE) or path.is_symlink():
        reason = f"records {key}'s file as {name!r}, which isn't a file of its own in the folder"
        raise CandidateFolderUnusable(str(folder / CANDIDATE_FILE), reason)
    data = path.read_bytes() if path.is_file() else None
    if data is None or sha256_hex(data) != candidate.files[name]:
        raise CandidateFileChanged(str(path), key)
    return path, data


def _candidate(folder: Path) -> Candidate:
    candidate = read_candidate(folder) if folder.is_dir() else None
    if candidate is None:
        raise NotACandidate(str(folder), f"no {CANDIDATE_FILE}")
    if TOOL_TABLE_ARTIFACT not in candidate.artifacts:
        raise NotACandidate(str(folder), "no tool table recorded in its candidate.json")
    for key in candidate.artifacts:
        _recorded_file(folder, candidate, key)
    return candidate


def _refuse_other_settings(path: Path, built: dict[str, object], release: dict[str, object]) -> None:
    if differ := tuple(name for name in built if built[name] != release[name]):
        raise CandidateReleaseMismatch(str(path), differ)


@contextmanager
def unusable_when_unreadable(path: Path) -> Iterator[None]:
    """CandidateFolderUnusable when the installed web_router can't read ``path``: a file can have the sha256 recorded
    for it and still be one this web_router has no reader for."""
    try:
        yield
    except (ConfigurationError, AttributeError, KeyError, TypeError, ValueError) as error:
        # Only web_router's own wording is repeated: another error's text could quote a word of a training row.
        why = str(error) if isinstance(error, ConfigurationError) else type(error).__name__
        raise CandidateFolderUnusable(str(path), f"the installed web_router can't read it ({why})") from None


def _table(folder: Path, candidate: Candidate, config: ToolTableRelease) -> ToolTable:
    path, data = _recorded_file(folder, candidate, TOOL_TABLE_ARTIFACT)
    with unusable_when_unreadable(path):
        table = checked_table(candidate.artifacts[TOOL_TABLE_ARTIFACT].version, json.loads(data))
    _refuse_other_settings(
        path,
        {"features": table.features, "labels": table.labels, "min_count": table.min_count},
        {"features": config.features, "labels": config.labels, "min_count": config.min_count},
    )
    return table


def _depth(folder: Path, candidate: Candidate, config: Stage2Release) -> Stage2:
    path, data = _recorded_file(folder, candidate, STAGE2_ARTIFACT)
    with unusable_when_unreadable(path):
        depth = checked_stage2(json.loads(data))
    _refuse_other_settings(
        path,
        {"features": depth.features, "threshold": depth.threshold},
        {"features": config.features, "threshold": config.threshold},
    )
    return depth


def _routers(folder: Path, candidate: Candidate, settings: _Settings) -> Routers:
    table = _table(folder, candidate, settings.tool_table)
    if settings.stage2 is None:
        return Routers(table=table)
    return Routers(table=table, depth=_depth(folder, candidate, settings.stage2))


def load_routers(folder: Path, release: Release, path: Path) -> tuple[Routers, dict[str, str]]:
    """The candidate's routers, read with WebRouter's code from its files once each is checked against its
    candidate.json and ``release`` (read from ``path``) it is evaluated under, and the sha256 candidate.json records
    for each file: the ones the bytes read were checked against (``router e2e`` cites these). Browse is held back, as
    WebRouter does by default: ``router e2e`` asks what a caller who changes nothing gets. Of the release, only what the
    files were built by is read: ``[tool_table]`` and, for a depth model, ``[stage2]`` (ReleaseTargetMissing without
    one); asking a router needs no ``[router_eval]``."""
    candidate = _candidate(folder)
    if release.tool_table is None:
        raise ReleaseTargetMissing(str(path), "tool_table")
    table = _table(folder, candidate, release.tool_table)
    if STAGE2_ARTIFACT not in candidate.artifacts:
        return Routers(table=table, browse=False), dict(candidate.files)
    if release.stage2 is None:
        raise ReleaseTargetMissing(str(path), "stage2")
    routers = Routers(table=table, depth=_depth(folder, candidate, release.stage2), browse=False)
    return routers, dict(candidate.files)


class _TrainingInputs(Record):
    """The dataset's files the candidate was built from, read again to train the held-out routers."""

    table: tuple[TrainingInput, ...]
    depth: Stage2Inputs | None


def _refuse_other_inputs(folder: Path, candidate: Candidate, key: str, inputs: tuple[TrainingInput, ...]) -> None:
    """CandidateInputsMismatch when ``key``'s file was built from other files, or other bytes of them, than
    ``inputs``: a router retrained from these wouldn't be the candidate's with a source held out."""
    built = candidate.artifacts[key].inputs
    pinned = {training_input.name: training_input.sha256 for training_input in inputs}
    if differ := tuple(sorted(name for name in built.keys() | pinned.keys() if built.get(name) != pinned.get(name))):
        raise CandidateInputsMismatch(str(folder / candidate.artifacts[key].file), differ)


def _check_refit_settings(
    folder: Path, candidate: Candidate, key: str, config: TrainingRowsRelease, release_sha256: str
) -> None:
    artifact = candidate.artifacts[key]
    path = str(folder / artifact.file)
    installed = {"webrouter": version("webrouter")}
    if key == STAGE2_ARTIFACT:
        installed.update(fit_library_versions())
    for library, local_version in installed.items():
        if (recorded := artifact.libraries.get(library)) != local_version:
            raise CandidateRefitVersionMismatch(path, library, recorded, local_version)
    if artifact.training_settings_sha256 is None:
        if artifact.release_sha256 != release_sha256:
            raise CandidateReleaseMismatch(path, (f"{key} release digest",))
    elif artifact.training_settings_sha256 != config.training_settings_sha256():
        raise CandidateReleaseMismatch(path, (f"[{key}] training settings",))


def _training_inputs(dataset: Dataset, settings: _Settings, folder: Path, candidate: Candidate) -> _TrainingInputs:
    _check_refit_settings(
        folder, candidate, TOOL_TABLE_ARTIFACT, settings.tool_table, settings.refit_releases[TOOL_TABLE_ARTIFACT]
    )
    table = training_inputs(dataset, settings.tool_table)
    _refuse_other_inputs(folder, candidate, TOOL_TABLE_ARTIFACT, table)
    if settings.stage2 is None:
        return _TrainingInputs(table=table, depth=None)
    _check_refit_settings(folder, candidate, STAGE2_ARTIFACT, settings.stage2, settings.refit_releases[STAGE2_ARTIFACT])
    depth = stage2_inputs(dataset, settings.stage2)
    _refuse_other_inputs(folder, candidate, STAGE2_ARTIFACT, depth.all)
    return _TrainingInputs(table=table, depth=depth)


# --- the sets ---------------------------------------------------------------------------------------------------------


def _set(name: str, rows: Sequence[ScoredRow]) -> LabelledSet:
    if not rows:
        raise NoRowsToScore(name)
    return LabelledSet(name=name, rows=tuple(rows))


def _benchmark_test(dataset: Dataset, settings: _Settings) -> LabelledSet:
    """The benchmark slice's test rows, each from a source the release names (trained or excluded)."""
    config = settings.tool_table
    (test_input,) = pinned_inputs(dataset, (settings.router_eval.benchmark_test,), "router_eval.benchmark_test")
    known = set(config.sources) | set(config.excluded_sources)
    rows, unknown = [], set()
    for number, line in read_lines(test_input):
        row = parse_row(line, test_input.path, number, TrainingRow)
        if row.slice != config.benchmark_slice or row.split != TEST_SPLIT:
            continue
        if row.vertical not in config.labels:
            raise UnknownTrainingLabel(path=str(test_input.path), line=number, field="vertical", labels=config.labels)
        if row.source not in known:
            unknown.add(row.source)
        rows.append(ScoredRow(query=row.query, label=row.vertical, source=row.source))
    if unknown:
        raise UnknownTrainingSource(tuple(sorted(unknown)))
    return _set(BENCHMARK_TEST, rows)


def _labelled_rows(labelled: TrainingInput, labels: tuple[str, ...]) -> list[_LabelledRow]:
    rows = []
    for number, line in read_lines(labelled):
        row = parse_row(line, labelled.path, number, _LabelledRow)
        if row.label not in labels:
            field = "vertical" if row.vertical is not None else "tool"
            raise UnknownTrainingLabel(path=str(labelled.path), line=number, field=field, labels=labels)
        rows.append(row)
    return rows


def labelled_set(name: str, inputs: tuple[TrainingInput, ...], labels: tuple[str, ...]) -> LabelledSet:
    """The files' rows in order, a question scored once (compared as the depth model's build compares them)."""
    rows = [row for labelled in inputs for row in _labelled_rows(labelled, labels)]
    once: dict[str, _LabelledRow] = {}
    for row in rows:
        once.setdefault(same_question(row.query), row)
    return _set(name, [ScoredRow(query=row.query, label=row.label) for row in once.values()])


def _named_sets(request: RouterEvalRequest, settings: _Settings) -> dict[str, tuple[str, ...]]:
    """Each named set's files: the release's sets, then each ``--sets`` file as a set of its own."""
    sets = dict(settings.router_eval.sets)
    if reserved := tuple(name for name in request.sets if name in BENCHMARK_SETS or name in sets):
        raise ReservedSetName(reserved)
    for name in request.sets:
        sets[name] = (name,)
    return sets


# --- held-out sources -------------------------------------------------------------------------------------------------


def _held_out_table(rows: tuple[TrainingRow, ...], config: ToolTableRelease, version: str) -> ToolTable:
    built = tool_table_from_rows(rows, config, date.today())
    return checked_table(version, built.model_dump(mode="json"))


def _held_out_depth(v1: tuple[TrainingRow, ...], questions: list[Stage2Row], config: Stage2Release) -> Stage2:
    rows = (*(Stage2Row(query=row.query, label=row.vertical, question=False) for row in v1), *questions)
    if not rows:
        raise Stage2FitFailed("no depth training rows remain")
    return checked_stage2(fit_depth(weighted_rows(rows, config), config).model_dump())


def _held_out_order(test: LabelledSet) -> LabelledSet:
    """The test rows grouped by source, sources in name order: the order they are routed and scored in."""
    return LabelledSet(name=HELD_OUT, rows=tuple(sorted(test.rows, key=lambda row: row.source or "")))


def _held_out_routes(
    training: _TrainingInputs, settings: _Settings, version: str, held_out: LabelledSet
) -> tuple[dict[RouterName, list[str]], list[UnavailableFold]]:
    """Complete predictions per router and the folds that prevented any other router from being scored."""
    config, depth_config = settings.tool_table, settings.stage2
    table_rows = training_rows(training.table, config)
    depth_v1: tuple[TrainingRow, ...] = ()
    questions: list[Stage2Row] = []
    if training.depth is not None and depth_config is not None:
        depth_v1, questions = v1_rows(training.depth, depth_config), question_rows(training.depth, depth_config)
    routed: dict[RouterName, list[str]] = {}
    unavailable: list[UnavailableFold] = []
    router_names: tuple[RouterName, ...] = ("table", "two_stage") if depth_config else ("table",)
    for source, rows in groupby(held_out.rows, key=lambda row: row.source or ""):
        remaining = tuple(row for row in table_rows if row.source != source)
        if not remaining:
            unavailable.extend(
                UnavailableFold(source=source, router=name, reason="no tool table training rows remain")
                for name in router_names
            )
            continue
        table = _held_out_table(remaining, config, version)
        depth = None
        if depth_config is not None:
            kept = tuple(row for row in depth_v1 if row.source != source)
            try:
                depth = _held_out_depth(kept, questions, depth_config)
            except Stage2FitFailed as error:
                unavailable.append(UnavailableFold(source=source, router="two_stage", reason=str(error)))
        for name, tools in _routed(Routers(table=table, depth=depth), tuple(rows)).items():
            routed.setdefault(name, []).extend(tools)
    for fold in unavailable:
        routed.pop(fold.router, None)
    return routed, unavailable


# --- scoring and writing ----------------------------------------------------------------------------------------------


def _results(
    name: str, labelled: LabelledSet, routed: dict[RouterName, list[str]], settings: _Settings
) -> list[SetResult]:
    truth = [row.label for row in labelled.rows]
    config = settings.router_eval
    return [
        SetResult(
            set=name,
            router=router,
            score=score(truth, predicted, settings.tool_table.labels, seed=config.seed, resamples=config.resamples),
        )
        for router, predicted in routed.items()
    ]


def _routed(routers: Routers, rows: Sequence[ScoredRow]) -> dict[RouterName, list[str]]:
    routed: dict[RouterName, list[str]] = {}
    for row in rows:
        for name, tool in routers.route(row.query).items():
            routed.setdefault(name, []).append(tool)
    return routed


def _record(folder: Path, evaluated: Candidate, data: bytes) -> str:
    """Write router_eval.json and record it in candidate.json, under the folder's lock; CandidateFileChanged when
    a build changed the candidate meanwhile."""
    sha256 = sha256_hex(data)
    with candidate_lock(folder):
        current = _candidate(folder)
        if current.files != evaluated.files or current.artifacts != evaluated.artifacts:
            raise CandidateFileChanged(str(folder / CANDIDATE_FILE), "a build since the evaluation started")
        recorded = current.model_copy(
            update={
                "schema_version": EVALUATED_CANDIDATE_SCHEMA,
                "evaluations": {**current.evaluations, ROUTER_EVAL_FILE: sha256},
            }
        )
        write_recorded(folder, ROUTER_EVAL_FILE, data, recorded.to_bytes())
    return sha256


def evaluate_router(request: RouterEvalRequest) -> RouterEvalOutcome:
    """Score the candidate on every set, write router_eval.json into it, and record it in its candidate.json."""
    candidate = _candidate(request.candidate)
    settings = _settings(
        request.release,
        depth=STAGE2_ARTIFACT in candidate.artifacts,
        tool_table_release=request.tool_table_release,
        stage2_release=request.stage2_release,
        eval_release=request.eval_release,
    )
    routers = _routers(request.candidate, candidate, settings)
    dataset = fetch_dataset(request.datasets, cache=request.cache, manifest_sha256=request.datasets_manifest_sha256)
    training = _training_inputs(dataset, settings, request.candidate, candidate)
    labels = settings.tool_table.labels
    test = _benchmark_test(dataset, settings)
    held_out = _held_out_order(test)
    named = _named_sets(request, settings)
    sets = [
        labelled_set(name, pinned_inputs(dataset, files, f"router_eval.sets.{name}"), labels)
        for name, files in named.items()
    ]
    held_out_routes, unavailable = _held_out_routes(training, settings, routers.table.version, held_out)
    results = [
        *_results(BENCHMARK_TEST, test, _routed(routers, test.rows), settings),
        *_results(HELD_OUT, held_out, held_out_routes, settings),
    ]
    for labelled in sets:
        results += _results(labelled.name, labelled, _routed(routers, labelled.rows), settings)
    evaluation = RouterEval(
        candidate_files=candidate.files,
        release_sha256=settings.refit_releases[TOOL_TABLE_ARTIFACT],
        refit_releases=settings.refit_releases,
        eval_release_sha256=settings.eval_release_sha256,
        build_releases={key: artifact.release_sha256 for key, artifact in candidate.artifacts.items()},
        datasets_manifest_sha256=dataset.manifest_sha256,
        web_router_version=version("webrouter"),
        seed=settings.router_eval.seed,
        resamples=settings.router_eval.resamples,
        sets={
            BENCHMARK_TEST: (settings.router_eval.benchmark_test,),
            HELD_OUT: (settings.router_eval.benchmark_test,),
            **named,
        },
        results=tuple(results),
        unavailable=tuple(unavailable),
    )
    data = evaluation.to_bytes()
    sha256 = _record(request.candidate, candidate, data)
    return RouterEvalOutcome(file=request.candidate / ROUTER_EVAL_FILE, sha256=sha256, evaluation=evaluation)
