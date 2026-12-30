"""The candidate of a release run: which of its files are still as built, building the rest, the score, and whether it
says anything the baseline doesn't."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType

from pydantic import ValidationError

from webench.api.depth_check import DepthModel
from webench.api.layout import VENDOR_CONFIGS_FILE
from webench.api.release_record import RECORD_FILE, ReleaseInputs, ReleaseRecord, ReleaseTarget
from webench.api.router_build import BuildToolTableRequest, build_stage2, build_tool_table
from webench.api.router_build_providers import BuildMethodTableRequest, board_inputs, build_method_table, is_board_input
from webench.errors import ReleaseInputsChanged, UnreadableCandidate
from webench.hashing import canonical_json, file_sha256
from webench.release import BENCHMARK_SETS, read_release
from webench.router.candidate import (
    CANDIDATE_FILE,
    Artifact,
    Candidate,
    candidate_lock,
    read_candidate,
    write_candidate,
)
from webench.router.eval import ROUTER_EVAL_FILE, RouterEval, RouterEvalRequest, evaluate_router
from webench.router.method_table import METHOD_TABLE_FILE
from webench.router.stage2 import STAGE2_FILE
from webench.router.tool_table import TOOL_TABLE_FILE
from webench.storage import Dataset
from webench.storage.objects import ObjectStore
from webench.validation.candidate_build import Baseline, checked_candidate

TARGET_FILES: Mapping[ReleaseTarget, str] = MappingProxyType(
    {"tool_table": TOOL_TABLE_FILE, "stage2": STAGE2_FILE, "method_table": METHOD_TABLE_FILE}
)


@dataclass(frozen=True)
class CandidateSpec:
    """The candidate to build in ``folder``: from what."""

    folder: Path
    release: Path
    dataset: Dataset
    boards: tuple[str, ...]
    baseline: Baseline
    cache: Path
    depth_model: DepthModel | None = None
    """The depth model to take as it is instead of training one."""


def _recorded(folder: Path, record: ReleaseRecord) -> Candidate | None:
    """The folder's candidate.json; None too for one that can't be read or that holds a file this run doesn't build,
    since every file can be built again."""
    try:
        candidate = read_candidate(folder)
    except UnreadableCandidate:
        return None
    own = {TARGET_FILES[target] for target in record.inputs.targets}
    return candidate if candidate is not None and own >= set(candidate.files) else None


def _is_recorded(candidate: Candidate, folder: Path, name: str) -> bool:
    """Whether the folder's ``name`` is still the file ``candidate`` records."""
    recorded = {**candidate.files, **candidate.evaluations}.get(name)
    return (folder / name).is_file() and recorded == file_sha256(folder / name)


def _other_settings(artifact: Artifact, inputs: ReleaseInputs) -> dict[str, bool]:
    return {
        "release_file": artifact.release_sha256 != inputs.release_file,
        "libraries": not artifact.libraries.items() <= inputs.libraries.items(),
    }


def _other_inputs(target: ReleaseTarget, artifact: Artifact, record: ReleaseRecord, baseline: Baseline) -> list[str]:
    """What ``artifact`` was built from that isn't as recorded: an input that changed between the check and the build,
    or any of them when it was built outside this run."""
    inputs = record.inputs
    differ = _other_settings(artifact, inputs)
    if target == "method_table":
        boards = board_inputs(inputs.boards)
        differ["boards"] = boards != {name: sha for name, sha in artifact.inputs.items() if is_board_input(name)}
        differ["vendor_configs"] = artifact.inputs.get(VENDOR_CONFIGS_FILE) != inputs.vendor_configs
        differ["baseline"] = artifact.carried_from_sha256 != file_sha256(baseline.data / METHOD_TABLE_FILE)
    else:
        differ["datasets_manifest"] = artifact.datasets_manifest_sha256 != inputs.datasets_manifest
        given = target == "stage2" and inputs.depth_model is not None  # it keeps the date it was trained on
        differ["trained_at"] = not given and artifact.trained_at != record.trained_at
    return [name for name, differs in differ.items() if differs]


def depth_model_differences(model: DepthModel, inputs: ReleaseInputs) -> list[str]:
    """What a given depth model was trained under that isn't the run's: its score refits it from the run's."""
    artifact = model.artifact
    differ = _other_settings(artifact, inputs)
    differ["datasets_manifest"] = artifact.datasets_manifest_sha256 != inputs.datasets_manifest
    return [name for name, differs in differ.items() if differs]


def _to_build(spec: CandidateSpec, record: ReleaseRecord) -> list[ReleaseTarget]:
    """The targets whose file isn't the one the candidate records, or wasn't built as ``record`` says."""
    if (candidate := _recorded(spec.folder, record)) is None:
        return list(record.inputs.targets)
    return [
        target
        for target in record.inputs.targets
        if not _is_recorded(candidate, spec.folder, TARGET_FILES[target])
        or (target == "stage2" and record.inputs.depth_model not in (None, candidate.files[STAGE2_FILE]))
        or _other_inputs(target, candidate.artifacts[target], record, spec.baseline)
    ]


def _is_scored(spec: CandidateSpec, record: ReleaseRecord) -> bool:
    """Whether the candidate has the score this run gives it, and not one made by hand under other settings."""
    candidate = _recorded(spec.folder, record)
    if candidate is None or not _is_recorded(candidate, spec.folder, ROUTER_EVAL_FILE):
        return False
    try:
        score = RouterEval.model_validate_json((spec.folder / ROUTER_EVAL_FILE).read_bytes())
    except ValidationError:
        return False
    router_eval = read_release(spec.release).router_eval
    return (
        {score.eval_release_sha256, *score.refit_releases.values()} == {record.inputs.release_file}
        and score.datasets_manifest_sha256 == record.inputs.datasets_manifest
        and score.web_router_version == record.inputs.libraries["webrouter"]
        and router_eval is not None
        and set(score.sets) == {*BENCHMARK_SETS, *router_eval.sets}
    )


def is_complete(spec: CandidateSpec, record: ReleaseRecord) -> bool:
    """Whether the candidate is this run's files and no other, each as built for it, and their score."""
    return not _to_build(spec, record) and _is_scored(spec, record)


def _build(root: Path, spec: CandidateSpec, target: ReleaseTarget, trained_at: date, store: ObjectStore | None) -> None:
    if target == "method_table":
        previous = spec.baseline.data / METHOD_TABLE_FILE
        boards = BuildMethodTableRequest(
            out=spec.folder,
            release=spec.release,
            boards=list(spec.boards),
            previous=previous,
            previous_version=spec.baseline.version,
        )
        build_method_table(root, boards, store)
        return
    request = BuildToolTableRequest(
        out=spec.folder,
        release=spec.release,
        datasets=str(spec.dataset.root),
        datasets_manifest_sha256=spec.dataset.manifest_sha256,
        cache=spec.cache,
        trained_at=trained_at,
    )
    if target == "stage2" and spec.depth_model is not None:
        with candidate_lock(spec.folder):
            write_candidate(
                folder=spec.folder,
                previous=read_candidate(spec.folder),
                name=target,
                artifact=spec.depth_model.artifact,
                sha256=spec.depth_model.sha256,
                data=spec.depth_model.data,
            )
    elif target == "stage2":
        build_stage2(root, request, store)
    else:
        build_tool_table(root, request, store)


def build_and_score(root: Path, spec: CandidateSpec, record: ReleaseRecord, store: ObjectStore | None) -> None:
    """Build what isn't there as recorded, every file before the score: a build drops the score of the files it
    changes. ReleaseInputsChanged when an input changed since it was checked."""
    to_build = _to_build(spec, record)
    if _recorded(spec.folder, record) is None:
        (spec.folder / CANDIDATE_FILE).unlink(missing_ok=True)
    for target, name in TARGET_FILES.items():
        # All of them first: a build refuses a folder where another file isn't the recorded one.
        if target in to_build or target not in record.inputs.targets:
            (spec.folder / name).unlink(missing_ok=True)
    for target in to_build:
        _build(root, spec, target, record.trained_at, store)
        built = read_candidate(spec.folder)
        if built is not None and (changed := _other_inputs(target, built.artifacts[target], record, spec.baseline)):
            raise ReleaseInputsChanged(str(spec.folder.parent / RECORD_FILE), changed)
    if not _is_scored(spec, record):
        evaluate_router(
            RouterEvalRequest(
                candidate=spec.folder,
                release=spec.release,
                datasets=str(spec.dataset.root),
                datasets_manifest_sha256=spec.dataset.manifest_sha256,
                cache=spec.cache,
            )
        )


def _undated(data: bytes) -> bytes:
    """A router file's content without its training date, in one canonical layout."""
    content = json.loads(data)
    content.pop("trained_at", None)
    return canonical_json(content)


def is_unchanged(folder: Path, baseline: Baseline) -> bool:
    """Whether every file of the candidate says what the baseline's does, its training date aside."""
    candidate, files = checked_candidate(folder)
    return all(_undated(files[name]) == _undated((baseline.data / name).read_bytes()) for name in candidate.files)
