"""``webench router compare-depth``: a depth model against the released one, on the same held-out questions. No keys,
no paid call.

Both are asked behind the released tool table, as WebRouter runs them, so the depth model is all that differs. The
rule is ``[depth_check]``'s: the 95% interval of the paired difference in accuracy must rule out a drop larger than
``max_drop``. The result is ``depth_check.json`` beside the model; the released model isn't replaced here.
"""

import json
from datetime import date
from pathlib import Path

from web_router.routing.data_driven.stage2 import checked_stage2
from web_router.routing.data_driven.table import checked_table

from webench.errors import CandidateFolderUnusable, ReleaseTargetMissing
from webench.hashing import sha256_hex
from webench.models import Record
from webench.release import read_release
from webench.router.candidate import CANDIDATE_FILE, Artifact, write_atomically
from webench.router.eval import Routers, labelled_set
from webench.router.rows import pinned_inputs
from webench.router.stage2 import STAGE2_FILE
from webench.router.tool_table import TOOL_TABLE_FILE
from webench.stats import PairedDiff, paired_bootstrap
from webench.storage import fetch_dataset
from webench.storage.objects import ObjectStore
from webench.storage.results import check_results_destination, upload_folder
from webench.validation.candidate_build import BaselineSource, check_baseline_reads, checked_candidate
from webench.validation.pypi import PyPI
from webench.validation.setup import BASELINES

DEPTH_CHECK_FILE = "depth_check.json"
STAGE2_ARTIFACT = "stage2"


class CompareDepthRequest(Record):
    candidate: Path
    """A folder ``webench router build plan-depth`` wrote: depth_check.json is written into it."""
    datasets: str
    datasets_manifest_sha256: str | None = None
    baseline: str | None = None
    """The released WebRouter compared against; the newest on PyPI when unset."""
    release: Path
    cache: Path
    results: str | None = None
    """Where to upload the folder, into a folder of its own named by the model's sha256."""


class DepthCheck(Record):
    """``depth_check.json``."""

    schema_version: int = 1
    sha256: str
    """The new model's stage2.json."""
    trained_at: date
    baseline: str
    baseline_sha256: str
    """The released model's stage2.json."""
    datasets_manifest_sha256: str
    set: str
    n: int
    accuracy: float
    baseline_accuracy: float
    diff: PairedDiff
    """The new model's accuracy minus the released one's, over the same questions."""
    max_drop: float
    passed: bool


class CompareDepthOutcome(Record):
    file: Path
    uploaded: str | None
    check: DepthCheck


class DepthModel(Record):
    """A depth model a folder records: its bytes, checked against their sha256, and what built them."""

    artifact: Artifact
    data: bytes

    @property
    def sha256(self) -> str:
        return sha256_hex(self.data)


def read_depth_model(folder: Path) -> DepthModel:
    candidate, files = checked_candidate(folder)
    if set(candidate.artifacts) != {STAGE2_ARTIFACT} or STAGE2_FILE not in files:
        reason = "doesn't record a depth model and nothing else"
        raise CandidateFolderUnusable(str(folder / CANDIDATE_FILE), reason)
    return DepthModel(artifact=candidate.artifacts[STAGE2_ARTIFACT], data=files[STAGE2_FILE])


def compare_depth(
    request: CompareDepthRequest, baselines: BaselineSource | None = None, store: ObjectStore | None = None
) -> CompareDepthOutcome:
    """Score both models on ``[depth_check]``'s set and say whether the new one passes its rule."""
    release = read_release(request.release)
    if release.depth_check is None or release.router_eval is None or release.tool_table is None:
        missing = next(name for name in ("depth_check", "router_eval", "tool_table") if getattr(release, name) is None)
        raise ReleaseTargetMissing(str(request.release), missing)
    if request.results is not None:
        check_results_destination(request.candidate, request.results)
    rule, scoring = release.depth_check, release.router_eval
    model = read_depth_model(request.candidate)
    baselines = baselines or PyPI()
    baseline = baselines.fetch(request.baseline or baselines.latest(), request.cache / BASELINES)
    check_baseline_reads(baseline, [TOOL_TABLE_FILE, STAGE2_FILE])
    released = (baseline.data / STAGE2_FILE).read_bytes()
    dataset = fetch_dataset(
        request.datasets,
        cache=request.cache / "datasets",
        manifest_sha256=request.datasets_manifest_sha256,
        store=store,
    )
    inputs = pinned_inputs(dataset, scoring.sets[rule.set], f"router_eval.sets.{rule.set}")
    rows = labelled_set(rule.set, inputs, release.tool_table.labels).rows
    table = checked_table(baseline.release, json.loads((baseline.data / TOOL_TABLE_FILE).read_bytes()))

    def correct(data: bytes) -> dict[str, float]:
        routers = Routers(table=table, depth=checked_stage2(json.loads(data)))
        return {row.query: float(routers.route(row.query)["two_stage"] == row.label) for row in rows}

    new, old = correct(model.data), correct(released)
    diff = paired_bootstrap(new, old, seed=scoring.seed, resamples=scoring.resamples)
    check = DepthCheck(
        sha256=model.sha256,
        trained_at=model.artifact.trained_at,
        baseline=baseline.version,
        baseline_sha256=sha256_hex(released),
        datasets_manifest_sha256=dataset.manifest_sha256,
        set=rule.set,
        n=diff.n,
        accuracy=sum(new.values()) / diff.n,
        baseline_accuracy=sum(old.values()) / diff.n,
        diff=diff,
        max_drop=rule.max_drop,
        passed=diff.ci95[0] > -rule.max_drop,
    )
    file = request.candidate / DEPTH_CHECK_FILE
    write_atomically(file, (check.model_dump_json(indent=2) + "\n").encode())
    uploaded = None if request.results is None else f"{request.results.rstrip('/')}/{check.sha256}"
    if uploaded is not None:
        names = (CANDIDATE_FILE, STAGE2_FILE, DEPTH_CHECK_FILE)
        upload_folder(request.candidate, uploaded, store=store, names=names)
    return CompareDepthOutcome(file=file, uploaded=uploaded, check=check)
