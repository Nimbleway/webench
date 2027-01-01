"""``webench router compare-depth``: a depth model against the released one, on the answers each leads to. No keys, no
paid call.

Both are asked behind the released tool table with browse held back, as WebRouter runs them unless a caller turns
browse on, so the depth model is all that differs. Each question has a saved, judged Search answer and Research answer;
a model gets the one of the tool it picks. The rule is ``[depth_check]``'s: paired 95% intervals must rule out a larger
drop in quality, and a larger rise in cost and in time, than it allows. Label accuracy is reported and decides nothing:
the tool a question was written for isn't always the one that answers it better. The result is ``depth_check.json``
beside the model; the released model isn't replaced here.

The installed WebRouter's code does the routing, so the released WebRouter and the one the model was trained with must
both be that version: another's table and model could be read by code that picks other tools than it does.
"""

import json
import statistics
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path

from pydantic import Field
from web_router.routing.data_driven.stage2 import checked_stage2
from web_router.routing.data_driven.table import checked_table

from webench.api.router_build import web_router_version
from webench.errors import (
    CandidateFileChanged,
    CandidateFolderUnusable,
    NoRowsToScore,
    OtherWebRouterInstalled,
    ReleaseTargetMissing,
    UnreadableTrainingRow,
)
from webench.hashing import sha256_hex
from webench.models import Record
from webench.release import DepthCheckRelease, RouterE2ERelease, RouterEvalRelease, parse_release, read_release_bytes
from webench.router.candidate import CANDIDATE_FILE, Artifact, candidate_lock, write_atomically
from webench.router.e2e import side
from webench.router.e2e_models import Answer, Pair, Side
from webench.router.eval import STAGE2_ARTIFACT, LabelledSet, Routers, labelled_set, unusable_when_unreadable
from webench.router.rows import TrainingInput, parse_row, pinned_inputs, read_lines
from webench.router.stage2 import STAGE2_FILE
from webench.router.stage2_rows import same_question
from webench.router.tool_table import TOOL_TABLE_FILE
from webench.stats import PairedDiff, paired_bootstrap
from webench.storage import fetch_dataset
from webench.storage.objects import ObjectStore
from webench.storage.results import check_results_destination, upload_folder
from webench.validation.candidate_build import BaselineSource, check_baseline_reads, checked_candidate
from webench.validation.pypi import PyPI
from webench.validation.setup import BASELINES

DEPTH_CHECK_FILE = "depth_check.json"


class CompareDepthRequest(Record):
    candidate: Path
    """A folder ``webench router build plan-depth`` wrote: depth_check.json is written into it."""
    datasets: str
    datasets_manifest_sha256: str | None = None
    baseline: str | None = None
    """The released WebRouter compared against; the newest on PyPI when unset. OtherWebRouterInstalled unless it's the
    installed one."""
    release: Path
    cache: Path
    results: str | None = None
    """Where to upload the folder, into a folder of its own named by the model's sha256."""


class PairedAnswer(Answer):
    """An answer the rule can use: on the board's 0-1 quality, with a known cost."""

    quality: float = Field(ge=0, le=1)
    cost_usd: float = Field(ge=0, allow_inf_nan=False)
    latency_s: float = Field(ge=0, allow_inf_nan=False)


class AnsweredPair(Pair):
    """A row of a ``[depth_check].pairs`` file."""

    search: PairedAnswer
    research: PairedAnswer


class Change(Record):
    """What a question's answer is worth under each model, on average, and whether the new one's stays in its limit."""

    new: float
    released: float
    diff: PairedDiff
    """New minus released, over the same questions."""
    limit: float
    """The largest change for the worse the interval may reach, in the same unit."""
    passed: bool


class Changes(Record):
    """The rule's three comparisons."""

    quality: Change
    cost_usd: Change
    latency_s: Change

    @property
    def passed(self) -> bool:
        """All three stay in their limits."""
        return self.quality.passed and self.cost_usd.passed and self.latency_s.passed


class LabelAccuracy(Record):
    """How often each model picks the tool a question was written for: reported, never part of the rule."""

    set: str
    new: float
    released: float
    diff: PairedDiff


class DepthCheck(Record):
    """``depth_check.json``."""

    schema_version: int = 1
    sha256: str
    """The new model's stage2.json."""
    trained_at: date
    baseline: str
    """The released WebRouter, which is also the installed one that did the routing."""
    baseline_sha256: str
    """The released model's stage2.json."""
    release_sha256: str
    """The release file the limits were read from."""
    datasets_manifest_sha256: str
    pairs: dict[str, str]
    """The files of judged answers, with their sha256."""
    n: int
    rerouted: int
    """The questions the two models send to different tools: only these can differ."""
    quality: Change
    cost_usd: Change
    latency_s: Change
    passed: bool
    """All three stay in their limits."""
    labels: LabelAccuracy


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


def answered_pairs(inputs: Sequence[TrainingInput]) -> list[AnsweredPair]:
    """The files' rows; UnreadableTrainingRow for a bad row, or a question given twice, whatever its ids: each question
    counts once in the intervals."""
    pairs: dict[str, AnsweredPair] = {}
    questions: set[str] = set()
    for source in inputs:
        for number, line in read_lines(source):
            pair = parse_row(line, source.path, number, AnsweredPair)
            question = same_question(pair.query)
            repeated = {"prompt_id": pair.prompt_id in pairs, "query": question in questions}
            if field := next((name for name, seen in repeated.items() if seen), None):
                raise UnreadableTrainingRow(path=str(source.path), line=number, field=field, error_type="duplicate")
            pairs[pair.prompt_id] = pair
            questions.add(question)
    if not pairs:
        raise NoRowsToScore("depth_check.pairs")
    return list(pairs.values())


def _picks(router: Routers, pairs: Sequence[AnsweredPair]) -> dict[str, Side]:
    return {pair.prompt_id: side(router.route(pair.query)["two_stage"]) for pair in pairs}


def _values(
    pairs: Sequence[AnsweredPair], picks: Mapping[str, Side], value: Callable[[PairedAnswer], float]
) -> dict[str, float]:
    return {
        pair.prompt_id: value(pair.research if picks[pair.prompt_id] == "research" else pair.search) for pair in pairs
    }


def _fall_within(
    limit: float, new: Mapping[str, float], released: Mapping[str, float], drawing: RouterE2ERelease
) -> Change:
    """The change, passed when its interval rules out a fall of ``limit``."""
    diff = paired_bootstrap(new, released, seed=drawing.seed, resamples=drawing.resamples)
    means = statistics.fmean(new.values()), statistics.fmean(released.values())
    return Change(new=means[0], released=means[1], diff=diff, limit=limit, passed=diff.ci95[0] > -limit)


def _rise_within(
    share: float, new: Mapping[str, float], released: Mapping[str, float], drawing: RouterE2ERelease
) -> Change:
    """The change, passed when its interval rules out a rise of ``share`` of the released mean."""
    diff = paired_bootstrap(new, released, seed=drawing.seed, resamples=drawing.resamples)
    means = statistics.fmean(new.values()), statistics.fmean(released.values())
    limit = share * means[1]
    return Change(new=means[0], released=means[1], diff=diff, limit=limit, passed=diff.ci95[1] < limit)


def rule_changes(
    pairs: Sequence[AnsweredPair],
    new: Mapping[str, Side],
    released: Mapping[str, Side],
    rule: DepthCheckRelease,
    drawing: RouterE2ERelease,
) -> Changes:
    """The rule's three comparisons, on the judged answers of the tools each model picks."""

    def both(value: Callable[[PairedAnswer], float]) -> tuple[dict[str, float], dict[str, float]]:
        return _values(pairs, new, value), _values(pairs, released, value)

    return Changes(
        quality=_fall_within(rule.max_quality_drop, *both(lambda answer: answer.quality), drawing),
        cost_usd=_rise_within(rule.max_cost_rise, *both(lambda answer: answer.cost_usd), drawing),
        latency_s=_rise_within(rule.max_latency_rise, *both(lambda answer: answer.latency_s), drawing),
    )


def _label_accuracy(
    labelled: LabelledSet, new: Routers, released: Routers, scoring: RouterEvalRelease
) -> LabelAccuracy:
    new_correct, released_correct = (
        {row.query: float(router.route(row.query)["two_stage"] == row.label) for row in labelled.rows}
        for router in (new, released)
    )
    return LabelAccuracy(
        set=labelled.name,
        new=statistics.fmean(new_correct.values()),
        released=statistics.fmean(released_correct.values()),
        diff=paired_bootstrap(new_correct, released_correct, seed=scoring.seed, resamples=scoring.resamples),
    )


def _refuse_another_webrouter(folder: Path, model: DepthModel, baseline: str) -> None:
    """OtherWebRouterInstalled unless the model was trained with, and ``baseline`` is, the installed WebRouter."""
    installed = web_router_version()
    if (trained_with := model.artifact.web_router_version) != installed:
        raise OtherWebRouterInstalled(f"the model in {folder}", trained_with, installed)
    if baseline != installed:
        instead = f", or compare with the installed one: --baseline {installed}"
        raise OtherWebRouterInstalled("the released one", baseline, installed, or_else=instead)


def _results_folder(results: str, model: DepthModel) -> str:
    return f"{results.rstrip('/')}/{model.sha256}"


def _save(request: CompareDepthRequest, model: DepthModel, check: DepthCheck, store: ObjectStore | None) -> str | None:
    """Write depth_check.json beside the model and upload both; where to, if anywhere. CandidateFileChanged when a
    build has replaced the model since it was read: the verdict isn't about that one."""
    uploaded = None if request.results is None else _results_folder(request.results, model)
    with candidate_lock(request.candidate):
        if read_depth_model(request.candidate) != model:
            raise CandidateFileChanged(str(request.candidate / STAGE2_FILE), "the compared model")
        write_atomically(request.candidate / DEPTH_CHECK_FILE, (check.model_dump_json(indent=2) + "\n").encode())
        if uploaded is not None:
            names = (CANDIDATE_FILE, STAGE2_FILE, DEPTH_CHECK_FILE)
            upload_folder(request.candidate, uploaded, store=store, names=names)
    return uploaded


def compare_depth(
    request: CompareDepthRequest, baselines: BaselineSource | None = None, store: ObjectStore | None = None
) -> CompareDepthOutcome:
    """Score both models on ``[depth_check]``'s judged answers and say whether the new one passes its rule."""
    release_bytes = read_release_bytes(request.release)
    release = parse_release(release_bytes, request.release)
    if release.depth_check is None or release.router_eval is None or release.tool_table is None:
        missing = next(name for name in ("depth_check", "router_eval", "tool_table") if getattr(release, name) is None)
        raise ReleaseTargetMissing(str(request.release), missing)
    rule, scoring = release.depth_check, release.router_eval
    model = read_depth_model(request.candidate)
    if request.results is not None:
        check_results_destination(request.candidate, _results_folder(request.results, model))
    baselines = baselines or PyPI()
    version = request.baseline or baselines.latest()
    _refuse_another_webrouter(request.candidate, model, version)
    with unusable_when_unreadable(request.candidate / STAGE2_FILE):
        new_model = checked_stage2(json.loads(model.data))
    baseline = baselines.fetch(version, request.cache / BASELINES)
    check_baseline_reads(baseline, [TOOL_TABLE_FILE, STAGE2_FILE])
    released = (baseline.data / STAGE2_FILE).read_bytes()
    dataset = fetch_dataset(
        request.datasets,
        cache=request.cache / "datasets",
        manifest_sha256=request.datasets_manifest_sha256,
        store=store,
    )
    answered = pinned_inputs(dataset, rule.pairs, "depth_check.pairs")
    pairs = answered_pairs(answered)
    inputs = pinned_inputs(dataset, scoring.sets[rule.set], f"router_eval.sets.{rule.set}")
    labelled = labelled_set(rule.set, inputs, release.tool_table.labels)
    table = checked_table(baseline.release, json.loads((baseline.data / TOOL_TABLE_FILE).read_bytes()))
    new_router, released_router = (
        Routers(table=table, depth=depth, browse=False) for depth in (new_model, checked_stage2(json.loads(released)))
    )

    new_picks, released_picks = _picks(new_router, pairs), _picks(released_router, pairs)
    changes = rule_changes(pairs, new_picks, released_picks, rule, release.router_e2e)
    check = DepthCheck(
        sha256=model.sha256,
        trained_at=model.artifact.trained_at,
        baseline=baseline.version,
        baseline_sha256=sha256_hex(released),
        release_sha256=sha256_hex(release_bytes),
        datasets_manifest_sha256=dataset.manifest_sha256,
        pairs={source.name: source.sha256 for source in answered},
        n=len(pairs),
        rerouted=sum(new_picks[key] != released_picks[key] for key in new_picks),
        quality=changes.quality,
        cost_usd=changes.cost_usd,
        latency_s=changes.latency_s,
        passed=changes.passed,
        labels=_label_accuracy(labelled, new_router, released_router, scoring),
    )
    uploaded = _save(request, model, check, store)
    return CompareDepthOutcome(file=request.candidate / DEPTH_CHECK_FILE, uploaded=uploaded, check=check)
