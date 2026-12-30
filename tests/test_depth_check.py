"""``router compare-depth``, and ``release run --depth-model``: the rule, the record, and the exact file shipped."""

import fcntl
import json
import os
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest
from web_router.routing.data_driven.table import checked_table

from tests.release_run_fakes import NEXT_DAY, attempt, written
from tests.release_run_targets_fakes import STAGE2, TOOL_TABLE, FullBaseline, StoredOutside, make_full_root
from tests.router_fakes import GOLDEN_TOOL_TABLE, write_jsonl, write_manifest
from tests.storage_fakes import MemoryStore
from webench.api.depth_check import AnsweredPair, Changes, CompareDepthRequest, DepthCheck, compare_depth, rule_changes
from webench.api.router_build import BuildToolTableRequest, build_stage2
from webench.cli.commands import depth_check_lines
from webench.errors import (
    BaselineCannotRead,
    CandidateFileChanged,
    CandidateFolderUnusable,
    DepthAndDepthModel,
    DepthModelOutdated,
    NoRowsToScore,
    OtherWebRouterInstalled,
    ReleaseInputsChanged,
    ReleaseTargetMissing,
    UnreadableRelease,
    UnreadableTrainingRow,
    UploadOntoItself,
)
from webench.hashing import file_sha256
from webench.release import DepthCheckRelease, RouterE2ERelease, parse_release
from webench.router.candidate import Candidate, write_candidate
from webench.router.e2e_models import Side
from webench.router.eval import pick_tool
from webench.validation.candidate_build import Baseline

PAIRS = "v2/pairs/pairs.jsonl"
RULE = f"""
[depth_check]
pairs = ["{PAIRS}"]
max_quality_drop = 0.02
max_cost_rise = 0.1
max_latency_rise = 0.1
set = "held"
"""
LIMITS = DepthCheckRelease(pairs=(PAIRS,), max_quality_drop=0.02, max_cost_rise=0.1, max_latency_rise=0.1, set="held")
INSTALLED = version("webrouter")
SAME = {"quality": 0.8, "cost_usd": 0.01, "latency_s": 10.0}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    make_full_root(tmp_path)
    release = (tmp_path / "release.toml").read_text()
    sets = '[router_eval.sets]\nheld = ["v2/held/kept.jsonl"]\n'
    assert "[router_eval.sets]" not in release
    (tmp_path / "release.toml").write_text(release + "\n" + sets + RULE)
    save_pairs(tmp_path, [pair(i) for i in range(40)])
    trained(tmp_path)
    return tmp_path


def trained(root: Path) -> None:
    build_stage2(
        root,
        BuildToolTableRequest(
            datasets=str(root / "data"), cache=root / ".cache", out=root / "depth", release=root / "release.toml"
        ),
    )


def pair(number: int, search: dict[str, float] = SAME, research: dict[str, float] = SAME) -> dict[str, Any]:
    sides = {"search": {**search, "fully_correct": True}, "research": {**research, "fully_correct": True}}
    return {"prompt_id": f"q{number}", "query": f"How tall is mountain {number}?", **sides}


def save_pairs(root: Path, rows: list[dict[str, Any]]) -> None:
    (root / "data" / PAIRS).parent.mkdir(exist_ok=True)
    write_jsonl(root / "data" / PAIRS, rows)
    names = [str(path.relative_to(root / "data")) for path in sorted((root / "data").rglob("*.jsonl"))]
    write_manifest(root / "data", names)


def model_that_always_says(tool: str, root: Path) -> bytes:
    model: dict[str, Any] = json.loads((root / "depth" / STAGE2).read_bytes())
    fixed = {"intercept": 50.0 if tool == "research" else -50.0, "onehot": {}, "terms": {}}
    return (json.dumps({**model, **fixed}) + "\n").encode()


def compared(root: Path, baselines: FullBaseline, **over: Any) -> DepthCheck:
    store = over.pop("store", None)
    fields: dict[str, Any] = {"candidate": root / "depth", "datasets": str(root / "data"), "cache": root / ".cache"}
    request = CompareDepthRequest.model_validate({**fields, "release": root / "release.toml", **over})
    return compare_depth(request, baselines, store).check


def shipping(stage2: bytes) -> FullBaseline:
    baseline = FullBaseline(latest=INSTALLED)
    baseline.served[STAGE2] = stage2
    return baseline


def replace_model(root: Path, data: bytes) -> None:
    (root / "depth" / STAGE2).write_bytes(data)
    index = root / "depth" / "candidate.json"
    record = json.loads(index.read_bytes())
    record["files"][STAGE2] = file_sha256(root / "depth" / STAGE2)
    index.write_text(json.dumps(record))


def test_the_released_model_compared_with_itself_passes_with_no_difference(root: Path) -> None:
    check = compared(root, shipping((root / "depth" / STAGE2).read_bytes()))
    changes = (check.quality, check.cost_usd, check.latency_s)
    assert [(change.diff.mean_diff, change.diff.ci95, change.passed) for change in changes] == [
        (0.0, (0.0, 0.0), True)
    ] * 3
    assert (check.passed, check.n, check.rerouted, check.labels.diff.mean_diff) == (True, 40, 0, 0.0)
    assert check.sha256 == check.baseline_sha256 == file_sha256(root / "depth" / STAGE2)
    assert check.release_sha256 == file_sha256(root / "release.toml")
    assert json.loads((root / "depth" / "depth_check.json").read_bytes()) == check.model_dump(mode="json")


def all_to_research(root: Path, search: dict[str, float], research: dict[str, float]) -> DepthCheck:
    save_pairs(root, [pair(i, search, research) for i in range(40)])
    trained(root)
    replace_model(root, model_that_always_says("research", root))
    return compared(root, shipping(model_that_always_says("search", root)))


def all_moved_to_research(rows: list[dict[str, Any]]) -> Changes:
    pairs = [AnsweredPair.model_validate(row) for row in rows]
    new: dict[str, Side] = {row.prompt_id: "research" for row in pairs}
    released: dict[str, Side] = {row.prompt_id: "search" for row in pairs}
    return rule_changes(pairs, new, released, LIMITS, RouterE2ERelease())


@pytest.mark.parametrize(
    ("research", "failing"),
    [
        ({"quality": 0.79, "cost_usd": 0.0109, "latency_s": 10.9}, []),
        ({"quality": 0.77}, ["quality"]),
        ({"quality": 0.9, "cost_usd": 0.0111}, ["cost_usd"]),
        ({"quality": 0.9, "latency_s": 11.1}, ["latency_s"]),
        ({"quality": 0.95, "cost_usd": 0.001, "latency_s": 1.0}, []),
    ],
    ids=["all-within", "worse-answers", "better-but-dearer", "better-but-slower", "better-cheaper-faster"],
)
def test_every_limit_must_hold(research: dict[str, float], failing: list[str]) -> None:
    changes = all_moved_to_research([pair(i, SAME, {**SAME, **research}) for i in range(40)])
    assert [name for name in ("quality", "cost_usd", "latency_s") if not getattr(changes, name).passed] == failing
    assert changes.passed == (not failing)


def test_a_drop_the_interval_cannot_rule_out_fails_though_its_mean_is_within() -> None:
    rows = [pair(i, SAME, {**SAME, "quality": 0.99 if i % 2 else 0.6}) for i in range(40)]
    quality = all_moved_to_research(rows).quality
    assert quality.diff.mean_diff == pytest.approx(-0.005)
    assert quality.diff.ci95[0] < -0.02 and not quality.passed


def test_a_question_both_models_send_to_the_same_tool_changes_nothing() -> None:
    pairs = [AnsweredPair.model_validate(pair(i, SAME, {**SAME, "quality": 0.0})) for i in range(4)]
    released: dict[str, Side] = {row.prompt_id: "search" for row in pairs}
    changes = rule_changes(pairs, {**released, "q0": "research"}, released, LIMITS, RouterE2ERelease())
    assert changes.quality.diff.mean_diff == pytest.approx(-0.2)
    assert changes.cost_usd.diff.mean_diff == changes.latency_s.diff.mean_diff == 0


def test_a_question_the_table_ranks_browse_first_for_is_asked_of_the_depth_model(root: Path) -> None:
    questions = [f"Find the tallest building in city {i}" for i in range(40)]
    table = checked_table("golden", json.loads(GOLDEN_TOOL_TABLE.read_bytes()))
    assert {pick_tool(table, question) for question in questions} == {"browse"}
    dearer = {**SAME, "cost_usd": 0.02}
    save_pairs(root, [{**pair(i, SAME, dearer), "query": question} for i, question in enumerate(questions)])
    trained(root)
    replace_model(root, model_that_always_says("research", root))
    check = compared(root, shipping(model_that_always_says("search", root)))
    assert (check.rerouted, check.cost_usd.passed) == (40, False)


def test_label_accuracy_is_reported_and_decides_nothing(root: Path) -> None:
    rows = [{"query": f"How tall is mountain {i}?", "tool": "search"} for i in range(40)]
    rows += [{"query": f"Compare every study on topic {i}", "tool": "research"} for i in range(10)]
    write_jsonl(root / "data" / "v2" / "held" / "kept.jsonl", rows)
    check = all_to_research(root, SAME, SAME)
    assert (check.labels.new, check.labels.released, check.labels.diff.n) == (0.2, 0.8, 50)
    assert check.labels.diff.ci95[1] < 0 and check.passed


@pytest.mark.parametrize(
    ("rows", "field"),
    [
        ([pair(1), pair(1)], "prompt_id"),
        ([pair(1), {**pair(2), "query": "how tall is  mountain 1"}], "query"),
        ([pair(1, {**SAME, "quality": 80.0})], "search.quality"),
        ([pair(1, SAME, {"quality": 0.8, "latency_s": 1.0})], "research.cost_usd"),
    ],
    ids=["an-id-twice", "a-question-under-two-ids", "quality-on-0-100", "no-cost"],
)
def test_an_answer_the_rule_cannot_use_is_refused(root: Path, rows: list[dict[str, Any]], field: str) -> None:
    save_pairs(root, rows)
    trained(root)
    with pytest.raises(UnreadableTrainingRow, match=field):
        compared(root, FullBaseline(latest=INSTALLED))


def test_a_dataset_with_no_answers_is_refused(root: Path) -> None:
    save_pairs(root, [])
    trained(root)
    with pytest.raises(NoRowsToScore, match="depth_check.pairs"):
        compared(root, FullBaseline(latest=INSTALLED))


def test_the_command_prints_each_limit_and_the_verdict(root: Path) -> None:
    lines = depth_check_lines(all_to_research(root, SAME, {**SAME, "cost_usd": 0.02}))
    assert [line.rsplit(": ", 1)[-1] for line in lines[1:4]] == ["passes", "fails", "passes"]
    assert "not part of the rule" in lines[4]
    assert lines[-1] == "the model fails"


def test_results_get_the_model_under_its_own_sha256(root: Path) -> None:
    store = MemoryStore()
    check = compared(root, shipping((root / "depth" / STAGE2).read_bytes()), store=store, results="s3://bucket/models")
    folder = f"models/{check.sha256}"
    names = {key for _, key in store.objects}
    assert names == {f"{folder}/{name}" for name in (STAGE2, "candidate.json", "depth_check.json", "index.json")}


class RebuiltMeanwhile(FullBaseline):
    """A baseline during whose download a build replaces the candidate's model."""

    def __init__(self, root: Path) -> None:
        super().__init__(latest=INSTALLED)
        self.root = root
        self.served[STAGE2] = (root / "depth" / STAGE2).read_bytes()

    def fetch(self, version: str, cache: Path) -> Baseline:
        replace_model(self.root, model_that_always_says("research", self.root))
        return super().fetch(version, cache)


def test_a_model_rebuilt_during_the_comparison_gets_no_verdict_and_no_upload(root: Path) -> None:
    store = MemoryStore()
    with pytest.raises(CandidateFileChanged, match=STAGE2):
        compared(root, RebuiltMeanwhile(root), store=store, results="s3://bucket/models")
    assert not (root / "depth" / "depth_check.json").exists()
    assert store.written == store.deleted == []


def is_locked(folder: Path) -> bool:
    directory = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(directory)
    return False


class LockedFolderStore(MemoryStore):
    """A store that records whether ``folder`` was locked at each put."""

    def __init__(self, folder: Path) -> None:
        super().__init__()
        self.folder = folder
        self.locked: list[bool] = []

    def put(self, bucket: str, key: str, data: bytes) -> None:
        self.locked.append(is_locked(self.folder))
        super().put(bucket, key, data)


def test_no_build_can_change_the_folder_while_it_is_uploaded(root: Path) -> None:
    store = LockedFolderStore(root / "depth")
    compared(root, shipping((root / "depth" / STAGE2).read_bytes()), store=store, results="s3://bucket/models")
    assert store.locked == [True] * 4


def test_a_changed_model_file_is_refused(root: Path) -> None:
    (root / "depth" / STAGE2).write_bytes(b"{}")
    with pytest.raises(CandidateFolderUnusable, match="not the file"):
        compared(root, FullBaseline(latest=INSTALLED))


def test_a_model_the_installed_webrouter_cannot_read_is_refused(root: Path) -> None:
    replace_model(root, b"{}")
    with pytest.raises(CandidateFolderUnusable, match="can't read it"):
        compared(root, FullBaseline(latest=INSTALLED))


@pytest.mark.parametrize(
    ("newest", "named", "refused"),
    [("9.9.9", None, "9.9.9"), (INSTALLED, "0.18.0", "0.18.0")],
    ids=["the-newest", "one-named"],
)
def test_a_baseline_that_is_not_the_installed_webrouter_is_refused_before_it_is_fetched(
    root: Path, newest: str, named: str | None, refused: str
) -> None:
    baselines = FullBaseline(latest=newest)
    with pytest.raises(OtherWebRouterInstalled, match=f"{refused}.*{INSTALLED}"):
        compared(root, baselines, baseline=named)
    assert baselines.fetched == []


def test_the_installed_webrouter_can_be_named_when_a_newer_one_is_out(root: Path) -> None:
    assert compared(root, FullBaseline(latest="9.9.9"), baseline=INSTALLED).baseline == INSTALLED


def test_a_newer_release_than_the_installed_one_says_how_to_compare_with_the_installed_one(root: Path) -> None:
    with pytest.raises(OtherWebRouterInstalled, match=f"--baseline {INSTALLED}"):
        compared(root, FullBaseline(latest="9.9.9"))


def test_a_model_compared_in_its_own_results_folder_is_refused_before_any_download(root: Path) -> None:
    models = root / "models"
    model = (root / "depth" / STAGE2).read_bytes()
    stored = models / compared(root, shipping(model), results=str(models)).sha256
    verdict = (stored / "depth_check.json").read_bytes()
    baselines = shipping(model)
    with pytest.raises(UploadOntoItself):
        compared(root, baselines, candidate=stored, results=str(models), datasets_manifest_sha256=None)
    assert baselines.fetched == []
    assert (stored / "depth_check.json").read_bytes() == verdict


def test_a_model_trained_with_another_webrouter_is_refused(root: Path) -> None:
    index = root / "depth" / "candidate.json"
    record = json.loads(index.read_bytes())
    record["artifacts"]["stage2"]["web_router_version"] = "0.18.0"
    index.write_text(json.dumps(record))
    with pytest.raises(OtherWebRouterInstalled, match=f"0.18.0.*{INSTALLED}"):
        compared(root, FullBaseline(latest=INSTALLED))


def test_a_baseline_without_a_depth_model_is_refused(root: Path) -> None:
    with pytest.raises(BaselineCannotRead):
        compared(root, FullBaseline(latest=INSTALLED, ships=(TOOL_TABLE,)))


def test_a_release_without_the_rule_is_refused(root: Path) -> None:
    release = root / "release.toml"
    release.write_text(release.read_text().replace(RULE, ""))
    with pytest.raises(ReleaseTargetMissing, match="depth_check"):
        compared(root, FullBaseline(latest=INSTALLED))


def test_the_rule_must_name_a_scored_set() -> None:
    with pytest.raises(UnreadableRelease, match="depth_check"):
        parse_release(RULE.encode(), Path("release.toml"))


def test_a_given_model_goes_into_the_candidate_byte_for_byte_with_its_own_date(root: Path) -> None:
    outside = StoredOutside(baseline=FullBaseline())
    outcome = attempt(root, outside, depth_model=root / "depth")
    record, given = written(root, "candidate/candidate.json"), written_model(root)
    assert outcome.result.result == "passed" and STAGE2 in outcome.result.replaced
    assert (root / "out" / "candidate" / STAGE2).read_bytes() == (root / "depth" / STAGE2).read_bytes()
    assert record["artifacts"]["stage2"] == given["artifacts"]["stage2"]
    assert written(root, "release_run.json")["inputs"]["depth_model"] == file_sha256(root / "depth" / STAGE2)


def test_a_given_model_is_written_under_the_candidate_folders_lock(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    locked: list[bool] = []

    def write(**fields: Any) -> Candidate:
        locked.append(is_locked(fields["folder"]))
        return write_candidate(**fields)

    monkeypatch.setattr("webench.api.release_build.write_candidate", write)
    attempt(root, StoredOutside(baseline=FullBaseline()), depth_model=root / "depth")
    assert locked == [True]


def written_model(root: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((root / "depth" / "candidate.json").read_bytes())
    return data


def test_a_resumed_run_keeps_the_given_model_and_refuses_another(root: Path) -> None:
    outside = StoredOutside(baseline=FullBaseline())
    stopped = attempt(root, outside, depth_model=root / "depth", max_usd=0.10)
    assert stopped.result.result == "incomplete"
    again = StoredOutside(day=NEXT_DAY, baseline=FullBaseline())
    assert attempt(root, again, depth_model=root / "depth").result.result == "passed"
    assert not set(outside.asked()) & set(again.asked())

    replace_model(root, model_that_always_says("research", root))
    with pytest.raises(ReleaseInputsChanged, match="depth_model"):
        attempt(root, StoredOutside(baseline=FullBaseline()), depth_model=root / "depth")


def test_a_model_trained_under_another_release_file_is_refused_before_the_folder_is_touched(root: Path) -> None:
    release = root / "release.toml"
    release.write_text(release.read_text() + "\n# another\n")
    with pytest.raises(DepthModelOutdated, match="release_file"):
        attempt(root, StoredOutside(baseline=FullBaseline()), depth_model=root / "depth")
    assert not (root / "out").exists()


def test_training_a_model_and_giving_one_is_refused(root: Path) -> None:
    with pytest.raises(DepthAndDepthModel):
        attempt(root, StoredOutside(baseline=FullBaseline()), depth=True, depth_model=root / "depth")


def test_a_run_without_a_given_model_records_none(root: Path) -> None:
    attempt(root, StoredOutside(baseline=FullBaseline()))
    assert "depth_model" not in written(root, "release_run.json")["inputs"]
