"""``router compare-depth``, and ``release run --depth-model``: the rule, the record, and the exact file shipped."""

import json
from pathlib import Path
from typing import Any

import pytest

from tests.release_run_fakes import NEXT_DAY, attempt, written
from tests.release_run_targets_fakes import STAGE2, TOOL_TABLE, FullBaseline, StoredOutside, make_full_root
from tests.router_fakes import write_jsonl
from tests.storage_fakes import MemoryStore
from webench.api.depth_check import CompareDepthRequest, DepthCheck, compare_depth
from webench.api.router_build import BuildToolTableRequest, build_stage2
from webench.errors import (
    BaselineCannotRead,
    CandidateFolderUnusable,
    DepthAndDepthModel,
    DepthModelOutdated,
    ReleaseInputsChanged,
    ReleaseTargetMissing,
    UnreadableRelease,
)
from webench.hashing import file_sha256
from webench.release import parse_release

RULE = '\n[depth_check]\nset = "held"\nmax_drop = 0.02\n'


@pytest.fixture
def root(tmp_path: Path) -> Path:
    make_full_root(tmp_path)
    release = (tmp_path / "release.toml").read_text()
    sets = '[router_eval.sets]\nheld = ["v2/held/kept.jsonl"]\n'
    assert "[router_eval.sets]" not in release
    (tmp_path / "release.toml").write_text(release + "\n" + sets + RULE)
    trained(tmp_path)
    return tmp_path


def trained(root: Path) -> None:
    build_stage2(
        root,
        BuildToolTableRequest(
            datasets=str(root / "data"), cache=root / ".cache", out=root / "depth", release=root / "release.toml"
        ),
    )


def model_that_always_says(tool: str, root: Path) -> bytes:
    model: dict[str, Any] = json.loads((root / "depth" / STAGE2).read_bytes())
    fixed = {"intercept": 50.0 if tool == "research" else -50.0, "onehot": {}, "terms": {}}
    return (json.dumps({**model, **fixed}) + "\n").encode()


def compared(root: Path, baseline: FullBaseline, **over: Any) -> DepthCheck:
    store = over.pop("store", None)
    fields: dict[str, Any] = {"candidate": root / "depth", "datasets": str(root / "data"), "cache": root / ".cache"}
    request = CompareDepthRequest.model_validate({**fields, "release": root / "release.toml", **over})
    return compare_depth(request, baseline, store).check


def shipping(stage2: bytes) -> FullBaseline:
    baseline = FullBaseline()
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
    assert (check.diff.mean_diff, check.diff.ci95, check.passed) == (0.0, (0.0, 0.0), True)
    assert check.sha256 == check.baseline_sha256 == file_sha256(root / "depth" / STAGE2)
    assert json.loads((root / "depth" / "depth_check.json").read_bytes()) == check.model_dump(mode="json")


def test_a_drop_the_interval_cannot_rule_out_fails_and_a_wider_limit_passes_it(root: Path) -> None:
    rows = [{"query": f"How tall is mountain {i}?", "tool": "search"} for i in range(40)]
    rows += [{"query": f"Compare every study on topic {i}", "tool": "research"} for i in range(10)]
    write_jsonl(root / "data" / "v2" / "held" / "kept.jsonl", rows)
    pin_again(root)
    trained(root)
    search, research = (model_that_always_says(tool, root) for tool in ("search", "research"))
    replace_model(root, research)
    worse = compared(root, shipping(search))
    assert (worse.accuracy, worse.baseline_accuracy, worse.n) == (0.2, 0.8, 50)
    assert worse.diff.ci95[1] < 0 and not worse.passed

    replace_model(root, search)
    assert compared(root, shipping(research)).passed

    replace_model(root, research)
    release = root / "release.toml"
    release.write_text(release.read_text().replace("max_drop = 0.02", "max_drop = 0.99"))
    assert compared(root, shipping(search)).passed


def pin_again(root: Path) -> None:
    from tests.router_fakes import write_manifest

    names = [str(path.relative_to(root / "data")) for path in sorted((root / "data").rglob("*.jsonl"))]
    write_manifest(root / "data", names)


def test_results_get_the_model_under_its_own_sha256(root: Path) -> None:
    store = MemoryStore()
    check = compared(root, shipping((root / "depth" / STAGE2).read_bytes()), store=store, results="s3://bucket/models")
    folder = f"models/{check.sha256}"
    names = {key for _, key in store.objects}
    assert names == {f"{folder}/{name}" for name in (STAGE2, "candidate.json", "depth_check.json", "index.json")}


def test_a_changed_model_file_is_refused(root: Path) -> None:
    (root / "depth" / STAGE2).write_bytes(b"{}")
    with pytest.raises(CandidateFolderUnusable, match="not the file"):
        compared(root, FullBaseline())


def test_a_baseline_without_a_depth_model_is_refused(root: Path) -> None:
    with pytest.raises(BaselineCannotRead):
        compared(root, FullBaseline(ships=(TOOL_TABLE,)))


def test_a_release_without_the_rule_is_refused(root: Path) -> None:
    release = root / "release.toml"
    release.write_text(release.read_text().replace(RULE, ""))
    with pytest.raises(ReleaseTargetMissing, match="depth_check"):
        compared(root, FullBaseline())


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
