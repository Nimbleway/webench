"""`webench router build plan-tools`: the tool table and the candidate folder, from small synthetic inputs."""

import json
import os
import stat
import subprocess
import sys
import traceback
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from tests.router_fakes import (
    FEATURES,
    GOLDEN_RELEASE_TOML,
    GOLDEN_TOOL_TABLE,
    INPUT_FILES,
    LABELS,
    RELEASE_TOML,
    TRAINED_ROWS,
    row,
    write_datasets,
    write_golden_datasets,
    write_jsonl,
    write_manifest,
    write_release,
)
from tests.storage_fakes import MemoryStore, PutFailsStore
from webench import api
from webench.api.router_build import git_state
from webench.cli import __main__ as cli
from webench.errors import (
    CandidateFileChanged,
    DatasetFileMissing,
    InvalidLocation,
    MissingTrainingInput,
    NoTrainingRows,
    PinnedFileChanged,
    UnknownTrainingLabel,
    UnknownTrainingSource,
    UnreadableCandidate,
    UnreadableRelease,
    UnreadableTrainingRow,
    UploadOntoItself,
)
from webench.hashing import file_sha256
from webench.release import read_release
from webench.storage import fetch_dataset

ROOT = Path(__file__).resolve().parents[1]
TRAINED_AT = date(2026, 11, 24)


@pytest.fixture
def datasets(tmp_path: Path) -> Path:
    return write_datasets(tmp_path / "datasets")


@pytest.fixture
def release(tmp_path: Path) -> Path:
    return write_release(tmp_path / "release.toml")


def build(
    datasets: Path | str,
    out: Path,
    release: Path,
    trained_at: date | None = TRAINED_AT,
    store: MemoryStore | None = None,
    root: Path = ROOT,
    **options: Any,
) -> api.BuildOutcome:
    request = api.BuildToolTableRequest(
        datasets=str(datasets), cache=out.parent / "cache", out=out, release=release, trained_at=trained_at, **options
    )
    return api.build_tool_table(root, request, store=store)


def read_json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def test_excluded_sources_are_not_counted(datasets: Path, release: Path, tmp_path: Path) -> None:
    build(datasets, tmp_path / "out", release)
    table = read_json(tmp_path / "out" / "tool_table.json")
    assert "licensed_out" not in {source["name"] for source in table["sources"]}
    assert table["tables"][0][""][-1] == TRAINED_ROWS


def test_test_split_rows_and_disagreed_labels_are_not_counted(datasets: Path, release: Path, tmp_path: Path) -> None:
    build(datasets, tmp_path / "out", release)
    table = read_json(tmp_path / "out" / "tool_table.json")
    examples = {source["name"]: source["examples"] for source in table["sources"]}
    assert examples == {"alpha": 2, "beta": 2, "synthetic": 2}


def test_source_counts_sum_to_the_tables_request_count(datasets: Path, release: Path, tmp_path: Path) -> None:
    build(datasets, tmp_path / "out", release)
    table = read_json(tmp_path / "out" / "tool_table.json")
    requests = table["tables"][0][""][-1]
    assert sum(source["examples"] for source in table["sources"]) == requests
    assert sum(table["tables"][0][""][:-1]) == requests
    for depth_table in table["tables"]:
        assert sum(counts[-1] for counts in depth_table.values()) == requests


def test_every_depth_keys_on_that_many_feature_values(datasets: Path, release: Path, tmp_path: Path) -> None:
    build(datasets, tmp_path / "out", release)
    table = read_json(tmp_path / "out" / "tool_table.json")
    assert len(table["tables"]) == len(FEATURES) + 1
    for depth, depth_table in enumerate(table["tables"][1:], start=1):
        assert all(len(key.split("|")) == depth for key in depth_table)
        assert all(len(counts) == len(LABELS) + 1 for counts in depth_table.values())


def test_the_table_carries_the_release_settings(datasets: Path, release: Path, tmp_path: Path) -> None:
    build(datasets, tmp_path / "out", release)
    table = read_json(tmp_path / "out" / "tool_table.json")
    assert list(table) == ["version", "trained_at", "features", "labels", "min_count", "tables", "sources"]
    assert (table["version"], table["features"], table["labels"], table["min_count"]) == ("9.9.9", FEATURES, LABELS, 2)


def test_source_metadata_comes_from_the_release_over_the_rows(datasets: Path, release: Path, tmp_path: Path) -> None:
    build(datasets, tmp_path / "out", release)
    sources = {source["name"]: source for source in read_json(tmp_path / "out" / "tool_table.json")["sources"]}
    assert sources["alpha"] == {
        "name": "alpha",
        "version": "alpha v1",
        "url": "https://example.org/alpha",
        "license": "Apache-2.0",
        "examples": 2,
    }
    assert sources["beta"]["license"] == "MIT, per its card"


def test_sources_are_listed_most_examples_first_then_by_name(datasets: Path, release: Path, tmp_path: Path) -> None:
    build(datasets, tmp_path / "out", release)
    names = [source["name"] for source in read_json(tmp_path / "out" / "tool_table.json")["sources"]]
    assert names == ["alpha", "beta", "synthetic"]


def test_an_unknown_training_source_is_refused(datasets: Path, tmp_path: Path) -> None:
    without_beta = RELEASE_TOML.replace(
        '[tool_table.sources.beta]\nversion = "beta v2"\nlicense = "MIT, per its card"\n', ""
    )
    release = write_release(tmp_path / "release.toml", without_beta)
    with pytest.raises(UnknownTrainingSource, match="beta"):
        build(datasets, tmp_path / "out", release)
    assert not (tmp_path / "out" / "tool_table.json").exists()


def test_a_label_outside_the_release_labels_is_refused(datasets: Path, release: Path, tmp_path: Path) -> None:
    write_jsonl(datasets / "train_synthetic.jsonl", [{"query": "q", "vertical": "shop", "source": "synthetic"}])
    write_manifest(datasets)
    with pytest.raises(UnknownTrainingLabel, match=r"train_synthetic\.jsonl:1: vertical"):
        build(datasets, tmp_path / "out", release)


def test_trained_at_is_the_date_given(datasets: Path, release: Path, tmp_path: Path) -> None:
    build(datasets, tmp_path / "out", release)
    assert read_json(tmp_path / "out" / "tool_table.json")["trained_at"] == "2026-11-24"
    assert read_json(tmp_path / "out" / "candidate.json")["artifacts"]["tool_table"]["trained_at"] == "2026-11-24"


def test_trained_at_defaults_to_today(datasets: Path, release: Path, tmp_path: Path) -> None:
    build(datasets, tmp_path / "out", release, trained_at=None)
    assert read_json(tmp_path / "out" / "tool_table.json")["trained_at"] == date.today().isoformat()


def test_building_twice_writes_the_same_bytes(datasets: Path, release: Path, tmp_path: Path) -> None:
    build(datasets, tmp_path / "a", release)
    build(datasets, tmp_path / "b", release)
    assert (tmp_path / "a" / "tool_table.json").read_bytes() == (tmp_path / "b" / "tool_table.json").read_bytes()


def test_candidate_lists_only_its_artifacts_files_by_sha256(datasets: Path, release: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("not an artifact\n")
    build(datasets, out, release)
    candidate = read_json(out / "candidate.json")
    assert candidate["files"] == {"tool_table.json": file_sha256(out / "tool_table.json")}


def test_candidate_records_the_inputs_and_versions(datasets: Path, release: Path, tmp_path: Path) -> None:
    build(datasets, tmp_path / "out", release)
    candidate = read_json(tmp_path / "out" / "candidate.json")
    artifact = candidate["artifacts"]["tool_table"]
    assert candidate["schema_version"] == 2
    assert artifact["file"] == "tool_table.json"
    assert artifact["version"] == "9.9.9"
    assert artifact["inputs"] == {name: file_sha256(datasets / name) for name in INPUT_FILES}
    assert artifact["datasets_manifest_sha256"] == file_sha256(datasets / "manifest.toml")
    assert artifact["release_sha256"] == file_sha256(release)
    assert artifact["web_router_version"] == api.web_router_version()
    assert artifact["webench_commit"] is None or len(artifact["webench_commit"]) == 40
    assert artifact["webench_dirty"] in (None, True, False)


def test_rebuilding_keeps_the_candidates_other_artifacts(datasets: Path, release: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    build(datasets, out, release)
    candidate = read_json(out / "candidate.json")
    stage2 = candidate["artifacts"]["tool_table"] | {"file": "stage2.json"}
    (out / "stage2.json").write_text("{}\n")
    files = {"stage2.json": file_sha256(out / "stage2.json")}
    (out / "candidate.json").write_text(json.dumps(candidate | {"artifacts": {"stage2": stage2}, "files": files}))
    build(datasets, out, release)
    rebuilt = read_json(out / "candidate.json")
    assert set(rebuilt["artifacts"]) == {"stage2", "tool_table"}
    assert rebuilt["files"]["stage2.json"] == file_sha256(out / "stage2.json")


def test_an_input_the_manifest_does_not_pin_is_named(datasets: Path, release: Path, tmp_path: Path) -> None:
    write_manifest(datasets, ["train.jsonl"])
    with pytest.raises(MissingTrainingInput, match=r"train_synthetic\.jsonl"):
        build(datasets, tmp_path / "out", release)


def test_an_input_the_manifest_pins_but_the_folder_lacks_is_named(
    datasets: Path, release: Path, tmp_path: Path
) -> None:
    (datasets / "train_synthetic.jsonl").unlink()
    with pytest.raises(DatasetFileMissing, match=r"train_synthetic\.jsonl"):
        build(datasets, tmp_path / "out", release)


def test_release_rejects_unknown_keys(tmp_path: Path) -> None:
    release = write_release(
        tmp_path / "release.toml", RELEASE_TOML.replace("min_count = 2", "min_count = 2\nmin_rows = 3")
    )
    with pytest.raises(UnreadableRelease, match="min_rows"):
        read_release(release)


def test_release_rejects_a_feature_web_router_does_not_have(tmp_path: Path) -> None:
    release = write_release(tmp_path / "release.toml", RELEASE_TOML.replace('"ui_action"]', '"ui_action", "mood"]'))
    with pytest.raises(UnreadableRelease, match="mood"):
        read_release(release)


def test_a_missing_release_is_named(tmp_path: Path) -> None:
    with pytest.raises(UnreadableRelease, match=r"nowhere\.toml"):
        read_release(tmp_path / "nowhere.toml")


def test_the_repos_release_loads() -> None:
    tool_table = read_release(ROOT / "release.toml").tool_table
    assert tool_table is not None
    assert tool_table.excluded_sources == ("nq_open", "widesearch", "freshqa")
    assert not set(tool_table.excluded_sources) & set(tool_table.sources)


def test_cli_builds_into_the_out_folder(datasets: Path, release: Path, tmp_path: Path) -> None:
    argv = ["router", "build", "plan-tools", "--datasets", str(datasets), "--out", str(tmp_path / "out")]
    argv += ["--trained-at", "2026-11-24", "--release", str(release)]
    assert cli.run(argv, root=ROOT) == 0
    assert read_json(tmp_path / "out" / "tool_table.json")["trained_at"] == "2026-11-24"


def test_cli_names_a_missing_input_and_exits_2(
    datasets: Path, release: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (datasets / "train.jsonl").unlink()
    argv = [
        "router",
        "build",
        "plan-tools",
        "--datasets",
        str(datasets),
        "--out",
        str(tmp_path / "out"),
        "--release",
        str(release),
    ]
    assert cli.run(argv, root=ROOT) == 2
    assert "train.jsonl" in capsys.readouterr().err


def test_importing_the_cli_pulls_no_heavy_dependency() -> None:
    code = (
        "import sys, webench.cli.__main__; "
        "print(sorted({'pandas', 'numpy', 'sklearn', 'scipy', 'boto3'} & set(sys.modules)))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_the_golden_rows_build_exactly_these_bytes(tmp_path: Path) -> None:
    datasets = write_golden_datasets(tmp_path / "datasets")
    release = write_release(tmp_path / "release.toml", GOLDEN_RELEASE_TOML)
    build(datasets, tmp_path / "out", release)
    assert (tmp_path / "out" / "tool_table.json").read_bytes() == GOLDEN_TOOL_TABLE.read_bytes()


def test_a_candidate_with_a_schema_version_this_code_does_not_read_is_refused(
    datasets: Path, release: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    build(datasets, out, release)
    (out / "candidate.json").write_text(json.dumps(read_json(out / "candidate.json") | {"schema_version": 4}))
    with pytest.raises(UnreadableCandidate, match=r"schema_version 4.*schema_version 1, 2, 3"):
        build(datasets, out, release)


def test_inputs_and_release_are_read_as_utf8_whatever_the_locale(tmp_path: Path) -> None:
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    write_jsonl(datasets / "train.jsonl", [row("alpha", "search", "Où est le café le plus proche ?")])
    write_jsonl(datasets / "train_synthetic.jsonl", [])
    write_manifest(datasets)
    release = write_release(tmp_path / "release.toml", RELEASE_TOML.replace("alpha v1", "alpha v1 — été"))
    argv = ["router", "build", "plan-tools", "--datasets", str(datasets), "--out", str(tmp_path / "out")]
    argv += ["--release", str(release), "--cache", str(tmp_path / "cache")]
    env = os.environ | {"LC_ALL": "C", "LANG": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"}
    code = "import sys; from webench.cli import __main__ as cli; sys.exit(cli.run(sys.argv[1:]))"
    done = subprocess.run([sys.executable, "-c", code, *argv], capture_output=True, text=True, env=env, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    assert read_json(tmp_path / "out" / "tool_table.json")["sources"][0]["version"] == "alpha v1 — été"


def test_a_query_with_a_unicode_line_separator_is_one_row(datasets: Path, release: Path, tmp_path: Path) -> None:
    queries = ["first line\u2028second line", "page\x0cbreak", "next\x85line"]
    write_jsonl(datasets / "train_synthetic.jsonl", [row("alpha", "search", query) for query in queries])
    write_manifest(datasets)
    outcome = build(datasets, tmp_path / "out", release)
    assert outcome.requests == 4 + len(queries)


def test_no_kept_training_rows_is_a_named_error(datasets: Path, release: Path, tmp_path: Path) -> None:
    write_jsonl(datasets / "train.jsonl", [row("licensed_out", "search", "Who wrote Hamlet?")])
    write_jsonl(datasets / "train_synthetic.jsonl", [])
    write_manifest(datasets)
    with pytest.raises(NoTrainingRows, match=r"release\.toml"):
        build(datasets, tmp_path / "out", release)


def test_an_unreadable_row_is_named_by_file_line_and_field_without_its_content(
    datasets: Path, release: Path, tmp_path: Path
) -> None:
    rows = [row("alpha", "search", "fine"), {"query": "Jane Doe", "source": "alpha"}]
    write_jsonl(datasets / "train.jsonl", rows)
    write_manifest(datasets)
    with pytest.raises(UnreadableTrainingRow) as error:
        build(datasets, tmp_path / "out", release)
    message = str(error.value)
    assert "train.jsonl:2" in message and "vertical" in message and "missing" in message
    assert "Jane Doe" not in message


def test_a_row_that_is_not_json_is_named_without_its_content(datasets: Path, release: Path, tmp_path: Path) -> None:
    (datasets / "train.jsonl").write_text('{"query": "Jane Doe\n', encoding="utf-8")
    write_manifest(datasets)
    with pytest.raises(UnreadableTrainingRow, match=r"train\.jsonl:1") as error:
        build(datasets, tmp_path / "out", release)
    assert "Jane Doe" not in str(error.value)


def test_datasets_from_s3_build_the_same_table(datasets: Path, release: Path, tmp_path: Path) -> None:
    store = MemoryStore()
    for name in [*INPUT_FILES, "manifest.toml"]:
        store.put("bucket", f"v1/{name}", (datasets / name).read_bytes())
    build(datasets, tmp_path / "local", release)
    build("s3://bucket/v1", tmp_path / "remote", release, store=store)
    local, remote = (tmp_path / "local" / "tool_table.json"), (tmp_path / "remote" / "tool_table.json")
    assert local.read_bytes() == remote.read_bytes()


def test_a_datasets_manifest_sha256_that_differs_is_refused(datasets: Path, release: Path, tmp_path: Path) -> None:
    with pytest.raises(PinnedFileChanged, match=r"manifest\.toml"):
        build(datasets, tmp_path / "out", release, datasets_manifest_sha256="0" * 64)
    build(datasets, tmp_path / "out", release, datasets_manifest_sha256=file_sha256(datasets / "manifest.toml"))


def test_results_get_the_out_folder_with_its_index(datasets: Path, release: Path, tmp_path: Path) -> None:
    store = MemoryStore()
    build(datasets, tmp_path / "out", release, store=store, results="s3://bucket/candidates/c1")
    index = json.loads(store.get("bucket", "candidates/c1/index.json"))
    assert {entry["name"] for entry in index["files"]} == {"tool_table.json", "candidate.json"}
    uploaded = store.get("bucket", "candidates/c1/tool_table.json")
    assert uploaded == (tmp_path / "out" / "tool_table.json").read_bytes()


def test_a_failed_build_uploads_what_it_has_without_an_index(datasets: Path, release: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    store = MemoryStore()
    build(datasets, out, release, store=store, results="s3://bucket/c2")
    write_jsonl(datasets / "train.jsonl", [{"query": "q", "source": "alpha"}])
    write_manifest(datasets)
    with pytest.raises(UnreadableTrainingRow):
        build(datasets, out, release, store=store, results="s3://bucket/c2")
    assert ("bucket", "c2/candidate.json") in store.objects
    assert ("bucket", "c2/index.json") not in store.objects


def test_cli_uploads_results_to_a_local_folder(datasets: Path, release: Path, tmp_path: Path) -> None:
    argv = ["router", "build", "plan-tools", "--datasets", str(datasets), "--out", str(tmp_path / "out")]
    argv += ["--release", str(release), "--cache", str(tmp_path / "cache"), "--results", str(tmp_path / "results")]
    argv += ["--datasets-manifest-sha256", file_sha256(datasets / "manifest.toml")]
    assert cli.run(argv, root=ROOT) == 0
    assert (tmp_path / "results" / "tool_table.json").read_bytes() == (
        tmp_path / "out" / "tool_table.json"
    ).read_bytes()
    assert (tmp_path / "results" / "index.json").is_file()


def test_an_artifact_whose_file_is_gone_is_dropped(datasets: Path, release: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    build(datasets, out, release)
    candidate = read_json(out / "candidate.json")
    stage2 = candidate["artifacts"]["tool_table"] | {"file": "stage2.json"}
    stage_file = out / "stage2.json"
    stage_file.write_text("{}\n")
    files = {"stage2.json": file_sha256(stage_file)}
    (out / "candidate.json").write_text(json.dumps(candidate | {"artifacts": {"stage2": stage2}, "files": files}))
    stage_file.unlink()
    build(datasets, out, release)
    assert set(read_json(out / "candidate.json")["artifacts"]) == {"tool_table"}


def test_files_are_replaced_whole_and_candidate_json_last(
    datasets: Path, release: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replaced: list[str] = []
    real_replace = os.replace

    def recording_replace(source: Any, target: Any) -> None:
        replaced.append(Path(target).name)
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", recording_replace)
    out = tmp_path / "out"
    build(datasets, out, release)
    assert replaced == ["tool_table.json", "candidate.json"]
    assert sorted(path.name for path in out.iterdir()) == ["candidate.json", "tool_table.json"]


def _git(folder: Path, *args: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "-C", str(folder), *identity, *args], check=True, capture_output=True)


def test_git_state_records_the_commit_and_whether_the_tree_is_dirty(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "a")
    commit, dirty = git_state(tmp_path)
    assert commit is not None and len(commit) == 40 and dirty is False
    (tmp_path / "a.txt").write_text("changed")
    assert git_state(tmp_path) == (commit, True)


def test_git_state_is_unknown_when_the_git_root_is_not_webenchs_own(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "webench").mkdir()
    (tmp_path / "webench" / "a.txt").write_text("a")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "a")
    assert git_state(tmp_path / "webench") == (None, None)


def test_git_state_is_unknown_outside_git(tmp_path: Path) -> None:
    assert git_state(tmp_path) == (None, None)


def _committed_repo(folder: Path) -> Path:
    folder.mkdir(exist_ok=True)
    _git(folder, "init", "-q")
    (folder / "a.txt").write_text("a")
    _git(folder, "add", "a.txt")
    _git(folder, "commit", "-q", "-m", "a")
    return folder


def test_git_state_ignores_untracked_files(tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path)
    (repo / "untracked.txt").write_text("new")
    commit, dirty = git_state(repo)
    assert commit is not None and dirty is False


def test_building_into_a_clean_checkout_records_it_clean(datasets: Path, release: Path, tmp_path: Path) -> None:
    repo = _committed_repo(tmp_path / "repo")
    build(datasets, repo / "out", release, root=repo)
    artifact = read_json(repo / "out" / "candidate.json")["artifacts"]["tool_table"]
    assert artifact["webench_dirty"] is False and len(artifact["webench_commit"]) == 40


def test_git_state_is_unknown_when_git_does_not_answer_in_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts: list[float | None] = []

    def hanging_run(*args: Any, timeout: float | None = None, **kwargs: Any) -> None:
        timeouts.append(timeout)
        raise subprocess.TimeoutExpired(cmd="git", timeout=timeout or 0)

    monkeypatch.setattr(subprocess, "run", hanging_run)
    assert git_state(tmp_path) == (None, None)
    assert timeouts and all(timeout is not None for timeout in timeouts)


def test_a_failed_build_removes_a_stale_index_from_the_results(datasets: Path, tmp_path: Path) -> None:
    release = write_release(tmp_path / "release.toml", RELEASE_TOML.replace('version = "beta v2"\n', ""))
    store = MemoryStore()
    store.objects[("bucket", "c2/index.json")] = b'{"files": []}'
    with pytest.raises(UnreadableRelease):
        build(datasets, tmp_path / "out", release, store=store, results="s3://bucket/c2")
    assert ("bucket", "c2/index.json") not in store.objects


@pytest.mark.parametrize("inside", ["", "sub"])
def test_results_inside_the_out_folder_are_refused_before_building(
    inside: str, datasets: Path, release: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    with pytest.raises(UploadOntoItself):
        build(datasets, out, release, results=str(out / inside))
    assert not (out / "tool_table.json").exists()


def test_results_at_an_invalid_location_are_refused_before_building(
    datasets: Path, release: Path, tmp_path: Path
) -> None:
    with pytest.raises(InvalidLocation, match="gs://"):
        build(datasets, tmp_path / "out", release, results="gs://bucket/c")
    assert not (tmp_path / "out" / "tool_table.json").exists()


def test_when_the_upload_also_fails_the_build_error_is_raised(datasets: Path, release: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    build(datasets, out, release)
    write_jsonl(datasets / "train.jsonl", [{"query": "q", "source": "alpha"}])
    write_manifest(datasets)
    store = PutFailsStore(failing_key="c/candidate.json")
    with pytest.raises(UnreadableTrainingRow) as error:
        build(datasets, out, release, store=store, results="s3://bucket/c")
    assert any("c/candidate.json" in note for note in error.value.__notes__)


def test_results_get_only_the_candidate_and_its_files(datasets: Path, release: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / ".env").write_text("NOT_UPLOADED=1\n")
    (out / "notes.txt").write_text("not an artifact\n")
    store = MemoryStore()
    build(datasets, out, release, store=store, results="s3://bucket/c")
    assert sorted(key for _, key in store.objects) == ["c/candidate.json", "c/index.json", "c/tool_table.json"]


def test_rebuilding_refuses_another_artifacts_changed_file(datasets: Path, release: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    build(datasets, out, release)
    candidate = read_json(out / "candidate.json")
    stage2 = candidate["artifacts"]["tool_table"] | {"file": "stage2.json"}
    (out / "stage2.json").write_text("{}\n")
    files = {"stage2.json": file_sha256(out / "stage2.json")}
    (out / "candidate.json").write_text(json.dumps(candidate | {"artifacts": {"stage2": stage2}, "files": files}))
    (out / "stage2.json").write_text('{"changed": true}\n')
    with pytest.raises(CandidateFileChanged, match=r"stage2\.json.*stage2"):
        build(datasets, out, release)
    assert read_json(out / "candidate.json")["files"]["stage2.json"] == files["stage2.json"]


SENTINEL = "Jane Doe 555-0100"


def _every_text(error: BaseException) -> str:
    texts = list(traceback.format_exception(error))
    link: BaseException | None = error
    while link is not None:
        texts += [str(link), repr(link), *map(repr, link.args), *getattr(link, "__notes__", [])]
        link = link.__cause__ or link.__context__
    return "\n".join(texts)


@pytest.mark.parametrize(
    "line",
    [
        '{"query": "' + SENTINEL + '", "source": "alpha"}',
        '{"query": "' + SENTINEL + '", "vertical": 7, "source": "alpha"}',
        '{"query": "' + SENTINEL + '"',
        '["' + SENTINEL + '"]',
    ],
)
def test_an_unreadable_row_carries_none_of_its_content(
    line: str, datasets: Path, release: Path, tmp_path: Path
) -> None:
    (datasets / "train.jsonl").write_text(line + "\n", encoding="utf-8")
    write_manifest(datasets)
    with pytest.raises(UnreadableTrainingRow, match=r"train\.jsonl:1") as error:
        build(datasets, tmp_path / "out", release)
    assert SENTINEL not in _every_text(error.value)
    assert error.value.__context__ is None


def test_an_unknown_label_carries_none_of_the_rows_content(datasets: Path, release: Path, tmp_path: Path) -> None:
    write_jsonl(datasets / "train.jsonl", [row("alpha", "search", "fine"), row("alpha", SENTINEL, "query")])
    write_manifest(datasets)
    with pytest.raises(UnknownTrainingLabel, match=r"train\.jsonl:2: vertical") as error:
        build(datasets, tmp_path / "out", release)
    assert SENTINEL not in _every_text(error.value)


def test_a_row_that_is_not_utf8_is_named_by_line_without_its_content(
    datasets: Path, release: Path, tmp_path: Path
) -> None:
    content = b'{"query": "fine", "vertical": "search", "source": "alpha"}\n{"query": "' + SENTINEL.encode()
    (datasets / "train.jsonl").write_bytes(content + b'\xff"}\n')
    write_manifest(datasets)
    with pytest.raises(UnreadableTrainingRow, match=r"train\.jsonl:2: row: invalid_utf8") as error:
        build(datasets, tmp_path / "out", release)
    assert SENTINEL not in _every_text(error.value)


def _cli_build(datasets: Path, release: Path, out: Path) -> int:
    argv = ["router", "build", "plan-tools", "--datasets", str(datasets), "--out", str(out), "--release", str(release)]
    return cli.run(argv, root=ROOT)


def test_cli_exits_2_on_an_input_that_is_not_utf8(datasets: Path, release: Path, tmp_path: Path) -> None:
    (datasets / "train.jsonl").write_bytes(b"\xff\n")
    write_manifest(datasets)
    assert _cli_build(datasets, release, tmp_path / "out") == 2


def test_cli_exits_2_on_a_release_that_is_a_directory(
    datasets: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _cli_build(datasets, tmp_path, tmp_path / "out") == 2
    assert "directory" in capsys.readouterr().err


def test_cli_exits_2_on_a_release_that_is_not_utf8(
    datasets: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    release = tmp_path / "release.toml"
    release.write_bytes(RELEASE_TOML.replace("alpha v1", "alpha v1 caf\xe9").encode("latin-1"))
    assert _cli_build(datasets, release, tmp_path / "out") == 2
    assert "UTF-8" in capsys.readouterr().err


def test_release_rejects_a_label_web_router_has_no_tool_for(tmp_path: Path) -> None:
    release = write_release(tmp_path / "release.toml", RELEASE_TOML.replace('"browse"]', '"browse", "shop"]'))
    with pytest.raises(UnreadableRelease, match="shop"):
        read_release(release)


@pytest.mark.parametrize(
    ("key", "duplicated"),
    [
        ("labels", 'labels = ["search", "extract", "research", "browse", "search"]'),
        ("features", 'features = ["verb", "url_target", "plural", "kw_research", "ui_action", "verb"]'),
        ("inputs", 'inputs = ["train.jsonl", "train_synthetic.jsonl", "train.jsonl"]'),
    ],
)
def test_release_rejects_a_duplicate(key: str, duplicated: str, tmp_path: Path) -> None:
    lines = [duplicated if line.startswith(f"{key} = ") else line for line in RELEASE_TOML.splitlines()]
    release = write_release(tmp_path / "release.toml", "\n".join(lines) + "\n")
    with pytest.raises(UnreadableRelease, match=rf"{key}.*twice"):
        read_release(release)


def test_a_row_both_benchmark_and_extra_counts_once(datasets: Path, release: Path, tmp_path: Path) -> None:
    write_jsonl(datasets / "train_synthetic.jsonl", [row("synthetic", "search", "How tall is the Eiffel tower?")])
    write_manifest(datasets)
    build(datasets, tmp_path / "out", release)
    sources = read_json(tmp_path / "out" / "tool_table.json")["sources"]
    assert {source["name"]: source["examples"] for source in sources}["synthetic"] == 1


def test_sources_with_equal_examples_are_ordered_by_name_not_first_appearance(
    datasets: Path, release: Path, tmp_path: Path
) -> None:
    rows = [
        row("synthetic", "search", "How tall is the Eiffel tower?"),
        row("beta", "search", "Who painted the Mona Lisa?"),
        row("alpha", "search", "What is the tallest mountain in Europe?"),
        row("alpha", "research", "Write a report comparing the top 10 electric cars"),
    ]
    write_jsonl(datasets / "train.jsonl", rows)
    write_jsonl(datasets / "train_synthetic.jsonl", [])
    write_manifest(datasets)
    build(datasets, tmp_path / "out", release)
    names = [source["name"] for source in read_json(tmp_path / "out" / "tool_table.json")["sources"]]
    assert names == ["alpha", "beta", "synthetic"]


def test_candidate_records_only_the_inputs_not_every_pinned_file(datasets: Path, release: Path, tmp_path: Path) -> None:
    (datasets / "notes.txt").write_text("pinned, not an input\n")
    write_manifest(datasets, [*INPUT_FILES, "notes.txt"])
    build(datasets, tmp_path / "out", release)
    assert list(read_json(tmp_path / "out" / "candidate.json")["artifacts"]["tool_table"]["inputs"]) == INPUT_FILES


def test_written_files_get_the_umasks_mode(datasets: Path, release: Path, tmp_path: Path) -> None:
    previous = os.umask(0o022)
    try:
        build(datasets, tmp_path / "out", release)
    finally:
        os.umask(previous)
    for name in ("tool_table.json", "candidate.json"):
        assert stat.S_IMODE((tmp_path / "out" / name).stat().st_mode) == 0o644


def test_the_release_sha256_is_of_the_bytes_that_were_parsed(
    datasets: Path, release: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parsed = file_sha256(release)
    real_fetch = fetch_dataset

    def fetch_then_edit_release(*args: Any, **kwargs: Any) -> Any:
        release.write_text(RELEASE_TOML + "# edited mid-build\n", encoding="utf-8")
        return real_fetch(*args, **kwargs)

    monkeypatch.setattr("webench.api.router_build.fetch_dataset", fetch_then_edit_release)
    build(datasets, tmp_path / "out", release)
    assert read_json(tmp_path / "out" / "candidate.json")["artifacts"]["tool_table"]["release_sha256"] == parsed


def test_an_input_changed_after_its_check_is_refused(
    datasets: Path, release: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_fetch = fetch_dataset

    def fetch_then_edit_input(*args: Any, **kwargs: Any) -> Any:
        dataset = real_fetch(*args, **kwargs)
        write_jsonl(datasets / "train.jsonl", [row("alpha", "search", "edited mid-build")])
        return dataset

    monkeypatch.setattr("webench.api.router_build.fetch_dataset", fetch_then_edit_input)
    with pytest.raises(PinnedFileChanged, match=r"train\.jsonl"):
        build(datasets, tmp_path / "out", release)
