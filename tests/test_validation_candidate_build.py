"""Building the candidate WebRouter from a candidate folder over a baseline release, with a fake PyPI and wheel
builder."""

import importlib.resources
import json
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from typing import Any

import pytest
from webrouter_data_driven import table as web_router_table

from tests.storage_fakes import MemoryStore
from tests.validation_fakes import (
    GOLDEN_TABLE,
    SHIPPED,
    FakeBaseline,
    FakePyPI,
    FakeWheels,
    candidate_folder,
    ports,
    webrouter_sdist,
)
from webench.errors import (
    BaselineCannotRead,
    BaselineIgnoresArrivals,
    BaselineUnavailable,
    CandidateBuildFailed,
    CandidateFolderUnusable,
    IdenticalCandidate,
    UploadedFileChanged,
    UploadedFolderNotFinished,
)
from webench.hashing import file_sha256, sha256_hex
from webench.storage import upload_folder
from webench.validation import candidate_build, wheels
from webench.validation.candidate_build import (
    TABLES_PACKAGE,
    Baseline,
    BuiltCandidate,
    Package,
    build_candidate,
    record_candidate,
)
from webench.validation.pypi import PyPI


def build(tmp_path: Path, folder: Path | str, **over: Any) -> BuiltCandidate:
    wheels = over.pop("wheels", FakeWheels())
    baseline = FakeBaseline(**over.pop("baseline", {})).fetch("0.18.0", tmp_path / "baseline")
    fields: dict[str, Any] = {"cache": tmp_path / "cache", "allow_identical": False}
    fields |= {"ports": ports(wheels=wheels, store=over.pop("store", None))}
    return build_candidate(str(folder), baseline, **{**fields, **over})


def test_the_candidates_files_replace_the_baselines_and_the_manifest_names_their_sha256(tmp_path: Path) -> None:
    wheels = FakeWheels()
    built = build(tmp_path, candidate_folder(tmp_path / "candidate"), wheels=wheels)
    tree = wheels.last_tree()
    manifest = json.loads(tree["manifest.json"])
    golden = GOLDEN_TABLE.read_bytes()
    assert tree["tool_table.json"] == golden
    assert manifest["tool_table"]["sha256"] == sha256_hex(golden)
    assert (manifest["tool_table"]["version"], manifest["tool_table"]["requests"]) == ("0.0.1", 5)
    assert manifest["version"] == built.build.candidate_release
    assert built.build.replaced["tool_table.json"].old_sha256 == file_sha256(SHIPPED / "tool_table.json")
    assert built.build.replaced["tool_table.json"].new_sha256 == sha256_hex(golden)


def test_the_built_manifest_loads_in_the_routers_own_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wheels = FakeWheels()
    built = build(tmp_path, candidate_folder(tmp_path / "candidate"), wheels=wheels)
    package = tmp_path / "installed" / "webrouter_data_driven"
    (package / "data").mkdir(parents=True)
    for name, data in wheels.last_tree().items():
        (package / "data" / name).write_bytes(data)
    monkeypatch.setattr(importlib.resources, "files", lambda _: package)
    web_router_table.shipped_table.cache_clear()
    try:
        assert web_router_table.shipped_table().version == built.build.candidate_release
    finally:
        web_router_table.shipped_table.cache_clear()


def test_the_candidate_release_name_differs_from_the_baselines_and_is_the_same_for_the_same_files(
    tmp_path: Path,
) -> None:
    first = build(tmp_path, candidate_folder(tmp_path / "a"))
    again = build(tmp_path, candidate_folder(tmp_path / "b"))
    other = build(tmp_path, candidate_folder(tmp_path / "c", {"tool_table.json": GOLDEN_TABLE.read_bytes() + b"\n"}))
    assert first.build.base_release == "0.1.3"
    assert first.build.candidate_release == f"0.1.3+{first.build.candidate_id}" != first.build.base_release
    assert again.build.candidate_release == first.build.candidate_release != other.build.candidate_release
    assert first.webrouter == f"built:0.18.0+{first.build.candidate_id}"


def test_a_file_the_candidate_lacks_is_kept_from_the_baseline_and_listed(tmp_path: Path) -> None:
    wheels = FakeWheels()
    built = build(tmp_path, candidate_folder(tmp_path / "candidate"), wheels=wheels)
    assert built.build.kept == ["provider_table.json"]
    assert wheels.last_tree()["provider_table.json"] == (SHIPPED / "provider_table.json").read_bytes()
    manifest = json.loads(wheels.last_tree()["manifest.json"])
    assert manifest["provider_table"]["sha256"] == file_sha256(SHIPPED / "provider_table.json")


def test_a_file_the_baseline_cannot_read_is_refused(tmp_path: Path) -> None:
    folder = candidate_folder(tmp_path / "candidate", {"stage2.json": b"{}"})
    with pytest.raises(BaselineCannotRead, match="stage2.json"):
        build(tmp_path, folder)


def test_arrival_times_are_refused_over_a_baseline_whose_router_ignores_them(tmp_path: Path) -> None:
    timed = candidate_folder(tmp_path / "timed", {"method_table.json": b'{"rows": [{"arrivals_s": [1.0, null]}]}'})
    untimed = candidate_folder(tmp_path / "untimed", {"method_table.json": b'{"rows": [{}]}'})
    source = FakeBaseline(names=("method_table.json",))
    old = source.fetch("0.18.0", tmp_path / "old")
    reads = source.fetch("0.18.0", tmp_path / "new")
    (reads.data.parents[1] / "methods.py").write_text('ARRIVALS = "arrivals_s"\n')

    def built(folder: Path, baseline: Baseline) -> BuiltCandidate:
        return build_candidate(
            str(folder), baseline, cache=tmp_path / "cache", allow_identical=False, ports=ports(wheels=FakeWheels())
        )

    with pytest.raises(BaselineIgnoresArrivals, match="webrouter 0.18.0's router ignores"):
        built(timed, old)
    assert built(untimed, old).build.replaced and built(timed, reads).build.replaced


def test_a_candidate_file_that_differs_from_candidate_json_is_refused(tmp_path: Path) -> None:
    folder = candidate_folder(tmp_path / "candidate")
    (folder / "tool_table.json").write_bytes(b"{}")
    with pytest.raises(CandidateFolderUnusable, match="tool_table.json"):
        build(tmp_path, folder)
    (folder / "candidate.json").unlink()
    with pytest.raises(CandidateFolderUnusable, match="no candidate.json"):
        build(tmp_path, folder)


def test_a_candidate_from_s3_without_an_index_is_refused(tmp_path: Path) -> None:
    store = MemoryStore()
    folder = candidate_folder(tmp_path / "candidate")
    upload_folder(folder, "s3://bucket/candidates/run", store=store, complete=False)
    with pytest.raises(UploadedFolderNotFinished):
        build(tmp_path, "s3://bucket/candidates/run", store=store)
    upload_folder(folder, "s3://bucket/candidates/run", store=store)
    assert build(tmp_path, "s3://bucket/candidates/run", store=store).build.replaced
    store.put("bucket", "candidates/run/tool_table.json", b"{}")
    with pytest.raises(UploadedFileChanged, match="tool_table.json"):
        build(tmp_path, "s3://bucket/candidates/run", store=store)


def test_an_identical_candidate_is_refused_unless_allowed_and_then_an_a_a_check(tmp_path: Path) -> None:
    folder = candidate_folder(tmp_path / "candidate", {"tool_table.json": (SHIPPED / "tool_table.json").read_bytes()})
    with pytest.raises(IdenticalCandidate, match="--allow-identical"):
        build(tmp_path, folder)
    assert build(tmp_path, folder, allow_identical=True).build.identical


def test_the_same_candidate_reuses_its_wheel(tmp_path: Path) -> None:
    wheels = FakeWheels()
    first = build(tmp_path, candidate_folder(tmp_path / "candidate"), wheels=wheels)
    again = build(tmp_path, candidate_folder(tmp_path / "candidate"), wheels=wheels)
    assert len(wheels.built) == 1 and again.wheel == first.wheel and again.build == first.build
    assert (first.wheel.parent / "build.json").is_file()


def test_reused_wheel_records_the_current_candidates_feature_versions(tmp_path: Path) -> None:
    wheels = FakeWheels()
    folder = candidate_folder(tmp_path / "candidate")
    build(tmp_path, folder, wheels=wheels)
    manifest = folder / "candidate.json"
    metadata = json.loads(manifest.read_bytes())
    metadata["artifacts"]["tool_table"]["web_router_version"] = "0.18.0"
    manifest.write_text(json.dumps(metadata))

    built = build(tmp_path, folder, wheels=wheels)
    recorded = record_candidate(built, tmp_path / "run")
    assert len(wheels.built) == 1
    assert (recorded / "candidate.json").read_bytes() == manifest.read_bytes()
    for path in (recorded, built.wheel.parent):
        assert json.loads((path / "build.json").read_bytes())["features_web_router"] == {"tool_table": "0.18.0"}


def test_a_build_that_fails_its_smoke_check_leaves_no_build_to_reuse(tmp_path: Path) -> None:
    with pytest.raises(CandidateBuildFailed, match="0.1.3"):
        build(tmp_path, candidate_folder(tmp_path / "candidate"), wheels=FakeWheels(reports="0.1.3"))
    assert not list((tmp_path / "cache").rglob("*.whl"))
    assert not list((tmp_path / "cache").rglob(".build-*"))
    wheels = FakeWheels()
    build(tmp_path, candidate_folder(tmp_path / "candidate"), wheels=wheels)
    assert len(wheels.built) == 1


W18 = ("webrouter", "0.18.0")


def test_a_baseline_sdist_with_the_wrong_sha256_is_refused(tmp_path: Path) -> None:
    body = webrouter_sdist("0.18.0")
    with pytest.raises(BaselineUnavailable, match="sha256"):
        PyPI(get=FakePyPI({W18: body}, published="00" * 32)).fetch("0.18.0", tmp_path)
    baseline = PyPI(get=FakePyPI({W18: body})).fetch("0.18.0", tmp_path)
    assert baseline.release == json.loads((SHIPPED / "manifest.json").read_bytes())["version"]
    assert baseline.sdist_sha256 == sha256_hex(body)


def test_pypis_latest_version_is_the_one_its_index_names() -> None:
    assert PyPI(get=FakePyPI({})).latest() == "0.18.0"


@pytest.mark.parametrize("omitted", ["candidate.json", "tool_table.json"])
def test_a_warm_cache_cannot_supply_files_missing_from_the_current_index(tmp_path: Path, omitted: str) -> None:
    store = MemoryStore()
    folder = candidate_folder(tmp_path / "candidate")
    uri = "s3://bucket/candidates/run"
    upload_folder(folder, uri, store=store)
    build(tmp_path, uri, store=store)
    index = json.loads(store.get("bucket", "candidates/run/index.json"))
    index["files"] = [entry for entry in index["files"] if entry["name"] != omitted]
    store.put("bucket", "candidates/run/index.json", json.dumps(index).encode())
    with pytest.raises(CandidateFolderUnusable):
        build(tmp_path, uri, store=store)


def test_recorded_candidate_keeps_the_bytes_used_to_build_the_wheel(tmp_path: Path) -> None:
    folder = candidate_folder(tmp_path / "candidate")
    original = {path.name: path.read_bytes() for path in folder.iterdir()}
    built = build(tmp_path, folder)
    for name in original:
        (folder / name).write_bytes(b"changed after build")
    recorded = record_candidate(built, tmp_path / "run")
    assert {name: (recorded / name).read_bytes() for name in original} == original


def test_a_source_change_after_checking_does_not_change_the_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = candidate_folder(tmp_path / "candidate")
    original = (folder / "tool_table.json").read_bytes()
    original_entries = candidate_build._entries

    def changing_entries(manifest: dict[str, Any]) -> dict[str, str]:
        (folder / "tool_table.json").write_bytes(b"{}")
        return original_entries(manifest)

    monkeypatch.setattr(candidate_build, "_entries", changing_entries)
    wheels = FakeWheels()
    build(tmp_path, folder, wheels=wheels)
    assert wheels.last_tree()["tool_table.json"] == original


def test_smoke_check_accepts_a_relative_wheel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    wheel = Path("candidate.whl")
    wheel.write_bytes(b"wheel")
    commands: list[list[str]] = []

    def run(command: list[str], timeout_s: int, what: str, **kwargs: Any) -> str:
        commands.append(command)
        return "0.1.3+abc123\n"

    monkeypatch.setattr(wheels, "_run", run)
    assert wheels.UvWheels().release_of(wheel, "webrouter") == "0.1.3+abc123"
    assert f"webrouter @ {wheel.resolve().as_uri()}" in commands[0]


@pytest.mark.parametrize(("schema", "include_metadata"), [(1, False), (1, True), (2, True)])
def test_validation_accepts_legacy_and_extended_candidate_metadata(
    tmp_path: Path, schema: int, include_metadata: bool
) -> None:
    folder = candidate_folder(tmp_path / "candidate")
    path = folder / "candidate.json"
    manifest = json.loads(path.read_bytes())
    manifest["schema_version"] = schema
    artifact = manifest["artifacts"]["tool_table"]
    metadata = {
        "fit_libraries": {"scikit-learn": "1.10.0"},
        "scorer_version": "judge-test",
        "measured_rows": 1,
        "carried": {"extract": 1},
        "carried_from_sha256": "ab" * 32,
    }
    if include_metadata:
        artifact.update(metadata)
    else:
        for key in metadata:
            del artifact[key]
    path.write_text(json.dumps(manifest))
    assert build(tmp_path, folder).build.replaced


@pytest.mark.parametrize("manifest_digest", [{}, {"datasets_manifest_sha256": None}])
def test_validation_accepts_board_inputs_without_a_dataset_manifest(
    tmp_path: Path, manifest_digest: dict[str, None]
) -> None:
    folder = candidate_folder(tmp_path / "candidate", {"method_table.json": b"{}"})
    path = folder / "candidate.json"
    manifest = json.loads(path.read_bytes())
    artifact = manifest["artifacts"]["method_table"]
    del artifact["datasets_manifest_sha256"]
    artifact.update(manifest_digest, inputs={"board.json": "cd" * 32})
    path.write_text(json.dumps(manifest))

    candidate, snapshot = candidate_build.checked_candidate(folder)
    assert candidate.artifacts["method_table"].datasets_manifest_sha256 is None
    assert candidate.artifacts["method_table"].inputs == {"board.json": "cd" * 32}
    assert snapshot["candidate.json"] == path.read_bytes()


@pytest.mark.parametrize("change", ["missing digest", "unclaimed file", "duplicate filename"])
def test_artifact_names_must_match_the_digest_map_exactly_once(tmp_path: Path, change: str) -> None:
    folder = candidate_folder(tmp_path / "candidate")
    path = folder / "candidate.json"
    manifest = json.loads(path.read_bytes())
    if change == "missing digest":
        manifest["files"].clear()
    elif change == "unclaimed file":
        manifest["artifacts"].clear()
    else:
        manifest["artifacts"]["second"] = manifest["artifacts"]["tool_table"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(CandidateFolderUnusable, match="artifact"):
        build(tmp_path, folder, allow_identical=True)


@pytest.mark.parametrize("failure", ["none", "download", "snapshot"])
def test_indexed_candidate_download_lives_only_until_its_snapshot(tmp_path: Path, failure: str) -> None:
    store = MemoryStore()
    uri = "s3://bucket/run"
    folder = candidate_folder(tmp_path / "candidate")
    if failure == "snapshot":
        (folder / "candidate.json").write_bytes(b"invalid")
    upload_folder(folder, uri, store=store)
    if failure == "download":
        store.put("bucket", "run/tool_table.json", b"changed")
    if failure == "none":
        built = build(tmp_path, uri, store=store)
        assert built.files["tool_table.json"] == GOLDEN_TABLE.read_bytes()
    else:
        with pytest.raises((CandidateFolderUnusable, UploadedFileChanged)):
            build(tmp_path, uri, store=store)
    assert not list((tmp_path / "cache" / "candidate-folders").glob("*"))


def test_simultaneous_baseline_fetches_publish_complete_immutable_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = FakePyPI({W18: webrouter_sdist("0.18.0")})
    source = PyPI(get=index)
    both_extracting = Barrier(2)
    extracted: list[Path] = []
    extract = tarfile.TarFile.extractall

    def rendezvous(archive: tarfile.TarFile, path: Path, **kwargs: Any) -> None:
        extracted.append(Path(path))
        both_extracting.wait(timeout=5)
        extract(archive, path, **kwargs)

    monkeypatch.setattr(tarfile.TarFile, "extractall", rendezvous)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(source.fetch, "0.18.0", tmp_path) for _ in range(2)]
        a, b = [future.result(timeout=10) for future in futures]
    assert a.tree == b.tree and index.sha256(*W18) in a.tree.parts
    assert a.release == b.release and len(set(extracted)) == 2
    assert all(not path.exists() for path in extracted)
    assert source.fetch("0.18.0", tmp_path) == a
    monkeypatch.setattr(tarfile.TarFile, "extractall", extract)
    updated = FakePyPI({W18: index.sdists[W18] + b"\0"})
    other = PyPI(get=updated).fetch("0.18.0", tmp_path)
    assert other.tree != a.tree and other.release == a.release


def test_bad_sdist_leaves_no_partial_source(tmp_path: Path) -> None:
    index = FakePyPI({W18: b"invalid tar"})
    with pytest.raises(BaselineUnavailable):
        PyPI(get=index).fetch("0.18.0", tmp_path)
    assert not any(p.is_file() or p.name == index.sha256(*W18) for p in tmp_path.rglob("*"))


def test_concurrent_builds_publish_one_smoke_checked_wheel(tmp_path: Path) -> None:
    checking, release = Event(), Event()

    class SlowSmoke(FakeWheels):
        def release_of(self, wheel: Path, package: Package) -> str:
            checking.set()
            assert release.wait(timeout=5)
            return super().release_of(wheel, package)

    wheels = SlowSmoke()
    baseline = FakeBaseline().fetch("0.18.0", tmp_path / "baseline")
    folder = candidate_folder(tmp_path / "candidate")
    cache = tmp_path / "cache"

    def make() -> BuiltCandidate:
        return build_candidate(str(folder), baseline, cache=cache, allow_identical=False, ports=ports(wheels=wheels))

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(make)
        try:
            assert checking.wait(timeout=5)
            second = pool.submit(make)
            assert not list((cache / "candidates").glob("*/*.whl"))
        finally:
            release.set()
        a, b = first.result(timeout=10), second.result(timeout=10)
    assert len(wheels.built) == 1 and a.wheel == b.wheel
    assert file_sha256(a.wheel) == a.build.wheel_sha256 == b.build.wheel_sha256


def test_a_duplicate_digest_key_cannot_be_silently_discarded(tmp_path: Path) -> None:
    folder = candidate_folder(tmp_path / "candidate")
    path = folder / "candidate.json"
    path.write_text(path.read_text().replace('"files": {', '"files": {"tool_table.json": "incorrect",'))
    with pytest.raises(CandidateFolderUnusable, match="duplicate"):
        build(tmp_path, folder)


def test_rewritten_manifest_counts_the_stage2_models_features_and_terms() -> None:
    model = {"features": ["verb"], "terms": {"bigram": [0.1, 0.5], "token": [0.4, 0.2]}}
    manifest = {"stage2": {"file": "stage2.json", "sha256": "old", "features": 3, "terms": 4}}
    data = json.dumps(model).encode()
    rewritten = json.loads(candidate_build.rewritten_manifest(manifest, {"stage2.json": data}, "candidate"))
    assert rewritten["stage2"] == {"file": "stage2.json", "sha256": sha256_hex(data), "features": 1, "terms": 2}


@pytest.mark.parametrize("loader", ["stage2.shipped_stage2", "methods.shipped_methods"])
def test_wheel_smoke_loads_each_optional_table_the_release_names(loader: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def bad_model() -> None:
        raise ValueError("unusable table")

    monkeypatch.setattr(f"webrouter_data_driven.{loader}", bad_model)
    with pytest.raises(ValueError, match="unusable table"):
        exec(wheels.SMOKES[TABLES_PACKAGE], {})  # noqa: S102 (the same constant script run in the isolated wheel)


def test_building_a_candidate_shows_no_key_to_the_code_it_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A command exports the key files, and a wheel's build runs the code of packages it downloads."""
    monkeypatch.setenv("EXA_API_KEY", "dummy-key-of-a-vendor")
    monkeypatch.setenv("AWS_PROFILE", "a-profile")
    monkeypatch.setenv("BUILD_FLAG", "kept")
    script = "import os; print([os.environ.get(n) for n in ('EXA_API_KEY', 'AWS_PROFILE', 'BUILD_FLAG')])"
    assert wheels._run([sys.executable, "-c", script], 60, "a build").strip() == "[None, None, 'kept']"


def test_replay_wheel_smoke_guards_the_candidate_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = []

    def run(command: list[str], timeout_s: int, what: str, **kwargs: Any) -> str:
        commands.append((command, kwargs["env"]))
        return "release"

    monkeypatch.setattr(wheels, "_run", run)
    runner = wheels.UvWheels(replay_env={"PATH": "/usr/bin"})
    runner.release_of(tmp_path / "candidate.whl", "webrouter")
    [(command, env)] = commands
    assert env == {"PATH": "/usr/bin"}
    script = command[command.index("-c") + 1]
    assert script.index("block_network") < script.index("from web_router")
