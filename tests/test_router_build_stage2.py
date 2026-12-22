"""Depth-model builds on synthetic inputs; no customer or benchmark questions."""

import fcntl
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from importlib.metadata import version
from pathlib import Path
from threading import Event

import pytest
from web_router.routing.data_driven.stage2 import checked_stage2

from tests.router_fakes import RELEASE_TOML, write_datasets, write_jsonl, write_manifest, write_release
from webench.api.router_build import BuildToolTableRequest, build_stage2, build_tool_table
from webench.cli import __main__ as cli
from webench.errors import (
    CandidateFileChanged,
    MissingTrainingInput,
    Stage2SelfCheckFailed,
    TrainExtraMissing,
    UnreadableRelease,
    UnreadableTrainingRow,
)
from webench.hashing import file_sha256
from webench.release import Stage2Release, read_release
from webench.router.candidate import Candidate, read_candidate, write_atomically
from webench.router.stage2 import Stage2File
from webench.router.stage2_fit import fit_stage2
from webench.router.stage2_rows import Stage2Row, WeightedRow, stage2_inputs, stage2_rows, weighted_rows
from webench.storage import fetch_dataset

STAGE2 = """
[stage2]
version = "0.2.0"
inputs = ["train.jsonl", "train_synthetic.jsonl"]
labels = ["search", "extract", "research", "browse"]
benchmark_slice = "benchmark"
extra_sources = ["synthetic"]
excluded_sources = ["licensed_out"]
question_runs = ["first", "second"]
test_question_runs = ["held"]
features = ["answer_type", "constraints"]
research_label = "research"
question_weight = 0.3
min_term_rows = 2
regularization_c = 4.0
max_iterations = 4000
tolerance = 0.0001
threshold = 0.5
"""


def setup(tmp_path: Path) -> BuildToolTableRequest:
    folder = write_datasets(tmp_path / "data")
    questions = {
        "first": [
            {"query": "Compare electric cars", "tool": "research"},
            {"query": "Held out question?", "tool": "search"},
        ],
        "second": [
            {"query": "compare ELECTRIC cars!", "tool": "research"},
            {"query": "What is the capital of France?", "tool": "search"},
        ],
        "held": [{"query": "held-out QUESTION", "tool": "search"}],
    }
    names = ["train.jsonl", "train_synthetic.jsonl"]
    for run, rows in questions.items():
        name = f"v2/{run}/kept.jsonl"
        (folder / name).parent.mkdir(parents=True)
        write_jsonl(folder / name, rows)
        names.append(name)
    write_manifest(folder, names)
    return BuildToolTableRequest(
        datasets=str(folder),
        cache=tmp_path / "cache",
        out=tmp_path / "out",
        release=write_release(tmp_path / "release.toml", RELEASE_TOML + STAGE2),
        trained_at=date(2026, 12, 10),
    )


def test_only_eligible_rows_train_and_questions_are_deduplicated(tmp_path: Path) -> None:
    request = setup(tmp_path)
    config = read_release(request.release).stage2
    assert config is not None
    dataset = fetch_dataset(request.datasets, cache=request.cache)
    rows = stage2_rows(stage2_inputs(dataset, config), config)
    assert len(rows) == 8
    assert [row.query for row in rows if row.question] == ["Compare electric cars", "What is the capital of France?"]
    assert sum(row.research for row in weighted_rows(rows, config)) == 3
    assert weighted_rows(rows, config)[-2].weight == pytest.approx(8 / (4 * 3) * 0.3)


def test_the_export_scores_as_the_fit_and_building_twice_preserves_other_artifacts(tmp_path: Path) -> None:
    request = setup(tmp_path)
    build_tool_table(tmp_path, request)
    before = (request.out / "tool_table.json").read_bytes()
    result = build_stage2(tmp_path, request)
    raw = result.file.read_bytes()
    model = checked_stage2(json.loads(raw))
    assert model.p_research("Compare electric cars") > model.p_research("What is the capital of France?")
    assert result.requests == 8
    assert "mountain" not in model.terms
    candidate = read_candidate(request.out)
    assert candidate is not None
    assert set(candidate.artifacts) == {"tool_table", "stage2"}
    artifact = candidate.artifacts["stage2"]
    assert artifact.fit_libraries == {name: version(name) for name in ("numpy", "scipy", "scikit-learn")}
    dataset = Path(request.datasets)
    assert artifact.inputs == {p.relative_to(dataset).as_posix(): file_sha256(p) for p in dataset.rglob("*.jsonl")}
    assert artifact.datasets_manifest_sha256 == file_sha256(dataset / "manifest.toml")
    assert artifact.release_sha256 == file_sha256(request.release)
    assert candidate.files["stage2.json"] == file_sha256(result.file) == result.sha256
    assert build_stage2(tmp_path, request).file.read_bytes() == raw
    assert (request.out / "tool_table.json").read_bytes() == before


def test_a_run_missing_from_the_manifest_is_named(tmp_path: Path) -> None:
    request = setup(tmp_path)
    write_manifest(Path(request.datasets))
    with pytest.raises(MissingTrainingInput, match="v2/first/kept.jsonl"):
        build_stage2(tmp_path, request)


def test_an_unknown_feature_is_refused(tmp_path: Path) -> None:
    request = setup(tmp_path)
    request.release.write_text((RELEASE_TOML + STAGE2).replace('"answer_type"', '"not_a_feature"'))
    with pytest.raises(UnreadableRelease, match="not_a_feature"):
        build_stage2(tmp_path, request)


def test_the_golden_fit_has_the_same_order_idf_and_weights(tmp_path: Path) -> None:
    request = setup(tmp_path)
    config = read_release(request.release).stage2
    assert config is not None
    dataset = fetch_dataset(request.datasets, cache=request.cache)
    rows = weighted_rows(stage2_rows(stage2_inputs(dataset, config), config), config)
    actual = fit_stage2(rows, config).model_dump()
    expected = json.loads((Path(__file__).parent / "data/router/golden_stage2.json").read_bytes())
    assert actual["threshold"] == expected["threshold"]
    assert actual["features"] == expected["features"]
    assert list(actual["terms"]) == list(expected["terms"])
    assert list(actual["onehot"]) == list(expected["onehot"])
    for term, (idf, weight) in actual["terms"].items():
        assert idf == expected["terms"][term][0]
        assert weight == pytest.approx(expected["terms"][term][1], abs=1e-9, rel=0)
    assert actual["onehot"] == pytest.approx(expected["onehot"], abs=1e-9, rel=0)
    assert actual["intercept"] == pytest.approx(expected["intercept"], abs=1e-9, rel=0)


def test_cli_builds_a_depth_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    request = setup(tmp_path)
    argv = [
        "router",
        "build",
        "plan-depth",
        "--datasets",
        request.datasets,
        "--out",
        str(request.out),
        "--release",
        str(request.release),
    ]
    assert cli.run(argv, root=tmp_path) == 0
    file = request.out / "stage2.json"
    terms = len(json.loads(file.read_bytes())["terms"])
    output = capsys.readouterr().out
    assert f"8 rows, {terms} terms" in output
    assert file_sha256(file) in output


def test_without_the_train_extra_the_build_names_how_to_install_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = setup(tmp_path)
    monkeypatch.delitem(sys.modules, "webench.router.stage2_fit")
    monkeypatch.setitem(sys.modules, "scipy.sparse", None)
    with pytest.raises(TrainExtraMissing, match="uv sync --extra train"):
        build_stage2(tmp_path, request)
    assert not (request.out / "stage2.json").exists()


def test_weights_use_configured_labels_even_when_two_tools_are_absent(tmp_path: Path) -> None:
    config = read_release(setup(tmp_path).release).stage2
    assert config is not None
    rows = (
        Stage2Row(query="first", label="research", question=False),
        Stage2Row(query="second", label="search", question=True),
    )
    assert [row.weight for row in weighted_rows(rows, config)] == pytest.approx([0.5, 0.15])


@pytest.mark.parametrize("score", [1.0, float("nan")])
def test_runtime_score_mismatch_leaves_the_previous_candidate_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, score: float
) -> None:
    request = setup(tmp_path)
    build_stage2(tmp_path, request)
    previous = {p.name: p.read_bytes() for p in request.out.iterdir()}
    monkeypatch.setattr("web_router.routing.data_driven.stage2.Stage2.p_research", lambda self, query: score)
    with pytest.raises(Stage2SelfCheckFailed, match="training row 1"):
        build_stage2(tmp_path, request)
    assert {p.name: p.read_bytes() for p in request.out.iterdir()} == previous


def test_question_row_errors_identify_the_field_without_exposing_the_row(tmp_path: Path) -> None:
    request = setup(tmp_path)
    dataset = Path(request.datasets)
    file = dataset / "v2/first/kept.jsonl"
    file.write_text('\n{"query": "private question", "tool": ["private label"]}\n')
    write_manifest(dataset, [p.relative_to(dataset).as_posix() for p in dataset.rglob("*.jsonl")])
    with pytest.raises(UnreadableTrainingRow, match=r"first/kept\.jsonl:2: tool") as exc:
        build_stage2(tmp_path, request)
    assert "private question" not in str(exc.value)
    assert "private label" not in str(exc.value)
    assert exc.value.__context__ is None
    assert exc.value.__cause__ is None


def test_adding_depth_to_a_v1_candidate_upgrades_its_schema_and_keeps_its_tool_table(tmp_path: Path) -> None:
    request = setup(tmp_path)
    build_tool_table(tmp_path, request)
    file = request.out / "candidate.json"
    legacy = json.loads(file.read_bytes())
    legacy["schema_version"] = 1
    for key in ("fit_libraries", "scorer_version", "measured_rows", "carried", "carried_from_sha256"):
        del legacy["artifacts"]["tool_table"][key]
    file.write_text(json.dumps(legacy))
    build_stage2(tmp_path, request)
    candidate = read_candidate(request.out)
    assert candidate is not None
    assert candidate.schema_version == 2
    assert candidate.files["tool_table.json"] == legacy["files"]["tool_table.json"]
    assert candidate.artifacts["tool_table"].fit_libraries == {}


@pytest.mark.parametrize(
    ("setting", "value", "message"), [("min_term_rows", "200", "min_term_rows"), ("max_iterations", "1", "converge")]
)
def test_cli_explains_unusable_fit_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], setting: str, value: str, message: str
) -> None:
    request = setup(tmp_path)
    lines = request.release.read_text().splitlines()
    request.release.write_text("\n".join(f"{setting} = {value}" if s.startswith(f"{setting} = ") else s for s in lines))
    argv = [
        "router",
        "build",
        "plan-depth",
        "--datasets",
        request.datasets,
        "--out",
        str(request.out),
        "--release",
        str(request.release),
    ]
    assert cli.run(argv, root=tmp_path) == 2
    assert message in capsys.readouterr().err
    assert not (request.out / "candidate.json").exists()


def test_changed_tool_table_is_refused_before_a_depth_rebuild_overwrites_its_model(tmp_path: Path) -> None:
    request = setup(tmp_path)
    build_tool_table(tmp_path, request)
    model_file = build_stage2(tmp_path, request).file
    previous = model_file.read_bytes()
    request.release.write_text(request.release.read_text().replace("threshold = 0.5", "threshold = 0.7"))
    (request.out / "tool_table.json").write_text("{}")
    with pytest.raises(CandidateFileChanged):
        build_stage2(tmp_path, request)
    assert model_file.read_bytes() == previous


def test_an_overlapping_tool_build_is_kept_when_the_depth_fit_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = setup(tmp_path)
    fitting, resume = Event(), Event()

    def paused_fit(rows: tuple[WeightedRow, ...], config: Stage2Release) -> Stage2File:
        fitting.set()
        assert resume.wait(timeout=10)
        return fit_stage2(rows, config)

    def read_under_lock(folder: Path) -> Candidate | None:
        directory = os.open(folder, os.O_RDONLY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(directory)
        return read_candidate(folder)

    monkeypatch.setattr("webench.api.router_build.read_candidate", read_under_lock)
    monkeypatch.setattr("webench.router.stage2_fit.fit_stage2", paused_fit)
    with ThreadPoolExecutor(max_workers=2) as executor:
        depth = executor.submit(build_stage2, tmp_path, request)
        try:
            assert fitting.wait(timeout=10)
            tools = executor.submit(build_tool_table, tmp_path, request).result(timeout=5)
        finally:
            resume.set()
        depth_out = depth.result(timeout=10)
    candidate = read_candidate(request.out)
    assert candidate is not None
    assert set(candidate.artifacts) == {"stage2", "tool_table"}
    assert candidate.files == {p.name: file_sha256(p) for p in (tools.file, depth_out.file)}


@pytest.mark.parametrize("rebuilding", [True, False])
def test_manifest_write_failure_restores_the_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rebuilding: bool
) -> None:
    request = setup(tmp_path)
    build_tool_table(tmp_path, request)
    if rebuilding:
        build_stage2(tmp_path, request)
    previous = {p.name: p.read_bytes() for p in request.out.iterdir()}
    request.release.write_text(request.release.read_text().replace("threshold = 0.5", "threshold = 0.7"))

    def fail_manifest_write(path: Path, data: bytes) -> None:
        if path.name == "candidate.json":
            raise OSError("manifest write failed")
        write_atomically(path, data)

    monkeypatch.setattr("webench.router.candidate.write_atomically", fail_manifest_write)
    with pytest.raises(OSError, match="manifest write failed"):
        build_stage2(tmp_path, request)
    assert {p.name: p.read_bytes() for p in request.out.iterdir()} == previous


@pytest.mark.parametrize(
    ("command", "missing", "release"), [("plan-depth", "stage2", RELEASE_TOML), ("plan-tools", "tool_table", STAGE2)]
)
def test_missing_release_target_is_reported_before_fetch_or_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str, missing: str, release: str
) -> None:
    request = setup(tmp_path)
    request.release.write_text(release)
    argv = [
        "router",
        "build",
        command,
        "--datasets",
        str(tmp_path / "absent"),
        "--out",
        str(request.out),
        "--release",
        str(request.release),
    ]
    assert cli.run(argv, root=tmp_path) == 2
    assert f"no [{missing}] table" in capsys.readouterr().err
    assert not request.out.exists()


@pytest.mark.parametrize("key", ["question_weight", "tolerance"])
def test_nonfinite_settings_are_reported_before_fetch_or_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], key: str
) -> None:
    request = setup(tmp_path)
    lines = request.release.read_text().splitlines()
    request.release.write_text("\n".join(f"{key} = inf" if line.startswith(f"{key} = ") else line for line in lines))
    argv = [
        "router",
        "build",
        "plan-depth",
        "--datasets",
        str(tmp_path / "absent"),
        "--out",
        str(request.out),
        "--release",
        str(request.release),
    ]
    assert cli.run(argv, root=tmp_path) == 2
    error = capsys.readouterr().err
    assert f"stage2.{key}" in error and "finite" in error
    assert not request.out.exists()


def test_a_depth_model_builds_from_v1_rows_and_held_out_runs_alone_and_the_same_bytes_twice(tmp_path: Path) -> None:
    request = setup(tmp_path)
    without_question_runs = STAGE2.replace('question_runs = ["first", "second"]', "question_runs = []")
    request.release.write_text(RELEASE_TOML + without_question_runs, encoding="utf-8")
    config = read_release(request.release).stage2
    assert config is not None
    rows = stage2_rows(stage2_inputs(fetch_dataset(request.datasets, cache=request.cache), config), config)
    assert not any(row.question for row in rows)
    build_tool_table(tmp_path, request)
    first = build_stage2(tmp_path, request).file.read_bytes()
    checked_stage2(json.loads(first))
    assert build_stage2(tmp_path, request).file.read_bytes() == first
