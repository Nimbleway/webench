"""`webench router eval` on invented rows: what is scored, how held-out sources rebuild, and what is written."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from web_router.routing.contract import RouteRequest
from web_router.routing.data_driven import DataDrivenRouter

from tests.router_fakes import (
    BENCHMARK_ROWS,
    RELEASE_TOML,
    row,
    write_datasets,
    write_jsonl,
    write_manifest,
    write_release,
)
from webench.api.router_build import BuildToolTableRequest, build_stage2, build_tool_table
from webench.cli import __main__ as cli
from webench.errors import (
    CandidateFileChanged,
    CandidateFolderUnusable,
    CandidateInputsMismatch,
    CandidateRefitVersionMismatch,
    CandidateReleaseMismatch,
    LabelsNotScored,
    MissingTrainingInput,
    NoRowsToScore,
    NotACandidate,
    ReservedSetName,
    UnknownTrainingLabel,
    UnknownTrainingSource,
)
from webench.hashing import file_sha256
from webench.release import read_release
from webench.router import eval as router_eval
from webench.router.candidate import CANDIDATE_FILE, candidate_lock, read_candidate, write_atomically
from webench.router.eval import ROUTER_EVAL_FILE, RouterEvalRequest, evaluate_router, load_routers, pick_tool
from webench.router.rows import TrainingRow

TOOL_TABLE = RELEASE_TOML.replace("min_count = 2", "min_count = 1")
GOLDEN = Path(__file__).parent / "data" / "router" / "golden_router_eval.json"

ROUTER_EVAL = """
[router_eval]
benchmark_test = "test.jsonl"
seed = 0
resamples = 50

[router_eval.sets]
questions = ["v2/held/kept.jsonl"]
"""

STAGE2 = """
[stage2]
version = "0.2.0"
inputs = ["train.jsonl", "train_synthetic.jsonl"]
labels = ["search", "extract", "research", "browse"]
benchmark_slice = "benchmark"
extra_sources = ["synthetic"]
excluded_sources = ["licensed_out"]
question_runs = ["first"]
test_question_runs = ["held"]
features = ["answer_type", "constraints"]
research_label = "research"
question_weight = 0.3
min_term_rows = 1
regularization_c = 4.0
max_iterations = 4000
tolerance = 0.0001
threshold = 0.5
"""

TEST_ROWS = [
    row("alpha", "search", "Who discovered penicillin?", split="test"),
    row("alpha", "research", "Write a report comparing the top 5 phone makers", split="test"),
    row("beta", "extract", "Extract the title from https://example.org/page/7", split="test"),
    row("beta", "browse", "Go to https://example.org and click the signup button", split="test"),
    row("licensed_out", "search", "When was the telephone invented?", split="test"),
    row("alpha", "search", "A train row the test set ignores", split="train"),
]
QUESTION_ROWS = {
    "first": [
        {"query": "Compare the five largest banks by revenue", "tool": "research"},
        {"query": "What time is it in Tokyo?", "tool": "search"},
    ],
    "held": [
        {"query": "Summarize every study on sleep and memory", "tool": "research"},
        {"query": "summarize EVERY study on sleep and memory!", "tool": "research"},
        {"query": "How tall is Mount Fuji?", "tool": "search"},
    ],
}


def setup(
    tmp_path: Path,
    *,
    release: str = TOOL_TABLE + ROUTER_EVAL,
    test_rows: list[dict[str, Any]] = TEST_ROWS,
    question_rows: dict[str, list[dict[str, str]]] = QUESTION_ROWS,
    more_files: dict[str, list[dict[str, Any]]] | None = None,
) -> RouterEvalRequest:
    folder = write_datasets(tmp_path / "data")
    names = ["train.jsonl", "train_synthetic.jsonl", "test.jsonl"]
    for name, rows in {"test.jsonl": test_rows, **(more_files or {})}.items():
        write_jsonl(folder / name, rows)
        names.append(name)
    names = list(dict.fromkeys(names))
    for run, rows in question_rows.items():
        name = f"v2/{run}/kept.jsonl"
        (folder / name).parent.mkdir(parents=True)
        write_jsonl(folder / name, rows)
        names.append(name)
    write_manifest(folder, names)
    release_path = write_release(tmp_path / "release.toml", release)
    build = BuildToolTableRequest(
        datasets=str(folder),
        cache=tmp_path / "cache",
        out=tmp_path / "candidate",
        release=release_path,
        trained_at=date(2026, 12, 1),
    )
    build_tool_table(tmp_path, build)
    if "[stage2]" in release:
        build_stage2(tmp_path, build)
    return RouterEvalRequest(
        candidate=tmp_path / "candidate", datasets=str(folder), cache=tmp_path / "cache", release=release_path
    )


def _written(request: RouterEvalRequest) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((request.candidate / ROUTER_EVAL_FILE).read_bytes())
    return data


def _result(data: dict[str, Any], name: str, router: str = "table") -> dict[str, Any]:
    found: dict[str, Any] = next(r for r in data["results"] if r["set"] == name and r["router"] == router)
    return found


def test_scores_the_benchmark_test_rows_held_out_sources_and_each_labelled_set(tmp_path: Path) -> None:
    request = setup(tmp_path)
    outcome = evaluate_router(request)
    data = _written(request)
    assert [(r["set"], r["router"]) for r in data["results"]] == [
        ("benchmark_test", "table"),
        ("benchmark_held_out_sources", "table"),
        ("questions", "table"),
    ]
    assert _result(data, "benchmark_test")["score"]["n"] == 5
    assert _result(data, "benchmark_held_out_sources")["score"]["n"] == 5
    assert _result(data, "questions")["score"]["n"] == 2
    assert outcome.file == request.candidate / ROUTER_EVAL_FILE


@pytest.mark.parametrize(
    ("depth", "routers"), [("", ["table"]), (STAGE2, ["table", "two_stage"])], ids=["table", "depth"]
)
def test_single_source_table_preserves_other_scores_and_reports_the_unavailable_fold(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], depth: str, routers: list[str]
) -> None:
    request = setup(
        tmp_path,
        release=TOOL_TABLE + depth + ROUTER_EVAL,
        more_files={"train.jsonl": [row("alpha", "search", "How old is Earth?")], "train_synthetic.jsonl": []},
    )
    assert (
        cli.run(
            [
                "router",
                "eval",
                "--candidate",
                str(request.candidate),
                "--datasets",
                request.datasets,
                "--release",
                str(request.release),
            ],
            root=tmp_path,
        )
        == 0
    )
    report = _written(request)
    assert [(r["set"], r["router"], r["score"]["n"]) for r in report["results"]] == [
        (name, router, n) for name, n in [("benchmark_test", 5), ("questions", 2)] for router in routers
    ]
    output = capsys.readouterr().out
    assert [r["router"] for r in report["unavailable"]] == routers
    for issue in report["unavailable"]:
        assert issue["set"] == "benchmark_held_out_sources" and issue["source"] == "alpha"
        assert "no tool table training rows" in issue["reason"]
        assert any(all(term in line for term in (*issue.values(), "unavailable")) for line in output.splitlines())
    candidate = read_candidate(request.candidate)
    assert candidate is not None and candidate.evaluations[ROUTER_EVAL_FILE] == file_sha256(
        request.candidate / ROUTER_EVAL_FILE
    )


@pytest.mark.parametrize(
    ("min_rows", "expected"),
    [
        (1, {"alpha": "both research and non-research"}),
        (3, {"alpha": "both research and non-research", "beta": "no usable vocabulary"}),
    ],
)
def test_insufficient_depth_folds_preserve_the_complete_table_score(
    tmp_path: Path, min_rows: int, expected: dict[str, str]
) -> None:
    request = setup(
        tmp_path,
        release=TOOL_TABLE + STAGE2.replace("min_term_rows = 1", f"min_term_rows = {min_rows}") + ROUTER_EVAL,
        more_files={
            "train.jsonl": [
                row("alpha", "research", "Compare mountain heights"),
                row("alpha", "search", "Find mountain maps"),
                row("beta", "search", "Find mountain cabins"),
            ],
            "train_synthetic.jsonl": [],
        },
        question_rows=QUESTION_ROWS | {"first": []},
    )
    evaluate_router(request)
    report = _written(request)
    held_out = [r for r in report["results"] if r["set"] == "benchmark_held_out_sources"]
    assert [(r["router"], r["score"]["n"]) for r in held_out] == [("table", 5)]
    assert _result(report, "benchmark_test", "two_stage")["score"]["n"] == 5
    assert _result(report, "questions", "two_stage")["score"]["n"] == 2
    assert [(r["router"], r["source"]) for r in report["unavailable"]] == [("two_stage", source) for source in expected]
    for issue in report["unavailable"]:
        assert expected[issue["source"]] in issue["reason"]


def test_each_held_out_source_rebuilds_the_table_without_its_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = setup(tmp_path)
    built = router_eval.tool_table_from_rows
    trained_on: list[set[str]] = []

    def spy(rows: tuple[TrainingRow, ...], *args: Any, **kwargs: Any) -> Any:
        trained_on.append({r.source for r in rows})
        return built(rows, *args, **kwargs)

    monkeypatch.setattr(router_eval, "tool_table_from_rows", spy)
    evaluate_router(request)
    assert trained_on == [{"beta", "synthetic"}, {"alpha", "synthetic"}, {"alpha", "beta", "synthetic"}]


def test_a_test_row_from_a_source_release_toml_does_not_name_is_refused(tmp_path: Path) -> None:
    request = setup(tmp_path, test_rows=[*TEST_ROWS, row("gamma", "search", "Who is gamma?", split="test")])
    with pytest.raises(UnknownTrainingSource, match="gamma"):
        evaluate_router(request)
    assert not (request.candidate / ROUTER_EVAL_FILE).exists()


def test_a_row_with_a_label_outside_the_release_is_refused(tmp_path: Path) -> None:
    request = setup(tmp_path, test_rows=[row("alpha", "answer", "Say hi", split="test")])
    with pytest.raises(UnknownTrainingLabel, match="test.jsonl:1"):
        evaluate_router(request)


def test_a_set_file_the_manifest_does_not_pin_is_named(tmp_path: Path) -> None:
    request = setup(tmp_path)
    with pytest.raises(MissingTrainingInput, match="extra.jsonl"):
        evaluate_router(request.model_copy(update={"sets": ("extra.jsonl",)}))


def test_an_extra_labelled_file_is_its_own_set(tmp_path: Path) -> None:
    request = setup(tmp_path)
    evaluate_router(request.model_copy(update={"sets": ("v2/first/kept.jsonl",)}))
    assert _result(_written(request), "v2/first/kept.jsonl")["score"]["n"] == 2


def test_the_written_file_matches_the_snapshot(tmp_path: Path) -> None:
    request = setup(tmp_path)
    evaluate_router(request)
    data = _written(request)
    candidate = read_candidate(request.candidate)
    assert candidate is not None
    assert data["candidate_files"] == candidate.files
    assert data["web_router_version"]
    assert data["release_sha256"] == file_sha256(request.release)
    assert data["datasets_manifest_sha256"] == file_sha256(Path(request.datasets) / "manifest.toml")
    assert data["eval_release_sha256"] == file_sha256(request.release)
    assert data["build_releases"] == {"tool_table": file_sha256(request.release)}
    assert data["refit_releases"] == data["build_releases"]
    data["refit_releases"]["tool_table"] = "<varies>"
    data["build_releases"]["tool_table"] = "<varies>"
    for key in (
        "candidate_files",
        "web_router_version",
        "release_sha256",
        "eval_release_sha256",
        "datasets_manifest_sha256",
    ):
        data[key] = "<varies>"
    assert data == json.loads(GOLDEN.read_text())


def test_candidate_json_records_the_evaluation_and_a_rebuild_drops_it(tmp_path: Path) -> None:
    request = setup(tmp_path)
    evaluate_router(request)
    candidate = read_candidate(request.candidate)
    assert candidate is not None
    assert candidate.schema_version == 3
    assert candidate.evaluations == {ROUTER_EVAL_FILE: file_sha256(request.candidate / ROUTER_EVAL_FILE)}
    assert ROUTER_EVAL_FILE not in candidate.files
    build_tool_table(
        tmp_path,
        BuildToolTableRequest(
            datasets=request.datasets, cache=request.cache, out=request.candidate, release=request.release
        ),
    )
    rebuilt = read_candidate(request.candidate)
    assert rebuilt is not None
    assert rebuilt.schema_version == 2
    assert rebuilt.evaluations == {}


def test_a_changed_candidate_file_is_refused(tmp_path: Path) -> None:
    request = setup(tmp_path)
    table = request.candidate / "tool_table.json"
    table.write_bytes(table.read_bytes().replace(b'"min_count": 1', b'"min_count": 3'))
    with pytest.raises(CandidateFileChanged):
        evaluate_router(request)


def test_a_folder_without_a_tool_table_is_not_a_candidate(tmp_path: Path) -> None:
    request = setup(tmp_path)
    with pytest.raises(NotACandidate):
        evaluate_router(request.model_copy(update={"candidate": tmp_path / "empty"}))


def test_a_candidate_built_under_other_settings_is_refused(tmp_path: Path) -> None:
    request = setup(tmp_path)
    write_release(request.release, (TOOL_TABLE + ROUTER_EVAL).replace("min_count = 1", "min_count = 5"))
    with pytest.raises(CandidateReleaseMismatch, match="min_count"):
        evaluate_router(request)


def test_with_a_depth_model_the_two_stage_router_is_scored_and_refit_per_held_out_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = setup(tmp_path, release=TOOL_TABLE + STAGE2 + ROUTER_EVAL)
    fitted = router_eval.fit_depth
    trained_on: list[set[str]] = []

    def spy(rows: Any, config: Any) -> Any:
        trained_on.append({r.query for r in rows})
        return fitted(rows, config)

    monkeypatch.setattr(router_eval, "fit_depth", spy)
    evaluate_router(request)
    data = _written(request)
    assert [(r["set"], r["router"]) for r in data["results"]] == [
        ("benchmark_test", "table"),
        ("benchmark_test", "two_stage"),
        ("benchmark_held_out_sources", "table"),
        ("benchmark_held_out_sources", "two_stage"),
        ("questions", "table"),
        ("questions", "two_stage"),
    ]
    alpha_queries = {"What is the tallest mountain in Europe?", "Write a report comparing the top 10 electric cars"}
    assert len(trained_on) == 3
    assert not alpha_queries & trained_on[0]
    assert alpha_queries <= trained_on[1]


def _record_again(folder: Path, name: str, *, file: str | None = None) -> None:
    """candidate.json naming ``name``'s artifact file as ``file`` (default: as it is), with that file's sha256 now."""
    recorded = json.loads((folder / CANDIDATE_FILE).read_bytes())
    artifact = recorded["artifacts"][name]
    del recorded["files"][artifact["file"]]
    artifact["file"] = file or artifact["file"]
    recorded["files"][artifact["file"]] = file_sha256(folder / artifact["file"])
    (folder / CANDIDATE_FILE).write_text(json.dumps(recorded))


def test_the_file_candidate_json_records_is_the_one_scored(tmp_path: Path) -> None:
    request = setup(tmp_path)
    table = request.candidate / "tool_table.json"
    table.rename(request.candidate / "renamed.json")
    _record_again(request.candidate, "tool_table", file="renamed.json")
    table.write_text("{}")
    evaluate_router(request)
    assert _written(request)["candidate_files"] == {"renamed.json": file_sha256(request.candidate / "renamed.json")}


def test_a_recorded_file_web_router_cannot_read_is_refused(tmp_path: Path) -> None:
    request = setup(tmp_path)
    table = request.candidate / "tool_table.json"
    data = json.loads(table.read_bytes())
    table.write_text(json.dumps(data | {"tables": data["tables"][:-1]}))
    _record_again(request.candidate, "tool_table")
    with pytest.raises(CandidateFolderUnusable, match="tool_table.json"):
        evaluate_router(request)


def test_a_table_whose_entries_are_not_tables_is_refused(tmp_path: Path) -> None:
    request = setup(tmp_path)
    table = request.candidate / "tool_table.json"
    data = json.loads(table.read_bytes())
    table.write_text(json.dumps(data | {"tables": [[] for _ in data["tables"]]}))
    _record_again(request.candidate, "tool_table")
    with pytest.raises(CandidateFolderUnusable, match="tool_table.json"):
        evaluate_router(request)


@pytest.mark.parametrize("name", ["router_eval.json", "Router_Eval.json", "../outside.json", "nested/table.json"])
def test_a_recorded_file_that_is_not_a_file_of_its_own_in_the_folder_is_refused(tmp_path: Path, name: str) -> None:
    request = setup(tmp_path)
    moved = request.candidate / name
    moved.parent.mkdir(exist_ok=True)
    (request.candidate / "tool_table.json").rename(moved)
    _record_again(request.candidate, "tool_table", file=name)
    table = moved.read_bytes()
    with pytest.raises(CandidateFolderUnusable, match="candidate.json"):
        evaluate_router(request)
    assert moved.read_bytes() == table


def test_a_recorded_file_linking_out_of_the_folder_is_refused(tmp_path: Path) -> None:
    request = setup(tmp_path)
    table = request.candidate / "tool_table.json"
    outside = tmp_path / "outside.json"
    table.rename(outside)
    table.symlink_to(outside)
    with pytest.raises(CandidateFolderUnusable, match="candidate.json"):
        evaluate_router(request)


def test_a_depth_model_fitted_on_question_runs_alone_is_refit_per_held_out_source(tmp_path: Path) -> None:
    questions_only = STAGE2.replace('benchmark_slice = "benchmark"', 'benchmark_slice = "unused"').replace(
        'extra_sources = ["synthetic"]', "extra_sources = []"
    )
    request = setup(tmp_path, release=TOOL_TABLE + questions_only + ROUTER_EVAL)
    evaluate_router(request)
    assert _result(_written(request), "benchmark_held_out_sources", "two_stage")["score"]["n"] == 5


def test_a_label_outside_the_ordinal_scale_is_refused(tmp_path: Path) -> None:
    with_answer = (TOOL_TABLE + ROUTER_EVAL).replace('"research", "browse"]', '"research", "browse", "answer"]')
    request = setup(tmp_path, release=with_answer, test_rows=[*TEST_ROWS, row("alpha", "answer", "Hi", split="test")])
    with pytest.raises(LabelsNotScored, match="answer"):
        evaluate_router(request)


def test_a_depth_model_needs_both_its_tools_among_the_table_labels(tmp_path: Path) -> None:
    labels = 'labels = ["search", "extract", "research", "browse"]'
    without_research = (TOOL_TABLE + STAGE2 + ROUTER_EVAL).replace(
        labels, 'labels = ["search", "extract", "browse"]', 1
    )
    path = write_release(tmp_path / "release.toml", without_research)
    with pytest.raises(LabelsNotScored, match="research"):
        router_eval._settings(path, depth=True)


def test_a_benchmark_without_test_rows_is_refused(tmp_path: Path) -> None:
    request = setup(tmp_path, test_rows=[row("alpha", "search", "Only a train row", split="train")])
    with pytest.raises(NoRowsToScore, match="benchmark_test"):
        evaluate_router(request)
    assert not (request.candidate / ROUTER_EVAL_FILE).exists()


def test_an_extra_file_without_rows_is_refused(tmp_path: Path) -> None:
    request = setup(tmp_path, more_files={"empty.jsonl": []})
    with pytest.raises(NoRowsToScore, match="empty.jsonl"):
        evaluate_router(request.model_copy(update={"sets": ("empty.jsonl",)}))


def test_an_extra_file_named_as_a_benchmark_set_is_refused(tmp_path: Path) -> None:
    request = setup(tmp_path, more_files={"benchmark_test": QUESTION_ROWS["first"]})
    with pytest.raises(ReservedSetName, match="benchmark_test"):
        evaluate_router(request.model_copy(update={"sets": ("benchmark_test",)}))


def test_a_candidate_built_from_other_training_bytes_is_refused(tmp_path: Path) -> None:
    request = setup(tmp_path)
    folder = Path(request.datasets)
    write_jsonl(folder / "train.jsonl", [row("alpha", "search", "Another dataset's only row")])
    write_manifest(folder, ["train.jsonl", "train_synthetic.jsonl", "test.jsonl", "v2/held/kept.jsonl"])
    with pytest.raises(CandidateInputsMismatch, match="train.jsonl"):
        evaluate_router(request)
    assert not (request.candidate / ROUTER_EVAL_FILE).exists()


def test_a_failed_candidate_json_write_puts_the_earlier_evaluation_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = setup(tmp_path)
    evaluate_router(request)
    earlier = {p.name: p.read_bytes() for p in request.candidate.iterdir()}

    def fail_candidate_json(path: Path, data: bytes) -> None:
        if path.name == CANDIDATE_FILE:
            raise OSError("candidate.json write failed")
        write_atomically(path, data)

    monkeypatch.setattr("webench.router.candidate.write_atomically", fail_candidate_json)
    with pytest.raises(OSError, match="candidate.json write failed"):
        evaluate_router(request.model_copy(update={"sets": ("v2/first/kept.jsonl",)}))
    assert {p.name: p.read_bytes() for p in request.candidate.iterdir()} == earlier


def test_pick_tool_ranks_as_webrouters_data_driven_router() -> None:
    router = DataDrivenRouter(browse=True)
    queries = [
        "What is the capital of Peru?",
        "Extract the price from https://example.org/item/1",
        "Go to https://example.org and add the blue shirt to the cart",
        "Write a detailed report on every bank that failed since 2000",
    ]
    for query in queries:
        expected = router._ranked(router.table.row(query), RouteRequest(prompt=query, candidates=(), deadline_s=60.0))[
            0
        ]
        assert pick_tool(router.table, query) == expected


@pytest.mark.parametrize("depth", ["", STAGE2], ids=["table", "depth"])
def test_load_routers_holds_browse_back_as_webrouter_does_by_default(tmp_path: Path, depth: str) -> None:
    browse_first = [row("alpha", "browse", f"Write a report comparing the top {n} tablets") for n in (6, 7)]
    request = setup(
        tmp_path, release=TOOL_TABLE + depth + ROUTER_EVAL, more_files={"train.jsonl": [*BENCHMARK_ROWS, *browse_first]}
    )
    query = "Write a report comparing the top 5 phone makers"
    routers, _ = load_routers(request.candidate, read_release(request.release), request.release)
    assert pick_tool(routers.table, query) == "browse"
    assert routers.route(query)["table"] == "research"
    assert "browse" not in routers.route(query).values()


def test_cli_prints_the_table_and_where_it_wrote(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    request = setup(tmp_path)
    argv = [
        "router",
        "eval",
        "--candidate",
        str(request.candidate),
        "--datasets",
        request.datasets,
        "--release",
        str(request.release),
    ]
    assert cli.run(argv, root=tmp_path) == 0
    output = capsys.readouterr().out
    assert "benchmark_held_out_sources" in output
    assert "macro F1" in output
    assert f"wrote {request.candidate / ROUTER_EVAL_FILE}" in output


def test_artifact_name_cannot_alias_candidate_manifest(tmp_path: Path) -> None:
    request = setup(tmp_path)
    manifest = request.candidate / CANDIDATE_FILE
    recorded = json.loads(manifest.read_bytes())
    artifact = recorded["artifacts"]["tool_table"]
    recorded["files"]["CANDIDATE.JSON"] = recorded["files"].pop(artifact["file"])
    artifact["file"] = "CANDIDATE.JSON"
    manifest.write_text(json.dumps(recorded))
    before = manifest.read_bytes()
    with pytest.raises(CandidateFolderUnusable, match="CANDIDATE.JSON"):
        evaluate_router(request)
    assert manifest.read_bytes() == before


def test_an_explicit_set_cannot_shadow_a_release_set(tmp_path: Path) -> None:
    request = setup(tmp_path, more_files={"questions": QUESTION_ROWS["first"]})
    with pytest.raises(ReservedSetName, match="questions"):
        evaluate_router(request.model_copy(update={"sets": ("questions",)}))


def test_a_fresh_build_keeps_the_legacy_manifest_shape(tmp_path: Path) -> None:
    request = setup(tmp_path, release=TOOL_TABLE + STAGE2 + ROUTER_EVAL)
    manifest = json.loads((request.candidate / CANDIDATE_FILE).read_bytes())
    assert manifest["schema_version"] == 2
    assert "evaluations" not in manifest
    for artifact in manifest["artifacts"].values():
        assert "training_settings_sha256" not in artifact


@pytest.mark.parametrize(
    ("before", "after"),
    [('extra_sources = ["synthetic"]', "extra_sources = []"), ("question_weight = 0.3", "question_weight = 3")],
)
def test_held_out_refits_require_the_builds_training_settings(tmp_path: Path, before: str, after: str) -> None:
    release = TOOL_TABLE + STAGE2 + ROUTER_EVAL
    request = setup(tmp_path, release=release)
    write_release(request.release, release.replace(before, after, 1))
    with pytest.raises(CandidateReleaseMismatch, match="release digest"):
        evaluate_router(request)
    assert not (request.candidate / ROUTER_EVAL_FILE).exists()


def test_eval_only_release_changes_work_with_build_provenance(tmp_path: Path) -> None:
    request = setup(tmp_path, release=TOOL_TABLE)
    overlay = write_release(tmp_path / "eval.toml", ROUTER_EVAL.replace("seed = 0", "seed = 13"))
    argv = [
        "router",
        "eval",
        "--candidate",
        str(request.candidate),
        "--datasets",
        request.datasets,
        "--release",
        str(request.release),
        "--eval-release",
        str(overlay),
    ]
    assert cli.run(argv, root=tmp_path) == 0
    report = _written(request)
    assert report["seed"] == 13
    assert report["release_sha256"] == file_sha256(request.release)
    assert report["eval_release_sha256"] == file_sha256(overlay)


def test_held_out_refits_use_each_artifacts_own_release(tmp_path: Path) -> None:
    request = setup(tmp_path, release=TOOL_TABLE)
    depth = write_release(tmp_path / "depth.toml", STAGE2)
    build_stage2(
        tmp_path,
        BuildToolTableRequest(datasets=request.datasets, cache=request.cache, out=request.candidate, release=depth),
    )
    scoring = write_release(tmp_path / "eval.toml", ROUTER_EVAL)
    argv = [
        "router",
        "eval",
        "--candidate",
        str(request.candidate),
        "--datasets",
        request.datasets,
        "--release",
        scoring.name,
        "--tool-table-release",
        str(request.release),
        "--stage2-release",
        depth.name,
        "--eval-release",
        scoring.name,
    ]
    assert cli.run(argv, root=tmp_path) == 0
    report = _written(request)
    expected = {"tool_table": file_sha256(request.release), "stage2": file_sha256(depth)}
    assert report["build_releases"] == report["refit_releases"] == expected
    assert report["release_sha256"] == expected["tool_table"]
    assert report["eval_release_sha256"] == file_sha256(scoring)
    assert _result(report, "benchmark_held_out_sources", "two_stage")["score"]["n"] == 5

    altered = write_release(tmp_path / "other.toml", STAGE2 + "\n# different bytes")
    with pytest.raises(CandidateReleaseMismatch, match="stage2 release digest"):
        evaluate_router(request.model_copy(update={"stage2_release": altered, "eval_release": scoring}))
    assert _written(request) == report


def test_pre_release_section_hash_preserves_original_build_provenance(tmp_path: Path) -> None:
    request = setup(tmp_path)
    path = request.candidate / CANDIDATE_FILE
    manifest = json.loads(path.read_bytes())
    artifact = manifest["artifacts"]["tool_table"]
    original = file_sha256(request.release)
    config = read_release(request.release).tool_table
    assert config is not None
    artifact["training_settings_sha256"] = config.training_settings_sha256()
    path.write_text(json.dumps(manifest))
    write_release(request.release, (TOOL_TABLE + ROUTER_EVAL).replace("seed = 0", "seed = 13"))
    report = evaluate_router(request).evaluation
    assert report.build_releases == {"tool_table": original}
    assert report.refit_releases == {"tool_table": file_sha256(request.release)}
    assert report.seed == 13
    write_release(
        request.release, (TOOL_TABLE + ROUTER_EVAL).replace('extra_sources = ["synthetic"]', "extra_sources = []")
    )
    with pytest.raises(CandidateReleaseMismatch, match="training settings"):
        evaluate_router(request)


def test_concurrent_rebuild_with_same_model_and_different_training_inputs_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = setup(tmp_path)
    before = read_candidate(request.candidate)
    assert before is not None

    @contextmanager
    def rebuild_then_lock(folder: Path) -> Iterator[None]:
        dataset = Path(request.datasets)
        path = dataset / "train.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for field in ("source", "source_url"):
            rows[0][field], rows[2][field] = rows[2][field], rows[0][field]
        write_jsonl(path, rows)
        write_manifest(dataset, [p.relative_to(dataset).as_posix() for p in dataset.rglob("*.jsonl")])
        build_tool_table(
            tmp_path,
            BuildToolTableRequest(
                datasets=request.datasets,
                cache=request.cache,
                out=folder,
                release=request.release,
                trained_at=before.artifacts["tool_table"].trained_at,
            ),
        )
        rebuilt = read_candidate(folder)
        assert rebuilt is not None
        assert rebuilt.files == before.files
        assert rebuilt.artifacts["tool_table"].inputs != before.artifacts["tool_table"].inputs
        with candidate_lock(folder):
            yield

    monkeypatch.setattr(router_eval, "candidate_lock", rebuild_then_lock)
    with pytest.raises(CandidateFileChanged, match="build since"):
        evaluate_router(request)
    assert not (request.candidate / ROUTER_EVAL_FILE).exists()


def test_recording_retains_an_independent_concurrent_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = setup(tmp_path)

    @contextmanager
    def other_evaluation_then_lock(folder: Path) -> Iterator[None]:
        with candidate_lock(folder):
            path = folder / CANDIDATE_FILE
            manifest = json.loads(path.read_bytes())
            (folder / "other.json").write_bytes(b"{}")
            manifest["evaluations"] = {"other.json": file_sha256(folder / "other.json")}
            path.write_text(json.dumps(manifest))
            yield

    monkeypatch.setattr(router_eval, "candidate_lock", other_evaluation_then_lock)
    outcome = evaluate_router(request)
    candidate = read_candidate(request.candidate)
    assert candidate is not None
    assert candidate.evaluations == {
        "other.json": file_sha256(request.candidate / "other.json"),
        ROUTER_EVAL_FILE: outcome.sha256,
    }


@pytest.mark.parametrize(
    ("key", "library"),
    [
        ("tool_table", "webrouter"),
        ("stage2", "webrouter"),
        ("stage2", "scikit-learn"),
        ("stage2", "numpy"),
        ("stage2", "scipy"),
    ],
)
def test_refits_require_the_recorded_library_versions(tmp_path: Path, key: str, library: str) -> None:
    request = setup(tmp_path, release=TOOL_TABLE + STAGE2 + ROUTER_EVAL)
    path = request.candidate / CANDIDATE_FILE
    manifest = json.loads(path.read_bytes())
    artifact = manifest["artifacts"][key]
    if library == "webrouter":
        artifact["web_router_version"] = "different"
    else:
        artifact["fit_libraries"][library] = "different"
    path.write_text(json.dumps(manifest))
    with pytest.raises(CandidateRefitVersionMismatch, match=library):
        evaluate_router(request)
    assert not (request.candidate / ROUTER_EVAL_FILE).exists()


def test_unpenalized_depth_settings_can_be_built_hashed_and_evaluated(tmp_path: Path) -> None:
    request = setup(
        tmp_path, release=TOOL_TABLE + STAGE2.replace("regularization_c = 4.0", "regularization_c = inf") + ROUTER_EVAL
    )
    config = read_release(request.release).stage2
    assert config is not None
    assert (
        config.training_settings_sha256()
        != config.model_copy(update={"regularization_c": 4.0}).training_settings_sha256()
    )
    evaluate_router(request)


def test_single_label_agreement_writes_null_and_prints_na(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    request = setup(tmp_path, test_rows=[row("alpha", "search", "Who discovered penicillin?", split="test")])
    assert (
        cli.run(
            [
                "router",
                "eval",
                "--candidate",
                str(request.candidate),
                "--datasets",
                request.datasets,
                "--release",
                str(request.release),
            ],
            root=tmp_path,
        )
        == 0
    )
    assert _result(_written(request), "benchmark_test")["score"]["ordinal"]["quadratic_kappa"] is None
    assert "N/A" in capsys.readouterr().out


def test_scoring_calls_webrouters_ranker_and_depth_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    request = setup(tmp_path, release=TOOL_TABLE + STAGE2 + ROUTER_EVAL)
    ranked, chosen = DataDrivenRouter._ranked, DataDrivenRouter._chosen
    ranked_versions, chosen_with_depth = set(), set()

    def rank(router: DataDrivenRouter, *args: Any) -> Any:
        ranked_versions.add(router.table.version)
        return ranked(router, *args)

    def choose(router: DataDrivenRouter, *args: Any) -> Any:
        chosen_with_depth.add(router.stage2 is not None)
        return chosen(router, *args)

    monkeypatch.setattr(DataDrivenRouter, "_ranked", rank)
    monkeypatch.setattr(DataDrivenRouter, "_chosen", choose)
    evaluate_router(request)
    assert ranked_versions
    assert True in chosen_with_depth
