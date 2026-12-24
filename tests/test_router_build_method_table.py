import json
import re
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest
from web_router.constants_data_driven import DATA_DRIVEN_DATA_DIR
from web_router.registry import get_provider_class
from web_router.routing.data_driven.methods import checked_rows
from web_router.routing.data_driven.modes import mode_body
from web_router.types import SearchRequest

from tests.method_table_fakes import CARRIED, RESEARCH, ROOT, SEARCH, board_file, metric
from tests.router_fakes import RELEASE_TOML
from tests.storage_fakes import MemoryStore
from webench import api
from webench.cli.__main__ import run
from webench.config import load_vendor_configs
from webench.hashing import file_sha256
from webench.router.method_table import METHOD_TABLE_FILE
from webench.router.modes import DEFAULT_DROPS_DEPTH, tier_of


@pytest.fixture
def request_files(tmp_path: Path) -> api.BuildMethodTableRequest:
    release = tmp_path / "release.toml"
    release.write_text(
        RELEASE_TOML + f'\n[method_table]\nversion = "0.2.0"\nmeasured = "WebBench"\ncarried_tools = ["extract"]\n'
        f'min_attempted_share = 0.9\nmin_judged_share = 0.9\narms = ["{RESEARCH}", "{SEARCH}"]\n'
    )
    search = board_file(tmp_path / "search" / "board.json", "search", [metric(SEARCH)])
    research = board_file(tmp_path / "research.json", "research", [metric(RESEARCH)], created_at="2026-01-03T00:00:00Z")
    previous = tmp_path / "previous.json"
    previous.write_text(json.dumps({"rows": [CARRIED]}))
    return api.BuildMethodTableRequest(
        boards=[str(search.parent), str(research)], out=tmp_path / "out", previous=previous, release=release
    )


def test_cli_publishes_golden_rows_and_records_every_input(request_files: api.BuildMethodTableRequest) -> None:
    req = request_files
    assert req.previous
    results = req.out.parent / "results"
    assert (
        run(
            [
                "router",
                "build",
                "plan-providers",
                "--boards",
                *req.boards,
                "--out",
                str(req.out),
                "--release",
                str(req.release),
                "--previous",
                str(req.previous),
                "--results",
                str(results),
            ],
            ROOT,
        )
        == 0
    )
    table = req.out / "method_table.json"
    assert table.read_bytes() == (ROOT / "tests/data/router/golden_method_table.json").read_bytes()
    assert len(checked_rows(json.loads(table.read_bytes())["rows"])) == 3
    candidate = json.loads((req.out / "candidate.json").read_bytes())
    assert candidate["schema_version"] == 2
    assert candidate["files"] == {table.name: file_sha256(table)}
    artifact = candidate["artifacts"]["method_table"]
    assert artifact["scorer_version"] == "judge-1"
    assert artifact["trained_at"] == "2026-01-03"
    assert artifact["carried"] == {"extract": 1}
    assert artifact["carried_arms"] == ["example.extract@base"]
    assert artifact["carried_from_version"] is None
    assert artifact["measured_rows"] == 2
    assert artifact["carried_from_sha256"] == file_sha256(req.previous)
    assert artifact["release_sha256"] == file_sha256(req.release)
    assert artifact["datasets_manifest_sha256"] is None
    assert set(artifact["inputs"].values()) == {
        file_sha256(p)
        for p in [Path(req.boards[0]) / "board.json", Path(req.boards[1]), req.previous, ROOT / "vendor_configs.toml"]
    }
    assert (results / table.name).read_bytes() == table.read_bytes()
    assert (results / "index.json").is_file()
    api.build_method_table(ROOT, req)
    assert (results / "candidate.json").read_bytes() == (req.out / "candidate.json").read_bytes()


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"n_asked": 8, "n_answered": 6}, "8/10"),
        ({"vendor_config_hash": "old"}, "hash"),
        ({"quality_scored": None}, "quality"),
        ({"cost_per_query_usd": None}, "cost"),
        ({"latency": None}, "latency"),
        ({"dropped": True}, "dropped"),
        ({"vendor_config": "unlisted.search@low"}, "missing"),
        ({"n_unscored": 7}, "judged 0/7"),
        ({"n_unscored": 1}, "judged 6/7"),
        ({"n_answered": 12}, "counts"),
        ({"n_asked": 12, "n_answered": 10}, "asked 12 questions, but the board counts 10 in the split"),
    ],
)
def test_reports_incomplete_arms_and_preserves_candidate(
    request_files: api.BuildMethodTableRequest, changes: dict[str, Any], expected: str
) -> None:
    req = request_files
    api.build_method_table(ROOT, req)
    before = {f: f.read_bytes() for f in req.out.iterdir() if f.is_file()}
    board_file(Path(req.boards[0]) / "board.json", "search", [metric(SEARCH, **changes)])
    board_file(Path(req.boards[1]), "research", [metric(RESEARCH, cost_per_query_usd=None)])
    with pytest.raises(api.WebenchError) as err:
        api.build_method_table(ROOT, req)
    assert SEARCH in str(err.value) and expected in str(err.value) and RESEARCH in str(err.value)
    assert all(f.read_bytes() == data for f, data in before.items())


def test_schema_two_with_counts_remains_ineligible_for_release(request_files: api.BuildMethodTableRequest) -> None:
    path = Path(request_files.boards[1])
    board = json.loads(path.read_bytes())
    board["schema_version"] = 2
    del board["scope"], board["job_requests"]
    path.write_text(json.dumps(board))
    with pytest.raises(api.WebenchError, match="schema 2.*scope.*regenerate"):
        api.build_method_table(ROOT, request_files)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"split": "pick"}, "split"),
        ({"scorer_version": ""}, "scorer"),
        ({"run_hash": ""}, "run_hash"),
        ({"run_hash": "   "}, "run_hash"),
        ({"scorer_version": "other"}, "scorer"),
        ({"n_prompts": None}, "n_prompts"),
    ],
)
def test_refuses_unusable_boards(
    request_files: api.BuildMethodTableRequest, changes: dict[str, Any], reason: str
) -> None:
    req = request_files
    board_file(Path(req.boards[1]), "research", [metric(RESEARCH)], **changes)
    with pytest.raises(api.WebenchError, match=reason):
        api.build_method_table(ROOT, req)
    assert not (req.out / "method_table.json").exists()


def test_refuses_a_repeated_arm(request_files: api.BuildMethodTableRequest) -> None:
    req = request_files
    duplicate = board_file(req.out.parent / "duplicate.json", "search", [metric(SEARCH)])
    with pytest.raises(api.WebenchError, match=SEARCH):
        api.build_method_table(ROOT, req.model_copy(update={"boards": [*req.boards, str(duplicate)]}))


def test_reads_object_store_board_and_defaults_to_installed_carried_rows(
    request_files: api.BuildMethodTableRequest,
) -> None:
    req = request_files
    store = MemoryStore()
    store.objects["example", "run.v1/board.json"] = (Path(req.boards[0]) / "board.json").read_bytes()
    req = req.model_copy(update={"boards": ["s3://example/run.v1/", req.boards[1]], "previous": None})
    result = api.build_method_table(ROOT, req, store=store)
    assert len(json.loads(result.file.read_bytes())["rows"]) == 13
    artifact = json.loads((req.out / "candidate.json").read_bytes())["artifacts"]["method_table"]
    assert artifact["carried_from_version"] == api.web_router_version()
    assert len(artifact["carried_arms"]) == sum(artifact["carried"].values())
    assert store.written == []


@pytest.mark.parametrize("rows", [[], [CARRIED | {"quality": 2}]])
def test_refuses_unusable_carried_rows_before_writing(
    request_files: api.BuildMethodTableRequest, rows: list[Any]
) -> None:
    req = request_files
    assert req.previous
    req.previous.write_text(json.dumps({"rows": rows}))
    with pytest.raises(api.WebenchError, match="extract"):
        api.build_method_table(ROOT, req)
    assert not (req.out / "method_table.json").exists()


@pytest.mark.parametrize(
    ("arm", "shipped", "correct"),
    [("perplexity.search@low", "perplexity-fast", "perplexity-fast+fast"), ("perplexity.search@high", None, "fast")],
)
def test_perplexity_modes_send_the_measured_page_limit(arm: str, shipped: str | None, correct: str) -> None:
    config = load_vendor_configs(ROOT / "vendor_configs.toml").by_name(arm)
    backend: Any = get_provider_class(config.vendor)(api_key="unused")
    want = backend._build_payload(SearchRequest(query="q", **config.params))
    assert want["max_tokens_per_page"] == 1024
    assert "max_tokens_per_page" not in mode_body(backend, shipped)
    assert tier_of(config).mode == correct
    assert mode_body(backend, correct) == want


BRAVE = "brave.search@base"
LONG_HIT = {"web": {"results": [{"url": "https://b.com", "title": "B", "description": "word " * 300}]}}


def test_brave_row_ships_at_a_default_that_returns_more_than_the_lite_depth_it_was_measured_at() -> None:
    config = load_vendor_configs(ROOT / "vendor_configs.toml").by_name(BRAVE)
    backend: Any = get_provider_class("brave")(api_key="unused")
    assert config.params["search_depth"] == "lite"
    assert mode_body(backend, None) == mode_body(backend, "lite")
    measured = backend._to_response(SearchRequest(query="q", **config.params), LONG_HIT).results[0].content
    routed = backend._to_response(SearchRequest(query="q", max_results=10), LONG_HIT).results[0].content
    assert len(measured) <= 500 < len(routed)
    assert BRAVE in DEFAULT_DROPS_DEPTH and tier_of(config).mode is None


def test_another_config_whose_default_drops_its_measured_depth_cannot_be_published() -> None:
    brave = load_vendor_configs(ROOT / "vendor_configs.toml").by_name(BRAVE)
    unlisted = brave.model_copy(update={"variant": "again"})
    with pytest.raises(api.WebenchError, match=r"brave\.search@base\.again.*search_depth 'lite'.*no depth"):
        tier_of(unlisted)


@pytest.mark.parametrize(
    ("job_requests", "expected"),
    [({}, "doesn't record how its questions were sent"), ({RESEARCH: 3}, "3 of its questions were sent as jobs")],
    ids=["arm-not-recorded", "sent-as-jobs"],
)
def test_research_measured_on_jobs_or_an_unrecorded_request_cannot_fill_a_row(
    request_files: api.BuildMethodTableRequest, job_requests: dict[str, int], expected: str
) -> None:
    board_file(Path(request_files.boards[1]), "research", [metric(RESEARCH)], job_requests=job_requests)
    with pytest.raises(api.WebenchError, match=rf"{RESEARCH}.*{expected}"):
        api.build_method_table(ROOT, request_files)
    assert not (request_files.out / "method_table.json").exists()


@pytest.mark.parametrize("schema", [1, 2])
def test_legacy_board_without_denominator_must_be_regenerated(
    request_files: api.BuildMethodTableRequest, schema: int
) -> None:
    path = Path(request_files.boards[1])
    board = json.loads(path.read_bytes())
    board["schema_version"] = schema
    del board["scope"], board["n_prompts"], board["job_requests"]
    path.write_text(json.dumps(board))
    with pytest.raises(api.WebenchError, match=rf"schema {schema}.*n_prompts.*regenerate"):
        api.build_method_table(ROOT, request_files)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"schema_version": 3}, "schema 3.*scope.*regenerate"),
        ({}, "invalid board fields.*scope"),
        ({"scope": "unknown"}, "invalid board fields.*scope"),
        ({"scope": "full_split", "prompt_ids": ["q1"]}, "invalid board fields"),
        ({"scope": "subset"}, "subset.*full"),
    ],
)
def test_every_board_must_record_unambiguous_full_scope(
    request_files: api.BuildMethodTableRequest, changes: dict[str, Any], reason: str
) -> None:
    path = Path(request_files.boards[1])
    board = json.loads(path.read_bytes())
    del board["scope"]
    path.write_text(json.dumps(board | changes))
    with pytest.raises(api.WebenchError, match=reason):
        api.build_method_table(ROOT, request_files)
    assert not (request_files.out / "method_table.json").exists()
    assert not (request_files.out / "candidate.json").exists()


def test_publishing_a_method_table_keeps_a_schema_one_tool_table(request_files: api.BuildMethodTableRequest) -> None:
    req = request_files
    req.out.mkdir()
    tool_table = req.out / "tool_table.json"
    tool_table.write_text("{}")
    original: dict[str, Any] = {
        "file": tool_table.name,
        "version": "1",
        "trained_at": "2026-01-01",
        "inputs": {},
        "release_sha256": "old-release",
        "datasets_manifest_sha256": "old-manifest",
        "web_router_version": "1",
        "webench_commit": None,
        "webench_dirty": None,
    }
    index = req.out / "candidate.json"
    index.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "artifacts": {"tool_table": original},
                "files": {tool_table.name: file_sha256(tool_table)},
            }
        )
    )
    result = api.build_method_table(ROOT, req)
    after = json.loads(index.read_bytes())
    assert after["schema_version"] == 2
    assert after["files"] == {tool_table.name: file_sha256(tool_table), result.file.name: result.sha256}
    assert original.items() <= after["artifacts"]["tool_table"].items()
    before_index = index.read_bytes()
    before_table = result.file.read_bytes()
    board_file(Path(req.boards[1]), "research", [metric(RESEARCH, cost_per_query_usd=4)])
    tool_table.write_text("changed")
    with pytest.raises(api.WebenchError, match="changed since"):
        api.build_method_table(ROOT, req)
    assert result.file.read_bytes() == before_table
    assert index.read_bytes() == before_index


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        (f'"{RESEARCH}", "{SEARCH}"', f'"{SEARCH}", "{SEARCH}"', "listed twice"),
        ('carried_tools = ["extract"]', 'carried_tools = ["research"]', "carried tool"),
        ("min_attempted_share", "min_attempted", "min_attempted"),
        ("min_attempted_share = 0.9", "min_attempted_share = 0.8", "min_attempted_share"),
        ("min_judged_share = 0.9", "min_judged_share = 0.8", "min_judged_share"),
    ],
)
def test_invalid_release_rows_fail_before_writing(
    request_files: api.BuildMethodTableRequest, old: str, new: str, reason: str
) -> None:
    req = request_files
    req.release.write_text(req.release.read_text().replace(old, new))
    with pytest.raises(api.WebenchError, match=reason):
        api.build_method_table(ROOT, req)
    assert not (req.out / "candidate.json").exists()


def test_unlisted_config_is_reported_but_does_not_change_measured_rows(
    request_files: api.BuildMethodTableRequest,
) -> None:
    req = request_files
    board_file(Path(req.boards[0]) / "board.json", "search", [metric(SEARCH), metric("exa.search@high")])
    result = api.build_method_table(ROOT, req)
    assert result.ignored == ["exa.search@high"]
    assert result.measured_rows == 2


def test_a_mode_that_changes_the_measured_request_cannot_be_published() -> None:
    exa = load_vendor_configs(ROOT / "vendor_configs.toml").by_name(SEARCH)
    with pytest.raises(api.WebenchError, match=rf"{SEARCH}.*max_results"):
        tier_of(exa.model_copy(update={"params": exa.params | {"max_results": 5}}))


def test_label_board_with_one_answer_cannot_qualify_for_full_split(request_files: api.BuildMethodTableRequest) -> None:
    path = Path(request_files.boards[1])
    board_file(
        path,
        "research",
        [metric(RESEARCH, n_asked=1, n_answered=1, n_vendor_error=0)],
        n_prompts={"research": 1},
        scope="subset",
        label="one",
        prompt_ids=["q1"],
    )
    with pytest.raises(api.WebenchError, match="label.*full"):
        api.build_method_table(ROOT, request_files)
    assert not (request_files.out / "candidate.json").exists()


def test_malformed_previous_row_cannot_disappear_during_carry_selection(
    request_files: api.BuildMethodTableRequest,
) -> None:
    assert request_files.previous
    bad = CARRIED | {"arm": "other.extract@base"}
    del bad["method"]
    request_files.previous.write_text(json.dumps({"rows": [CARRIED, bad]}))
    with pytest.raises(api.WebenchError, match="other.extract@base"):
        api.build_method_table(ROOT, request_files)
    assert not (request_files.out / "method_table.json").exists()


SECOND_SEARCH = "exa.search@high"


def two_search_boards(req: api.BuildMethodTableRequest, run_hash: str) -> api.BuildMethodTableRequest:
    req.release.write_text(req.release.read_text().replace(f'"{SEARCH}"]', f'"{SEARCH}", "{SECOND_SEARCH}"]'))
    second = board_file(req.out.parent / "second.json", "search", [metric(SECOND_SEARCH)], run_hash=run_hash)
    return req.model_copy(update={"boards": [*req.boards, str(second)]})


def test_tiers_of_one_tool_cannot_come_from_runs_of_different_questions(
    request_files: api.BuildMethodTableRequest,
) -> None:
    req = two_search_boards(request_files, run_hash="another-suite")
    with pytest.raises(api.WebenchError, match=r"search.*different runs.*another-suite"):
        api.build_method_table(ROOT, req)
    assert not (req.out / "method_table.json").exists()


def test_full_boards_of_one_run_must_agree_on_each_contributing_tools_prompt_count(
    request_files: api.BuildMethodTableRequest,
) -> None:
    req = two_search_boards(request_files, run_hash="board")
    board_file(Path(req.boards[-1]), "search", [metric(SECOND_SEARCH)], run_hash="board", n_prompts={"search": 9})
    with pytest.raises(api.WebenchError, match=r"search.*n_prompts"):
        api.build_method_table(ROOT, req)
    assert not (req.out / "candidate.json").exists()


@pytest.mark.parametrize("alias", ["relative directory", "symlink"])
def test_local_board_aliases_resolve_to_one_source(
    request_files: api.BuildMethodTableRequest, monkeypatch: pytest.MonkeyPatch, alias: str
) -> None:
    directory = Path(request_files.boards[0])
    target = directory / "board.json"
    monkeypatch.chdir(directory.parent)
    other = Path(directory.name)
    if alias == "symlink":
        other = directory.parent / "linked.json"
        other.symlink_to(target)
    request = request_files.model_copy(update={"boards": [str(target), str(other), *request_files.boards[1:]]})
    with pytest.raises(api.WebenchError, match="board source listed twice"):
        api.build_method_table(ROOT, request)
    assert not (request.out / "candidate.json").exists()


@pytest.mark.parametrize("changes", [{"scorer_version": "earlier-judge"}, {"run_hash": "earlier-run"}])
def test_prefix_and_filename_cannot_contribute_two_versions_of_one_board(
    request_files: api.BuildMethodTableRequest, changes: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    req = two_search_boards(request_files, run_hash="board")
    first = board_file(Path(req.boards[0]) / "board.json", "search", [metric(SEARCH)], **changes)
    second = Path(req.boards[-1])
    snapshots = iter([first.read_bytes(), second.read_bytes()])

    def read_version(bucket: str, key: str) -> bytes:
        assert (bucket, key) == ("example", "run/board.json")
        return next(snapshots)

    store = MemoryStore()
    monkeypatch.setattr(store, "get", read_version)
    req = req.model_copy(update={"boards": ["s3://example/run/", req.boards[1], "s3://example/run/board.json"]})
    with pytest.raises(api.WebenchError, match=r"s3://example/run/board.json.*listed twice"):
        api.build_method_table(ROOT, req, store=store)
    assert not (req.out / "candidate.json").exists()


def test_tiers_of_one_tool_can_come_from_two_boards_of_one_run(request_files: api.BuildMethodTableRequest) -> None:
    req = two_search_boards(request_files, run_hash="board")
    assert api.build_method_table(ROOT, req).measured_rows == 3


def test_exa_deep_and_default_have_the_same_payload_and_return_the_same_content() -> None:
    cfg = load_vendor_configs(ROOT / "vendor_configs.toml").by_name(SEARCH)
    config = cfg.model_copy(update={"params": {"max_results": 10, "search_depth": "deep"}})
    backend: Any = get_provider_class("exa")(api_key="unused")
    default = SearchRequest(query="q", max_results=10)
    deep = SearchRequest(query="q", **config.params)
    payload = {"results": [{"url": "https://example.com", "text": "word " * 500}]}
    assert backend._build_payload(default) == backend._build_payload(deep)
    assert backend._to_response(default, payload).results == backend._to_response(deep, payload).results
    assert tier_of(config).mode is None


@pytest.mark.parametrize("separate_boards", [False, True])
def test_firecrawl_accepts_only_v2_measurements_even_after_a_v1_run_resumes(
    request_files: api.BuildMethodTableRequest, separate_boards: bool
) -> None:
    req = request_files
    arm = "firecrawl.search@base"
    req.release.write_text(req.release.read_text().replace(SEARCH, arm))
    old = metric(arm, vendor_config_hash="27220f0455e16a17", cost_per_query_usd=0.5)
    path = Path(req.boards[0]) / "board.json"
    board_file(path, "search", [old])
    with pytest.raises(api.WebenchError, match="hash"):
        api.build_method_table(ROOT, req)
    fresh = metric(arm, cost_per_query_usd=0.125)
    if separate_boards:
        second = board_file(req.out.parent / "v2" / "board.json", "search", [fresh])
        req = req.model_copy(update={"boards": [*req.boards, str(second)]})
    else:
        board_file(path, "search", [old, fresh], job_requests={row["vendor_config_hash"]: 0 for row in [old, fresh]})
    result = api.build_method_table(ROOT, req)
    row = next(r for r in json.loads(result.file.read_bytes())["rows"] if r["arm"] == arm)
    assert row["cost"] == 0.125
    if separate_boards:
        board_file(second, "search", [old])
        with pytest.raises(api.WebenchError, match="hash"):
            api.build_method_table(ROOT, req)
        board_file(second, "search", [fresh])
        board_file(path, "search", [fresh])
        with pytest.raises(api.WebenchError, match="listed twice"):
            api.build_method_table(ROOT, req)


def before_the_corrections(release: str) -> str:
    """release.toml as release 0.2.0 was built with: its carried rows had the previous table's own costs."""
    return re.sub(r"\[method_table\.carried_costs\]\n(?:[^\[\n].*\n|\n)*", "", release)


def release_0_2_0(out: Path, release: Path) -> api.BuildMethodTableRequest:
    boards = ROOT / "tests/data/router/release_0_2_0"
    return api.BuildMethodTableRequest(
        out=out, release=release, boards=[str(boards / "search_board.json"), str(boards / "research_board.json")]
    )


def test_release_0_2_0s_measured_boards_build_its_shipped_table_with_no_vendor_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("OXYLABS_USERNAME", "OXYLABS_PASSWORD", "BRIGHTDATA_API_TOKEN", "BRIGHTDATA_ZONE"):
        monkeypatch.delenv(name, raising=False)
    release = tmp_path / "release.toml"
    release.write_text(before_the_corrections((ROOT / "release.toml").read_text()))
    result = api.build_method_table(ROOT, release_0_2_0(tmp_path / "out", release))
    shipped = json.loads(files("web_router").joinpath(*DATA_DRIVEN_DATA_DIR, METHOD_TABLE_FILE).read_bytes())
    assert json.loads(result.file.read_bytes()) == shipped
    assert (result.measured_rows, sum(result.carried.values())) == (33, 14)


def test_the_repos_release_corrects_two_carried_extract_costs_and_leaves_every_other_byte(tmp_path: Path) -> None:
    release = tmp_path / "release.toml"
    release.write_text(before_the_corrections((ROOT / "release.toml").read_text()))
    before = api.build_method_table(ROOT, release_0_2_0(tmp_path / "before", release)).file.read_bytes().splitlines()
    after = (
        api.build_method_table(ROOT, release_0_2_0(tmp_path / "after", ROOT / "release.toml"))
        .file.read_bytes()
        .splitlines()
    )

    costs = {row["arm"]: row["cost"] for row in json.loads(b"\n".join(after))["rows"]}
    assert (costs["firecrawl.extract@base"], costs["tavily.extract@base"]) == (0.002, 0.0016)
    assert [(old, new) for old, new in zip(before, after, strict=True) if old != new] == [
        (b'      "cost": 0.005,', b'      "cost": 0.002,'),
        (b'      "cost": 0.008,', b'      "cost": 0.0016,'),
    ]


def test_a_carried_cost_replaces_the_cost_alone(request_files: api.BuildMethodTableRequest) -> None:
    req = request_files
    assert req.previous
    other = CARRIED | {"arm": "other.extract@base", "provider": "other"}
    req.previous.write_text(json.dumps({"rows": [CARRIED, other]}))
    req.release.write_text(
        req.release.read_text() + '\n[method_table.carried_costs]\n"example.extract@base" = 0.0004\n'
    )
    rows = json.loads(api.build_method_table(ROOT, req).file.read_bytes())["rows"]
    assert rows[-2:] == [CARRIED | {"cost": 0.0004}, other]


@pytest.mark.parametrize(
    ("correction", "reason"),
    [
        ('"gone.extract@base" = 0.001', "no row for gone.extract@base"),
        (f'"{SEARCH}" = 0.001', f"no row for {SEARCH}"),
        ('"example.extract@base" = -1', "greater than 0"),
        ('"example.extract@base" = 0', "greater than 0"),
        ('"example.extract@base" = inf', "finite"),
    ],
)
def test_a_carried_cost_that_cannot_apply_is_refused_before_writing(
    request_files: api.BuildMethodTableRequest, correction: str, reason: str
) -> None:
    req = request_files
    req.release.write_text(req.release.read_text() + f"\n[method_table.carried_costs]\n{correction}\n")
    with pytest.raises(api.WebenchError, match=reason):
        api.build_method_table(ROOT, req)
    assert not (req.out / "candidate.json").exists()
