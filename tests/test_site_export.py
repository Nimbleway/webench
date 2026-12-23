"""`webench site export`: a site's webbench.json from judged boards, values only, the same bytes every time."""

import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import SCORER, config, manifest, prompt, response, verdict
from webench.api import ReleaseStamp, SiteExportRequest, export_site
from webench.config import load_vendor_configs
from webench.errors import SiteExportRefused
from webench.metrics import VendorConfigResult
from webench.report.board import Board, SubsetBoard, parse_board
from webench.stats import Interval
from webench.store import RunFolder, manifest_entries

DATA = Path(__file__).parent / "data" / "site_export"
REPO_CONFIGS = Path(__file__).resolve().parents[1] / "vendor_configs.toml"
STAMP = ReleaseStamp(webrouter="0.19.0", tool_router="0.1.1", data_driven_router="0.3.0", run_date=date(2026, 12, 14))
VERSION_FLAGS = [
    "--webrouter-version",
    "0.19.0",
    "--tool-router-version",
    "0.1.1",
    "--data-driven-router-version",
    "0.3.0",
    "--run-date",
    "2026-12-14",
]


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "data_sets").mkdir(parents=True)
    shutil.copy(DATA / "vendor_configs.toml", root / "vendor_configs.toml")
    return root


def _cli(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "webench.cli", "site", "export", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


def _export(tmp_path: Path, *, boards: dict[str, Path] | None = None, base: Path = DATA / "base.json") -> Path:
    out = tmp_path / "webbench.json"
    export_site(
        SiteExportRequest(
            boards=boards or {"search": DATA / "search_board.json", "research": DATA / "research_board.json"},
            base=base,
            out=out,
            stamp=STAMP,
            vendor_configs=DATA / "vendor_configs.toml",
        )
    )
    return out


def _written_board(tmp_path: Path, name: str, board: Board) -> Path:
    path = tmp_path / name
    path.write_text(board.model_dump_json())
    return path


def _search_board() -> Board:
    board = parse_board((DATA / "search_board.json").read_bytes())
    assert isinstance(board, Board)
    return board


def test_the_command_writes_the_expected_file(tmp_path: Path) -> None:
    root = _root(tmp_path)
    done = _cli(
        root,
        "--board",
        f"search={DATA / 'search_board.json'}",
        "--board",
        f"research={DATA / 'research_board.json'}",
        "--base",
        str(DATA / "base.json"),
        "--out",
        "webbench.json",
        *VERSION_FLAGS,
    )
    assert done.returncode == 0, done.stderr
    assert (root / "webbench.json").read_bytes() == (DATA / "expected.json").read_bytes()
    assert "left off search brave.search@base: no judged answers" in done.stdout
    assert "left off search you.search@base: its hash isn't in vendor_configs.toml" in done.stdout
    assert "left off research exa.research@low.reader: no site entry in vendor_configs.toml" in done.stdout
    assert "kept research exa.low · agent: no config in vendor_configs.toml writes it" in done.stdout


def test_a_second_run_writes_the_same_bytes_and_says_unchanged(tmp_path: Path) -> None:
    root = _root(tmp_path)
    args = ["--board", f"search={DATA / 'search_board.json'}", "--base", str(DATA / "base.json")]
    first = _cli(root, *args, "--out", "webbench.json", *VERSION_FLAGS)
    written = (root / "webbench.json").read_bytes()
    second = _cli(root, *args, "--out", "webbench.json", *VERSION_FLAGS)
    assert (first.returncode, second.returncode) == (0, 0)
    assert "wrote" in first.stdout.splitlines()[-1]
    assert "unchanged" in second.stdout.splitlines()[-1]
    assert (root / "webbench.json").read_bytes() == written


def test_exporting_over_its_own_output_changes_nothing(tmp_path: Path) -> None:
    once = _export(tmp_path)
    first = once.read_bytes()
    _export(tmp_path, base=once)
    assert once.read_bytes() == first


def test_the_stamp_carries_the_router_versions_and_the_run_date(tmp_path: Path) -> None:
    site = json.loads(_export(tmp_path).read_text())
    assert site["release"] == {
        "webrouter": "0.19.0",
        "tool_router": "0.1.1",
        "data_driven_router": "0.3.0",
        "run_date": "2026-12-14",
        "scorer_version": "0.9.0",
    }
    assert site["frozen_at"] == "2026-12-14T00:00:00+00:00"


def test_no_prompt_id_or_row_level_field_reaches_the_file(tmp_path: Path) -> None:
    research = parse_board((DATA / "research_board.json").read_bytes())
    assert isinstance(research, SubsetBoard) and research.prompt_ids
    text = _export(tmp_path).read_text()
    assert not [prompt_id for prompt_id in research.prompt_ids if prompt_id in text]
    assert "prompt" not in text
    assert "comparisons" not in text


def test_tools_without_a_board_and_the_page_text_are_copied_as_they_are(tmp_path: Path) -> None:
    base = json.loads((DATA / "base.json").read_text())
    site = json.loads(_export(tmp_path, boards={"search": DATA / "search_board.json"}).read_text())
    for key in ("dataset", "judge", "effort", "webrouter", "metrics", "schema_version"):
        assert site[key] == base[key]
    by_id = {tool["id"]: tool for tool in site["tools"]}
    assert [tool["id"] for tool in site["tools"]] == [tool["id"] for tool in base["tools"]]
    for tool in base["tools"][1:]:
        assert by_id[tool["id"]] == tool


def test_the_file_keeps_the_sites_layout_so_a_diff_shows_only_values(tmp_path: Path) -> None:
    base = (DATA / "base.json").read_text()
    site = _export(tmp_path, boards={"search": DATA / "search_board.json"}).read_text()
    extract = base[base.index('    {\n      "id": "extract"') : base.index('    {\n      "id": "browse"')]
    assert extract.removesuffix("      ]\n    },\n") in site
    assert '"ci95": [0.7611, 0.8635]' in site


def test_a_site_row_webench_cant_write_is_kept_as_it_is(tmp_path: Path) -> None:
    base = json.loads((DATA / "base.json").read_text())
    site = json.loads(_export(tmp_path).read_text())
    kept = [row for row in base["tools"][1]["providers"] if row["name"] == "exa.low · agent"]
    assert len(kept) == 1
    assert [row for row in site["tools"][1]["providers"] if row["name"] == "exa.low · agent"] == kept


@pytest.mark.parametrize("named", ["tool", "file", "nowhere"])
def test_a_row_another_judge_scored_never_shares_a_tool_with_the_boards(tmp_path: Path, named: str) -> None:
    base = json.loads((DATA / "base.json").read_text())
    research = base["tools"][1]
    base["judge"] = "older-judge" if named == "file" else "0.9.0"
    research["judge"] = "older-judge"
    if named != "tool":
        del research["judge"]
    if named == "nowhere":
        del base["judge"]
    (tmp_path / "base.json").write_text(json.dumps(base))
    out = tmp_path / "webbench.json"
    done = export_site(
        SiteExportRequest(
            boards={"research": DATA / "research_board.json"},
            base=tmp_path / "base.json",
            out=out,
            stamp=STAMP,
            vendor_configs=DATA / "vendor_configs.toml",
        )
    )
    shown = json.loads(out.read_text())["tools"][1]
    assert shown["judge"] == "0.9.0"
    assert [row["name"] for row in shown["providers"]] == ["parallel.low", "nimble.medium"]
    judge = "an unnamed judge" if named == "nowhere" else "older-judge"
    reasons = {row.vendor_config: row.reason for row in done.left_off}
    assert reasons["exa.low · agent"] == f"judged by {judge}, not the board's 0.9.0"
    assert done.kept == ()


def test_each_tool_names_the_judge_that_scored_it(tmp_path: Path) -> None:
    base = json.loads((DATA / "base.json").read_text())
    site = json.loads(_export(tmp_path, boards={"search": DATA / "search_board.json"}).read_text())
    assert site["tools"][0]["judge"] == "0.9.0"
    assert site["judge"] == base["judge"] == "example-judge (test)"
    assert [tool.get("judge") for tool in site["tools"][1:]] == [tool.get("judge") for tool in base["tools"][1:]]


def test_rows_keep_the_sites_order_and_tiers_count_from_one_over_the_rows_shown(tmp_path: Path) -> None:
    site = json.loads(_export(tmp_path).read_text())
    search, research = site["tools"][0], site["tools"][1]
    assert [row["name"] for row in search["providers"]] == ["exa.low", "parallel.high"]
    assert [(row["name"], row["tier"]) for row in research["providers"]] == [
        ("parallel.low", 2),
        ("exa.low · agent", 2),
        ("nimble.medium", 1),
    ]


def test_quality_is_over_judged_answers_and_counts_nest(tmp_path: Path) -> None:
    site = json.loads(_export(tmp_path).read_text())
    parallel = next(row for row in site["tools"][1]["providers"] if row["name"] == "parallel.low")
    assert parallel["quality"] == {"mean": 0.6, "ci95": [0.5, 0.7]}
    assert (parallel["n_requests"], parallel["n_scored"], parallel["n_judged"]) == (3, 2, 2)
    assert parallel["cost"] == {"per_request_usd": None, "per_1k_usd": None}
    assert parallel["cost_source"] == "unknown"


@pytest.mark.parametrize(
    ("cost", "per_request", "per_1k"),
    [(0.000000123, 1.23e-07, 0.000123), (12.3456789, 12.35, 12350.0), (0.005, 0.005, 5.0)],
)
def test_tiny_and_large_costs_keep_four_significant_figures(
    tmp_path: Path, cost: float, per_request: float, per_1k: float
) -> None:
    board = _search_board()
    rows = [row.model_copy(update={"cost_per_query_usd": cost}) for row in board.tools["search"]]
    path = _written_board(tmp_path, "board.json", board.model_copy(update={"tools": {"search": rows}}))
    site = json.loads(_export(tmp_path, boards={"search": path}).read_text())
    assert {json.dumps(row["cost"]) for row in site["tools"][0]["providers"]} == {
        json.dumps({"per_request_usd": per_request, "per_1k_usd": per_1k})
    }


def _contract_breaks(site: dict[str, Any]) -> list[str]:
    """The rules the site's own data contract test holds webbench.json to."""
    breaks = []
    if [tool["id"] for tool in site["tools"]] != ["search", "research", "extract", "browse"]:
        breaks.append("tool order")
    for tool in site["tools"]:
        labels = [row["label"] for row in tool["providers"]]
        if len(set(labels)) != len(labels):
            breaks.append(f"{tool['id']}: a label twice")
        for row in tool["providers"]:
            shares = [row[key]["mean"] for key in ("quality", "coverage", "success_rate")]
            per_1k = row["cost"]["per_1k_usd"]
            cost_ok = per_1k is None if row["cost_source"] == "unknown" else per_1k is not None and per_1k > 0
            if (
                not row["label"]
                or not all(0 <= share <= 1 for share in shares)
                or not row["latency"]["p50_s"] > 0
                or not cost_ok
                or row["is_webrouter"]
                or not 1 <= row["n_judged"] <= row["n_scored"] <= row["n_requests"] <= tool["n"]
            ):
                breaks.append(f"{tool['id']} {row['name']}")
    return breaks


@pytest.mark.parametrize(
    "update",
    [
        {"quality_scored": {"mean": 0.0, "low": 0.0, "high": 0.0}, "coverage": {"mean": 1.0, "low": 1.0, "high": 1.0}},
        {"latency": {"p50_s": 0.004, "p95_s": 0.01}},
        {"latency": {"p50_s": 3599.999, "p95_s": 86400.0}},
        {"cost_per_query_usd": 0.0},
        {"cost_per_query_usd": 1e-9},
        {"cost_per_query_usd": 25000.0},
        {"n_asked": 10000, "n_answered": 10000, "n_vendor_error": 0, "n_unscored": 9999},
    ],
)
def test_extreme_boards_still_meet_the_sites_contract(tmp_path: Path, update: dict[str, Any]) -> None:
    board = _search_board()
    rows = [VendorConfigResult.model_validate({**row.model_dump(), **update}) for row in board.tools["search"]]
    counts = {"search": max(board.n_prompts["search"], *(row.n_asked for row in rows))}
    extreme = board.model_copy(update={"tools": {"search": rows}, "n_prompts": counts})
    base = json.loads((DATA / "base.json").read_text())
    base["tools"][0]["n"] = counts["search"]
    (tmp_path / "base.json").write_text(json.dumps(base))
    out = tmp_path / "webbench.json"
    try:
        export_site(
            SiteExportRequest(
                boards={"search": _written_board(tmp_path, "board.json", extreme)},
                base=tmp_path / "base.json",
                out=out,
                stamp=STAMP,
                vendor_configs=DATA / "vendor_configs.toml",
            )
        )
    except SiteExportRefused as refused:
        assert "no row to show" in str(refused) or "is tiered on the board but the site can't show it" in str(refused)
        assert not out.exists()
        return
    assert _contract_breaks(json.loads(out.read_text())) == []


def test_every_site_entry_in_the_repo_has_a_unique_name_and_label_per_tool() -> None:
    from webench.config import load_vendor_configs

    shown = [config for config in load_vendor_configs(REPO_CONFIGS).configs.values() if config.site]
    for tool in ("search", "research"):
        mine = [config for config in shown if config.tool == tool]
        assert len({f"{config.vendor}.{config.tier}" for config in mine}) == len(mine)
        assert len({config.site.label for config in mine if config.site}) == len(mine)


@pytest.mark.parametrize(
    ("args", "said"),
    [
        (["--board", "search"], "give tool=path"),
        (["--board", "extract=x.json"], "a board's tool is one of"),
        (["--board", "search=missing.json"], "missing.json"),
    ],
)
def test_bad_board_flags_exit_2_and_write_nothing(tmp_path: Path, args: list[str], said: str) -> None:
    root = _root(tmp_path)
    done = _cli(root, *args, "--base", str(DATA / "base.json"), "--out", "webbench.json", *VERSION_FLAGS)
    assert done.returncode == 2
    assert said in done.stderr
    assert not (root / "webbench.json").exists()


def test_refuses_boards_judged_by_different_scorers(tmp_path: Path) -> None:
    other = _written_board(tmp_path, "s.json", _search_board().model_copy(update={"scorer_version": "1.0.0"}))
    with pytest.raises(SiteExportRefused, match="different scorer versions"):
        _export(tmp_path, boards={"search": other, "research": DATA / "research_board.json"})


def test_refuses_a_board_without_its_tool(tmp_path: Path) -> None:
    with pytest.raises(SiteExportRefused, match="research board has no research results"):
        _export(tmp_path, boards={"research": DATA / "search_board.json"})


def test_refuses_a_base_of_another_schema(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"schema_version": 4, "tools": []}))
    with pytest.raises(SiteExportRefused, match="schema_version is 4"):
        _export(tmp_path, base=base)


def test_refuses_a_legacy_board(tmp_path: Path) -> None:
    legacy = json.loads((DATA / "search_board.json").read_text())
    for key in ("schema_version", "scope", "n_prompts", "job_requests"):
        legacy.pop(key)
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({**legacy, "schema_version": 1}))
    with pytest.raises(SiteExportRefused, match="run `webench board` again"):
        _export(tmp_path, boards={"search": path})


def test_scores_are_written_to_four_places(tmp_path: Path) -> None:
    board = _search_board()
    long = Interval(mean=0.712345678, low=0.61111111, high=0.80999999)
    rows = [row.model_copy(update={"quality_scored": long, "coverage": long}) for row in board.tools["search"]]
    path = _written_board(tmp_path, "board.json", board.model_copy(update={"tools": {"search": rows}}))
    site = json.loads(_export(tmp_path, boards={"search": path}).read_text())
    for row in site["tools"][0]["providers"]:
        assert row["quality"] == row["coverage"] == {"mean": 0.7123, "ci95": [0.6111, 0.81]}


def test_a_board_with_more_prompts_than_the_site_shows_is_refused(tmp_path: Path) -> None:
    board = _search_board()
    path = _written_board(tmp_path, "board.json", board.model_copy(update={"n_prompts": {"search": 13}}))
    with pytest.raises(SiteExportRefused, match="13 prompts and the site shows 12"):
        _export(tmp_path, boards={"search": path})
    assert not (tmp_path / "webbench.json").exists()


def test_a_tiered_row_the_site_cant_show_is_refused(tmp_path: Path) -> None:
    board = _search_board()
    rows = [
        row.model_copy(update={"tier_both_scored": 1}) if row.vendor_config == "you.search@base" else row
        for row in board.tools["search"]
    ]
    path = _written_board(tmp_path, "board.json", board.model_copy(update={"tools": {"search": rows}}))
    with pytest.raises(SiteExportRefused, match="you.search@base is tiered"):
        _export(tmp_path, boards={"search": path})


@pytest.mark.parametrize(("share", "source"), [(1.0, "measured"), (0.6, "list price")])
def test_a_cost_is_measured_only_when_every_call_was(tmp_path: Path, share: float, source: str) -> None:
    board = _search_board()
    rows = [
        row.model_copy(update={"cost_source": "mixed", "measured_cost_share": share}) for row in board.tools["search"]
    ]
    path = _written_board(tmp_path, "board.json", board.model_copy(update={"tools": {"search": rows}}))
    site = json.loads(_export(tmp_path, boards={"search": path}).read_text())
    assert {row["cost_source"] for row in site["tools"][0]["providers"]} == {source}


def _judged_run(tmp_path: Path) -> Path:
    """A judged search run over q1..q4 (q4 in the pick split) on both search configs of the test file, plus one the
    site doesn't show that beats them."""
    loaded = load_vendor_configs(DATA / "vendor_configs.toml")
    by_name = {config.name: (key, config) for key, config in loaded.configs.items()}
    names = {"exa.search@low": 4.0, "parallel.search@high": 6.0, "you.search@base": 9.0}
    run = RunFolder(tmp_path / "run")
    run.root.mkdir()
    shown = [by_name[name][1] for name in names if name in by_name]
    hidden = config("you.search@base")
    entries = manifest_entries([*shown, hidden], loaded.answer_writer)
    run.manifest.write_text(
        manifest()
        .model_copy(update={"answer_writer": loaded.answer_writer, "vendor_configs": entries})
        .model_dump_json()
    )
    asked = [prompt(f"q{i}", "search", "pick" if i == 4 else "test") for i in range(1, 5)]
    run.prompts.write_text("".join(p.model_dump_json(by_alias=True) + "\n" for p in asked))
    hashes = {entry.name: key for key, entry in entries.items()}
    answers = [
        response(p.id, name).model_copy(update={"vendor_config_hash": hashes[name]}) for p in asked for name in names
    ]
    run.responses.write_text("".join(r.model_dump_json() + "\n" for r in answers))
    run.verdicts(SCORER).parent.mkdir()
    run.verdicts(SCORER).write_text(
        "".join(verdict(r, coverage=names[r.vendor_config]).model_dump_json() + "\n" for r in answers)
    )
    return run.root


def test_a_run_folder_is_boarded_over_the_sites_ids_and_configs(tmp_path: Path) -> None:
    ids = tmp_path / "ids.csv"
    ids.write_text("id,tool\nq1,search\nq2,search\nq4,search\nr9,research\n")
    base = json.loads((DATA / "base.json").read_text())
    base["tools"][0]["n"] = 3
    (tmp_path / "base.json").write_text(json.dumps(base))
    out = tmp_path / "webbench.json"
    done = export_site(
        SiteExportRequest(
            boards={"search": _judged_run(tmp_path)},
            base=tmp_path / "base.json",
            out=out,
            stamp=STAMP,
            vendor_configs=DATA / "vendor_configs.toml",
            ids=ids,
        )
    )
    search = json.loads(out.read_text())["tools"][0]
    assert search["n"] == 2
    assert [(row["name"], row["n_requests"], row["tier"]) for row in search["providers"]] == [
        ("exa.low", 2, 2),
        ("parallel.high", 2, 1),
    ]
    assert done.left_off == ()
    assert "q1" not in out.read_text()


def test_a_run_folder_without_ids_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SiteExportRefused, match="give the site's prompt ids with --ids"):
        _export(tmp_path, boards={"search": _judged_run(tmp_path)})
