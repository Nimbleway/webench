import json
import shutil
from pathlib import Path

from tests.test_router_e2e import build_candidate
from webench.router.tool_choice import (
    ChoiceRow,
    RouterToolChoiceRequest,
    compare_to_assistant,
    diagnostics,
    normalize_tool,
    read_rows,
    router_tool_choice,
    score_choices,
)


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_normalize_tool_maps_mcp_names() -> None:
    assert normalize_tool("exa.search") == "search"
    assert normalize_tool("nimble_research") == "research"
    assert normalize_tool("fetch_raw") == "extract"
    assert normalize_tool("web-browse") == "browse"
    assert normalize_tool("budget_status") is None


def test_read_rows_uses_frozen_labels_and_assistant_choices(tmp_path: Path) -> None:
    labels = tmp_path / "labels.jsonl"
    choices = tmp_path / "choices.jsonl"
    write_jsonl(
        labels,
        [
            {"id": "a", "query": "one", "label_validation": {"label": "search"}},
            {"id": "b", "question": "two", "tool": "research"},
            {"id": "c", "query": "three", "tool": "search"},
            {"id": "d", "query": "four", "tool": "unknown"},
        ],
    )
    write_jsonl(choices, [{"id": "a", "tool": "web_search"}, {"id": "b", "assistant_tool": "deep_research"}])

    rows, left_out = read_rows(labels, choices)

    assert rows == [
        ChoiceRow(id="a", query="one", truth="search", assistant="search"),
        ChoiceRow(id="b", query="two", truth="research", assistant="research"),
    ]
    assert left_out == {"no_assistant_choice": 1, "no_truth_label": 1}


def test_score_choices_compares_assistant_and_router() -> None:
    rows = [
        ChoiceRow(id="a", query="one", truth="search", assistant="search"),
        ChoiceRow(id="b", query="two", truth="research", assistant="search"),
        ChoiceRow(id="c", query="three", truth="research", assistant="research"),
    ]

    results = score_choices(rows, {"table": {"a": "search", "b": "research", "c": "research"}}, seed=0, resamples=10)

    assert [result.policy for result in results] == ["assistant", "table"]
    assert results[0].score.accuracy == 2 / 3
    assert results[1].score.accuracy == 1


def test_compare_to_assistant_names_clear_router_win() -> None:
    rows = [
        ChoiceRow(id="a", query="one", truth="search", assistant="research"),
        ChoiceRow(id="b", query="two", truth="search", assistant="research"),
        ChoiceRow(id="c", query="three", truth="research", assistant="research"),
        ChoiceRow(id="d", query="four", truth="research", assistant="search"),
    ]

    report = compare_to_assistant(
        rows, {"table": {"a": "search", "b": "search", "c": "research", "d": "research"}}, seed=0, resamples=50
    )

    assert len(report) == 1
    assert report[0].policy == "table"
    assert report[0].macro_f1_delta_vs_assistant > 0
    assert report[0].macro_f1_delta_ci95[0] > 0
    assert report[0].conclusion == "beats_assistant"


def test_diagnostics_names_router_training_bottlenecks() -> None:
    rows = [
        ChoiceRow(id="a", query="one", truth="research", assistant="research"),
        ChoiceRow(id="b", query="two", truth="research", assistant="search"),
        ChoiceRow(id="c", query="three", truth="search", assistant="search"),
    ]

    report = diagnostics(
        rows,
        {
            "table": {"a": "research", "b": "search", "c": "search"},
            "two_stage": {"a": "search", "b": "search", "c": "search"},
        },
    )

    assert report.policy_errors["table"] == {"research->search": 1}
    assert [(b.policy, b.issue, b.count) for b in report.bottlenecks] == [
        ("assistant", "research_recall", 1),
        ("table", "research_recall", 1),
        ("two_stage", "stage2_threshold_too_conservative", 2),
    ]


def test_tool_choice_can_score_a_packaged_data_folder(tmp_path: Path) -> None:
    candidate, release = build_candidate(tmp_path, depth=True)
    package = tmp_path / "package" / "data"
    package.mkdir(parents=True)
    shutil.copy(candidate / "tool_table.json", package / "tool_table.json")
    shutil.copy(candidate / "stage2.json", package / "stage2.json")
    labels = tmp_path / "labels.jsonl"
    choices = tmp_path / "choices.jsonl"
    write_jsonl(labels, [{"id": "a", "query": "Compare electric cars", "tool": "research"}])
    write_jsonl(choices, [{"id": "a", "assistant_tool": "search"}])

    out = router_tool_choice(
        RouterToolChoiceRequest(
            candidate=package,
            labels=labels,
            assistant_choices=choices,
            release=release,
            out=tmp_path / "tool-choice.json",
            resamples=10,
        )
    ).result

    assert out.rows == 1
    assert out.candidate_files.keys() == {"tool_table.json", "stage2.json"}
    assert [result.policy for result in out.results] == ["assistant", "table", "two_stage"]
    assert [comparison.policy for comparison in out.comparisons] == ["table", "two_stage"]
