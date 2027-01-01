import json
from pathlib import Path

from webench.router.tool_choice import ChoiceRow, normalize_tool, read_rows, score_choices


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
