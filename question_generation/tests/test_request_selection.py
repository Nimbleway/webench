"""Choosing user-task seeds before spending model calls."""

import json
from pathlib import Path

import pytest

from question_generation import cli, request_selection


def row(id_: str, query: str, *, tool: str = "search", category: str = "shopping") -> dict[str, str]:
    """A minimal request row."""

    return {"id": id_, "query": query, "tool": tool, "category": category}


def test_scoring_favours_structured_web_tasks_over_private_or_subjective_requests() -> None:
    strong = request_selection.score(row("a", "current official price table for Figma seats in Germany"))
    private = request_selection.score(row("b", "should I use my wife's doctor note to get a refund"))
    vague = request_selection.score(row("c", "best laptop"))
    assert strong.keepable
    assert strong.score > private.score
    assert strong.score > vague.score
    assert not private.keepable


def test_profiles_make_different_bets() -> None:
    loose = row("a", "current official price table for Figma seats in Germany")
    plain = row("b", "find the board members of a regional water authority", category="gov/legal")
    assert request_selection.score(loose, "strict").keepable
    assert request_selection.score(plain, "separation").score > request_selection.score(plain, "balanced").score


def test_research_requests_that_should_separate_effort_tiers_get_marked() -> None:
    request = row(
        "r",
        "compare filing deadlines and requirements across multiple official sources for California benefit plans",
        tool="research",
        category="gov/legal",
    )
    scored = request_selection.score(request)
    assert "likely_effort_tier_separation" in scored.reasons
    assert scored.keepable


def test_choose_spreads_across_tools_and_categories() -> None:
    rows = [
        request_selection.score(row("s1", "current official price table for Figma seats in Germany")),
        request_selection.score(row("s2", "latest county permit requirements for a food truck in Austin")),
        request_selection.score(
            row(
                "r1",
                "compare current official filing deadlines and requirements for three Delaware business licenses",
                tool="research",
                category="gov/legal",
            )
        ),
    ]
    chosen = request_selection.choose(rows, limit=3, per_tool=1, seed=0)
    assert [r.row["tool"] for r in chosen] == ["research", "search"]


def test_report_keeps_request_text_out() -> None:
    scored = [request_selection.score(row("s", "current official price table for Figma seats in Germany"))]
    report = json.dumps(request_selection.report(scored, scored))
    assert "Figma" not in report
    assert "current official" not in report
    assert "private_hash" in report


def test_rank_requests_command_writes_selection_and_private_safe_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    requests = tmp_path / "requests.jsonl"
    requests.write_text(
        "".join(
            json.dumps(r) + "\n"
            for r in [row("s", "current official price table for Figma seats in Germany"), row("bad", "best laptop")]
        )
    )
    out, report = tmp_path / "selected.jsonl", tmp_path / "report.json"
    cli.run_rank_requests(
        cli.command(
            [
                "rank-requests",
                "--requests",
                str(requests),
                "--out",
                str(out),
                "--report",
                str(report),
                "--profile",
                "strict",
            ]
        )
    )
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == ["s"]
    assert "Figma" not in report.read_text()
    assert json.loads(report.read_text())["profile"] == "strict"
    assert "no model calls" in capsys.readouterr().out


def test_invalid_requests_are_refused(tmp_path: Path) -> None:
    requests = tmp_path / "requests.jsonl"
    requests.write_text(json.dumps({"id": "x", "query": "q", "tool": "browse", "category": "shopping"}) + "\n")
    with pytest.raises(SystemExit, match="browse"):
        cli.run_rank_requests(
            cli.command(
                [
                    "rank-requests",
                    "--requests",
                    str(requests),
                    "--out",
                    str(tmp_path / "o"),
                    "--report",
                    str(tmp_path / "r"),
                ]
            )
        )
