"""Summary.md."""

from pathlib import Path

from tests.fixtures import config_hash, manifest, prompt, prompts, response
from tests.runner_fakes import run_paths
from webench.report.summary import HEADER, render_summary, write_summary
from webench.runner.run import RunTally

SECRET = "sk-test-0000000000"


def line_with(text: str, word: str) -> str:
    return next(line for line in text.splitlines() if word.lower() in line.lower())


def test_summary_lists_dropped_paused_and_repaid(tmp_path: Path) -> None:
    exa, tavily, you = "exa.search@high", "tavily.search@high", "you.search@high"
    responses = [
        response("q1", exa),
        response("q1", tavily, status="our_error", error=f"402 for key {SECRET}"),
        response("q2", tavily, status="our_error", error=f"402 for key {SECRET}"),
    ]
    outcome = RunTally(
        by_status={"ok": 1, "our_error": 2},
        calls_made=3,
        attempts=3,
        paused_vendors={"tavily": f"3 our_errors in a row: 402 for key {SECRET}"},
        repaid_research=1,
    )

    def redact(text: str) -> str:
        return text.replace(SECRET, "[redacted]")

    text = render_summary(manifest(exa, tavily, you), prompts(2), responses, outcome, redact=redact)

    assert "tavily.search@high" in line_with(text, "Dropped")
    assert "exa.search@high" not in line_with(text, "Dropped")
    assert "no key" not in text
    assert "tavily" in line_with(text, "paused")
    assert "1" in line_with(text, "re-paid")
    assert SECRET not in text

    paths = run_paths(tmp_path)
    write_summary(paths, text)
    assert paths.summary.read_text() == text


def test_summary_rows_are_the_boards_metrics() -> None:
    """One source for every number: the table shows ``metrics``' latency, cost and success, and only ``split``'s
    prompts; spend is by the manifest's vendor."""
    exa = "exa.search@high"
    responses = [
        response("q1", exa, vendor_s=1.0, cost=0.02, writer_s=0.5, writer_cost=0.004),
        response("q2", exa, status="vendor_error"),
        response("q3", exa, vendor_s=3.0, cost=0.04, writer_s=0.5, writer_cost=0.004),
    ]
    reported = [*prompts(2), prompt("q3", "search", split="pick")]

    text = render_summary(manifest(exa), reported, responses, None, redact=lambda t: t)

    row = line_with(text, "| exa.search@high")
    assert row == "| exa.search@high | 1 | 1 | 0 | 0 | 50% | 1.0s | $0.0200 | 0.5s | $0.0040 |"
    assert "exa $0.0600 (reported)" in line_with(text, "Spend")  # every step paid, in any split


def test_summary_shows_the_answer_writer_for_research_it_wrote() -> None:
    reader = "exa.research@high"
    responses = [response("r1", reader, vendor_s=1.0, cost=0.02, writer_s=0.5, writer_cost=0.004)]
    text = render_summary(manifest(reader), prompts(1, "research"), responses, None, redact=lambda t: t)
    assert line_with(text, f"| {reader}").endswith("| 0.5s | $0.0040 |")


def test_summary_groups_each_tool_by_tier_and_says_order_inside_one_is_not_a_rank() -> None:
    names = ("exa.research@high", "exa.research@low", "tavily.research@high", "you.research@high")
    responses = [response("r1", name) for name in names]
    tiers = {
        config_hash("tavily.research@high"): 1,
        config_hash("exa.research@low"): 1,
        config_hash("exa.research@high"): 2,
    }

    text = render_summary(manifest(*names), prompts(1, "research"), responses, None, redact=lambda t: t, tiers=tiers)

    row = "| 1 | 0 | 0 | 0 | 100% | 1.0s | $0.0100 |"
    section = text[text.index("### research") : text.index("## Needs attention")]
    assert section == "\n".join(
        [
            "### research",
            "",
            "Tier 1 is the quality leader and every config it doesn't beat, paired by prompt (it beats one when the "
            "95% bootstrap interval of its lead is above 0); each later tier is the same from its own leader. Order "
            "inside a tier is not a rank.",
            "",
            "#### Tier 1",
            "",
            HEADER,
            "|---|---|---|---|---|---|---|---|",
            f"| exa.research@low {row}",
            f"| tavily.research@high {row}",
            "",
            "#### Tier 2",
            "",
            HEADER,
            "|---|---|---|---|---|---|---|---|",
            f"| exa.research@high {row}",
            "",
            "#### Not scored",
            "",
            HEADER,
            "|---|---|---|---|---|---|---|---|",
            f"| you.research@high {row}",
            "",
            "",
        ]
    )


def test_summary_without_tiers_is_one_table_per_tool() -> None:
    text = render_summary(
        manifest("exa.research@high"), prompts(1), [response("q1", "exa.research@high")], None, redact=str
    )

    assert "Tier" not in text and "#### " not in text


def test_a_tool_with_no_tiered_config_keeps_its_one_table() -> None:
    names = ("exa.research@high", "exa.search@high")
    responses = [response("r1", names[0]), response("q1", names[1])]
    tiers = {config_hash("exa.search@high"): 1}

    text = render_summary(
        manifest(*names), [*prompts(1, "research"), *prompts(1)], responses, None, redact=str, tiers=tiers
    )

    research = text[text.index("### research") : text.index("### search")]
    assert "Tier" not in research and "#### " not in research
    assert "#### Tier 1" in text[text.index("### search") :]
