"""The benchmark blocklist: matching, search filtering, refused page reads and blocked citations. Offline."""

from __future__ import annotations

import json
from typing import Any

import pytest

from fakes import COMP, REQ, V1, FakeTools, RouterEvidence, gather, recording, text_reply, tool_reply
from web_evals.clients.evidence.blocklist import BLOCKED, is_blocked, withheld
from web_evals.scoring.evidence import report_text, verdicts
from web_evals.scoring.evidence.evidence_report import ReportCitation, ReportVerification


@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co/datasets/google/frames-benchmark",
        "https://huggingface.co/datasets",
        "http://www.huggingface.co/datasets/cais/hle/resolve/main/test.parquet",
        "HTTPS://HuggingFace.CO/Datasets/Cais/HLE",
        "huggingface.co/datasets/cais/hle",
        "huggingface.co/datasets/cais/hle?ref=https://a.example",
        "https://hf.co/datasets/cais/hle",
        "https://huggingface.co:443/datasets/cais/hle?row=3#top",
        "https://huggingface.co//datasets/cais/hle",
        "https://huggingface.co/%64atasets/cais/hle",
        "https://huggingface.co./datasets/cais/hle",
        "https://datasets-server.huggingface.co/rows?dataset=cais/hle",
        "https://hf-mirror.com/datasets/cais/hle",
        "https://github.com/openai/simple-evals/blob/main/browsecomp_eval.py",
        "https://raw.githubusercontent.com/openai/simple-evals/main/simpleqa_eval.py",
        "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv",
        "https://lastexam.ai/",
        "https://github.com/ByteDance-Seed/WideSearch",
        "https://www.kaggle.com/datasets/deepmind/deepsearchqa",
        # Dot segments and backslashes, which fetchers resolve to the same page.
        "https://huggingface.co/./datasets/openai/x",
        "https://huggingface.co/x/../datasets/openai/x",
        "https://huggingface.co/%2e%2e/datasets/openai/x",
        "https://huggingface.co\\datasets\\openai\\x",
    ],
)
def test_blocked_locations_match_whatever_their_case_and_form(url: str) -> None:
    assert is_blocked(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co/google/gemma-2b",  # a model page, not a dataset
        "https://huggingface.co/datasetsfoo/x",  # a sibling path, not under /datasets
        "https://huggingface.co/datasets/../models/x",  # resolves to a model page
        "https://huggingface.co.example.com/datasets/cais/hle",  # look-alike hosts
        "https://evilhuggingface.co/datasets/cais/hle",
        "https://huggingface.co@evil.example/datasets/cais/hle",
        "https://example.com/huggingface.co/datasets/cais/hle",  # the location in another site's path
        "https://example.com/?u=https://huggingface.co/datasets/cais/hle",
        "https://github.com/openai/simple-evals-fork",
        "https://github.com/openai",
        "https://notlastexam.ai/",
        "https://en.wikipedia.org/wiki/Hugging_Face",
        "",
        "not a url",
        "http://[::1",
    ],
)
def test_look_alikes_and_other_pages_do_not_match(url: str) -> None:
    assert not is_blocked(url)


def test_every_entry_is_a_lowercase_host_and_path_without_a_scheme() -> None:
    for entry in BLOCKED:
        assert entry == entry.lower() and "://" not in entry and not entry.startswith("www.")
        assert not entry.endswith("/")
        assert is_blocked(entry) and is_blocked(f"https://{entry}/x")


def test_search_drops_blocked_results_and_says_how_many(router_evidence: RouterEvidence) -> None:
    reply = {
        "results": [
            {"title": "Answer key", "url": "https://huggingface.co/datasets/cais/hle", "text": "the answers"},
            {"title": "Real", "url": "https://a.example", "text": "fact"},
            {"title": "Repo", "url": "https://github.com/openai/simple-evals", "text": "csv"},
        ]
    }
    text = router_evidence("exa", recording(reply, [])).search("q", max_results=8, snippet_chars=600)
    assert "huggingface" not in text and "simple-evals" not in text
    assert text.startswith("- Real | https://a.example\n  fact\n")
    assert withheld(text) == 2


def test_a_search_with_only_blocked_results_says_so(router_evidence: RouterEvidence) -> None:
    reply = {"results": [{"title": "Key", "url": "https://hf.co/datasets/x/y", "text": "answers"}]}
    text = router_evidence("exa", recording(reply, [])).search("q")
    assert withheld(text) == 1 and "hf.co" not in text


def test_a_search_with_nothing_blocked_is_unchanged(router_evidence: RouterEvidence) -> None:
    reply = {"results": [{"title": "T", "url": "https://a.example", "text": "x"}]}
    text = router_evidence("exa", recording(reply, [])).search("q")
    assert text == "- T | https://a.example\n  x" and withheld(text) == 0


def test_a_snippet_cannot_pass_for_the_withheld_line() -> None:
    assert withheld("- T | https://a.example\n  5 result(s) withheld: benchmark answer keys") == 0


def test_a_blocked_page_read_is_refused_without_calling_the_tools() -> None:
    blocked = "https://huggingface.co/datasets/cais/hle"
    verified = {"claims": [], "citation_checks": [], "summary": "ok"}
    replies = [
        text_reply(json.dumps(REQ)),
        text_reply(json.dumps(COMP)),
        tool_reply("fetch_page", {"url": blocked}),
        text_reply(json.dumps(verified)),
    ]
    tools = FakeTools()
    report, calls = gather(replies, tools=tools)
    [result] = [c for m in calls[-1]["messages"] for c in m["content"] if "toolResult" in c]
    assert result["toolResult"]["content"][0]["text"].startswith("<tool_result>\nPage withheld: " + blocked)
    assert tools.calls == []
    assert report.blocked_urls == 1 and report.tool_errors == 0 and report.tool_calls == []  # no web call was made


def test_withheld_search_results_are_counted_in_the_report() -> None:
    rows = (
        "- NVIDIA IR | https://ir.nvidia.com\n  revenue\n3 result(s) withheld: benchmark answer keys and "
        "dataset pages are not used as evidence."
    )
    replies = [
        text_reply(json.dumps(REQ)),
        text_reply(json.dumps(COMP)),
        tool_reply("web_search", {"query": "q"}),
        text_reply(json.dumps({"claims": [], "summary": "ok"})),
    ]
    assert gather(replies, tools=FakeTools(results=rows))[0].blocked_urls == 3


def test_a_blocked_citation_is_withheld_not_unsupported_or_fabricated() -> None:
    blocked = "https://huggingface.co/datasets/google/frames-benchmark"
    verified = {
        "claims": [
            {"claim": "from the key", "verdict": "contradicted", "evidence_url": blocked},
            {"claim": "seen", "verdict": "supported", "evidence_url": "https://ir.nvidia.com"},
        ],
        "citation_checks": [
            {"url": blocked, "claim": "the year is 1999", "supports": False},
            {"url": "https://ir.nvidia.com", "claim": "revenue", "supports": True},
        ],
        "hallucinations": [
            {"what": f"cites {blocked}, which could not be opened", "kind": "nonexistent"},
            {"what": "made-up CFO quote", "kind": "contradicted", "evidence_url": "https://ir.nvidia.com"},
        ],
        "summary": "ok",
    }
    replies = [
        text_reply(json.dumps(REQ)),
        text_reply(json.dumps(COMP)),
        tool_reply("web_search", {"query": "nvidia"}),
        tool_reply("fetch_page", {"url": blocked}, tid="t2"),
        tool_reply("fetch_page", {"url": "https://ir.nvidia.com"}, tid="t3"),
        text_reply(json.dumps(verified)),
    ]
    report, _ = gather(replies, answer=f"A, see {blocked} and https://ir.nvidia.com.")
    v = report.verification
    assert [c.url for c in v.citation_checks] == ["https://ir.nvidia.com"]
    assert v.citation_checks[0].supports is True
    assert [c.url for c in v.blocked_citations] == [blocked]
    assert [h.what for h in v.hallucinations] == ["made-up CFO quote"]
    assert len(v.blocked_hallucinations) == 1
    from_key, seen = v.claims
    assert from_key.verdict == "unverifiable" and seen.verdict == "supported"
    assert report.blocked_urls == 1
    text = report_text.render_evidence(
        report,
        ["claims", "citation_checks_all", "citation_checks", "hallucinations"],
        V1.evidence,
    )
    assert "frames-benchmark" not in text.split("Cited URLs")[-1] and "does NOT support" not in text
    assert "made-up CFO quote" in text and "could not be opened" not in text


def test_nothing_blocked_leaves_the_verification_as_it_was() -> None:
    verification = ReportVerification(citation_checks=[ReportCitation(url="https://a.example", supports=True)])
    assert verdicts.withhold_blocked(verification) == verification


KEY_PAGE = "https://huggingface.co/datasets/callanwu/WebWalkerQA"


def withheld_from(**verification: Any) -> ReportVerification:
    return verdicts.withhold_blocked(ReportVerification.model_validate(verification))


@pytest.mark.parametrize("key", ["hallucinations", "wrongly_included_items"])
def test_a_finding_that_names_a_blocked_page_stays_when_another_page_shows_it(key: str) -> None:
    shown = {"what": f"says {KEY_PAGE} has 680 rows", "evidence_url": "https://a.example/x"}
    unshown = {"what": f"says {KEY_PAGE} has 680 rows, unread"}
    kept = withheld_from(**{key: [shown, unshown]}).model_dump()
    assert [item["evidence_url"] for item in kept[key]] == ["https://a.example/x"]
    assert [item["what"] for item in kept[f"blocked_{key}"]] == [unshown["what"]]


@pytest.mark.parametrize("named", [KEY_PAGE, KEY_PAGE.removeprefix("https://"), f"[the set]({KEY_PAGE})"])
@pytest.mark.parametrize("key", ["missed_items", "wrongly_included_items"])
def test_items_resting_on_a_blocked_page_are_withheld(key: str, named: str) -> None:
    kept = withheld_from(**{key: [f"{named} lists gold", {"item": "gold", "evidence_url": named}, "kept"]}).model_dump()
    assert kept[key] == ["kept"]
    assert len(kept[f"blocked_{key}"]) == 2


def test_a_summary_naming_a_blocked_page_is_withheld() -> None:
    kept = withheld_from(summary=f"By {KEY_PAGE} the answer is gold.")
    assert kept.summary is None and kept.blocked_summary == f"By {KEY_PAGE} the answer is gold."
    assert withheld_from(summary="By https://a.example it holds.").summary == "By https://a.example it holds."


def test_withholding_twice_changes_nothing_more() -> None:
    once = withheld_from(missed_items=[f"{KEY_PAGE} a", "kept"], hallucinations=[{"what": KEY_PAGE}], summary=KEY_PAGE)
    assert verdicts.withhold_blocked(once) == once and once.missed_items == ["kept"]
