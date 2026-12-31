"""Links in the fact-checker's report that ``test_links_glued_to_other_text.py`` leaves out: hosts in other scripts,
an allowed link that goes on past ``*`` or another script, a host's other spellings, and long runs. Offline."""

from __future__ import annotations

import time
from typing import Any

import pytest

from web_evals.scoring.evidence.evidence_report import ReportVerification
from web_evals.scoring.evidence.verdicts import withhold_blocked

NAMES_A_BLOCKED_PAGE = "invented, see https://huggingface.co/datasets/callanwu/WebWalkerQA for gold"


def _is_withheld(**finding: str) -> bool:
    given = ReportVerification.model_validate({"hallucinations": [finding]})
    report = withhold_blocked(given)
    assert len(report.hallucinations) + len(report.blocked_hallucinations) == 1
    return bool(report.blocked_hallucinations)


@pytest.mark.parametrize("evidence", ["https://例え.jp/x", "例え.jp/x", "пример.рф/x", "example.рф/x", "café.fr/x"])
def test_a_host_in_another_script_is_a_link_that_decides_as_evidence(evidence: str) -> None:
    assert not _is_withheld(what=NAMES_A_BLOCKED_PAGE, evidence_url=evidence)


@pytest.mark.parametrize(
    "allowed",
    [
        "https://a.example/数据/https://lastexam.ai",
        "https://a.example/数/据/https://lastexam.ai",
        "https://a.example/数据?u=https://lastexam.ai",
        "https://web.archive.org/web/2024*/https://lastexam.ai",
        "https://例え.jp/https://lastexam.ai",
        "https://localhost/https://lastexam.ai",
        "https://a.example#u=lastexam.ai",
    ],
)
def test_an_allowed_link_going_on_past_other_characters_is_not_the_blocked_address_in_it(allowed: str) -> None:
    assert not _is_withheld(what=allowed)
    assert not _is_withheld(what=NAMES_A_BLOCKED_PAGE, evidence_url=allowed)


@pytest.mark.parametrize(
    "blocked",
    [
        "LastExam.ai",
        "HTTPS://LastExam.AI",
        "https://huggingface.co:443/datasets/x",
        "huggingface.co./datasets/x",
        "https://lastexam.ai上有680行",
    ],
)
def test_a_blocked_host_is_found_however_it_is_spelled(blocked: str) -> None:
    assert _is_withheld(what=blocked)
    assert _is_withheld(what="invented", evidence_url=blocked)


@pytest.mark.parametrize("run", ["a--", "a-", "a_", "1.", "1.12"])
def test_a_long_run_without_a_space_is_read_in_time_proportional_to_its_length(run: str) -> None:
    finding: dict[str, Any] = {"what": run * (100_000 // len(run))}
    started = time.perf_counter()
    withheld = _is_withheld(**finding)
    seconds = time.perf_counter() - started
    assert not withheld
    assert seconds < 2
