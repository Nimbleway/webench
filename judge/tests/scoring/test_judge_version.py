"""A version file is checked when it is loaded, and the dimensions come from it."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from pydantic import ValidationError

from fakes import score_record
from web_evals import DIMENSIONS, JUDGE_VERSION, Dimension
from web_evals.harness import report_html, summary
from web_evals.scoring.evidence.evidence_report import EvidenceReport
from web_evals.scoring.judge_version import VERSIONS_DIR, JudgeVersion
from web_evals.scoring.replies import DimensionGrade
from web_evals.scoring.scorer import score_answer


def _v1() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((VERSIONS_DIR / f"{JUDGE_VERSION}.json").read_text(encoding="utf-8"))
    return data


def _broken(path: str, value: Any) -> dict[str, Any]:
    """v1.0's file with the key at dotted ``path`` set to ``value`` (None removes it)."""
    data = copy.deepcopy(_v1())
    *parents, last = path.split(".")
    node = data
    for key in parents:
        node = node[key]
    if value is None:
        del node[last]
    else:
        node[last] = value
    return data


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        # A misspelled dimension would otherwise score that dimension without the fact-check.
        ("evidence.metric_sections.factual_acuracy", ["claims"], "no dimension named factual_acuracy"),
        ("evidence.metric_sections.coverage", ["claims", "clams"], "no report section clams"),
        ("evidence.score_without_evidence", ["sources_cited", "result_qualty"], "no dimension named result_qualty"),
        ("metrics.coverage.prompt", "Judge {question} against {reference}", "unknown placeholder reference"),
        ("metrics.schema_compliance.prompt", "{question} {answer}", "unknown placeholder question"),
        ("metrics", {}, "at least one dimension"),
        # Text in a tag quote() doesn't know could close it and pass for instructions.
        ("metrics.coverage.prompt", "<notes>{answer}</notes>", "not in prompt_data.DATA_TAGS.*: notes"),
        ("evidence.tool_result", "<Page>{result}</Page>", "not in prompt_data.DATA_TAGS.*: page"),
    ],
)
def test_a_version_file_with_a_name_that_refers_to_nothing_fails_at_load(path: str, value: Any, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        JudgeVersion.model_validate(_broken(path, value))


def test_a_version_without_a_dimension_scores_only_its_own() -> None:
    data = _broken("metrics.coverage", None)
    del data["evidence"]["metric_sections"]["coverage"]
    version = JudgeVersion.model_validate(data)
    blob = score_answer(
        question="q",
        answer="a",
        grade=lambda _dimension, _prompt: DimensionGrade(score=5, text="ok"),
        version_file=version,
        evidence=EvidenceReport.model_validate({}),
    )
    assert tuple(blob) == version.dimensions == tuple(d for d in DIMENSIONS if d != "coverage")


def test_the_report_lists_the_dimensions_the_results_were_scored_on() -> None:
    scored = score_record(judge_version="other", dimensions={"a": Dimension(score=4.0, text="", status="scored")})
    assert list(summary.summarize([scored]).dimensions) == ["a"]
    # An answer that failed before scoring: its version's dimensions.
    failed = score_record(judgement=None, error="boom")
    assert tuple(summary.summarize([failed]).dimensions) == DIMENSIONS
    page = report_html.render_html([scored], summary.summarize([scored]))
    assert "<th>a</th>" in page and "<th>coverage</th>" not in page


@pytest.mark.parametrize("content", [{}, {"version": "web-evals-v9.9"}])
def test_a_version_file_without_its_own_name_is_unknown(
    content: dict[str, Any], tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from web_evals.scoring import judge_version

    (tmp_path / "web-evals-v0.1.json").write_text(json.dumps(content), encoding="utf-8")
    monkeypatch.setattr(judge_version, "VERSIONS_DIR", tmp_path)
    with pytest.raises(ValueError, match="unknown judge version"):
        judge_version.load_version("web-evals-v0.1")
