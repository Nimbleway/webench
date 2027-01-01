"""Auditing offline labels before they train routers."""

import json
from pathlib import Path

import pytest

from question_generation import cli, label_audit


def labelled_row(id_: str, query: str, *, split: str = "train", margin: float = 0.08) -> dict[str, object]:
    """A minimal row whose label was produced by a blind paired run."""

    return {
        "id": id_,
        "query": query,
        "split": split,
        "label_validation": {
            "label": "research" if "compare" in query else "search",
            "margin": margin,
            "cost_usd": 0.03,
            "latency_s": 4.2,
            "judge_version": "web-evals-2026-12-31",
            "provider_configs": ["exa.search@low", "exa.research@low"],
            "answer_order_seed": 41,
            "arms_hidden": True,
            "same_prompt": True,
            "evidence_independent": True,
            "labels_frozen": True,
        },
    }


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_label_audit_passes_blind_frozen_labels_split_from_final() -> None:
    result = label_audit.audit(
        [
            labelled_row("train-1", "compare official filing requirements across states"),
            labelled_row("final-1", "current official price for an enterprise plan", split="final"),
        ]
    )
    assert result.passed
    assert result.by_split == {"train": 1, "final": 1}
    assert result.by_label == {"research": 1, "search": 1}


def test_label_audit_rejects_leaky_or_weak_labels() -> None:
    row = labelled_row("weak", "compare official filing requirements across states", margin=0.01)
    row["label_validation"]["arms_hidden"] = False  # type: ignore[index]
    result = label_audit.audit([row])
    assert not result.passed
    assert any("arms_hidden" in error for error in result.errors)
    assert any("below 0.02" in error for error in result.errors)


def test_label_audit_rejects_question_leakage_across_splits() -> None:
    result = label_audit.audit(
        [
            labelled_row("train-1", "current official price for an enterprise plan"),
            labelled_row("final-1", "Current official price for an enterprise plan", split="final"),
        ]
    )
    assert not result.passed
    assert any("question text appears in both train and final" in error for error in result.errors)


def test_audit_labels_command_writes_report_without_model_calls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    questions = tmp_path / "labelled.jsonl"
    report = tmp_path / "label_audit.json"
    write_jsonl(
        questions,
        [
            labelled_row("train-1", "compare official filing requirements across states"),
            labelled_row("final-1", "current official price for an enterprise plan", split="final"),
        ],
    )
    cli.run_audit_labels(cli.command(["audit-labels", "--questions", str(questions), "--report", str(report)]))
    assert json.loads(report.read_text())["passed"] is True
    assert "no model calls" in capsys.readouterr().out


def test_audit_labels_command_fails_when_labels_are_not_safe(tmp_path: Path) -> None:
    questions = tmp_path / "labelled.jsonl"
    report = tmp_path / "label_audit.json"
    write_jsonl(questions, [labelled_row("weak", "current official price for an enterprise plan", margin=0.0)])
    with pytest.raises(SystemExit) as exit_:
        cli.run_audit_labels(cli.command(["audit-labels", "--questions", str(questions), "--report", str(report)]))
    assert exit_.value.code == 1
    assert json.loads(report.read_text())["passed"] is False
