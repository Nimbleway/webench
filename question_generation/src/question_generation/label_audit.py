"""Audit offline primitive labels before they train or evaluate routers."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from question_generation.records import Json
from question_generation.selection import norm

REQUIRED_VALIDATION_FIELDS = (
    "label",
    "margin",
    "judge_version",
    "provider_configs",
    "answer_order_seed",
    "arms_hidden",
    "same_prompt",
    "evidence_independent",
    "labels_frozen",
)
VALID_SPLITS = {"train", "validation", "final"}


@dataclass(frozen=True)
class Audit:
    """The result of checking a labelled dataset."""

    rows: int
    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    by_split: dict[str, int]
    by_label: dict[str, int]


class LabelAuditError(ValueError):
    """A labelled dataset is malformed."""


def read_jsonl(path: Path) -> list[Json]:
    """Every JSON Lines row."""

    with path.open() as f:
        return [json.loads(line) for line in f]


def _text(row: Json) -> str:
    return str(row.get("query") or row.get("question") or "")


def _audit_validation(label: Json, line: int, min_margin: float, errors: list[str]) -> None:
    missing = [field for field in REQUIRED_VALIDATION_FIELDS if field not in label]
    if missing:
        errors.append(f"line {line}: label_validation missing {missing}")
    for field in ("arms_hidden", "same_prompt", "evidence_independent", "labels_frozen"):
        if label.get(field) is not True:
            errors.append(f"line {line}: label_validation.{field} must be true")
    try:
        margin = abs(float(label.get("margin", 0)))
    except (TypeError, ValueError):
        errors.append(f"line {line}: label_validation.margin must be numeric")
        margin = 0
    if margin < min_margin:
        errors.append(f"line {line}: label_validation.margin below {min_margin:g}")
    if not label.get("judge_version"):
        errors.append(f"line {line}: missing judge_version")
    if not isinstance(label.get("provider_configs"), list) or len(label.get("provider_configs", [])) < 2:
        errors.append(f"line {line}: provider_configs must name at least two arms")


def _audit_leakage(
    row: Json, line: int, seen_ids: dict[str, str], seen_text: dict[str, str], errors: list[str]
) -> None:
    row_id = str(row.get("id") or "")
    split = str(row.get("split") or "")
    if row_id:
        if row_id in seen_ids and seen_ids[row_id] != split:
            errors.append(f"line {line}: id appears in both {seen_ids[row_id]} and {split}")
        seen_ids.setdefault(row_id, split)
    key = norm(_text(row))
    if key:
        if key in seen_text and seen_text[key] != split:
            errors.append(f"line {line}: question text appears in both {seen_text[key]} and {split}")
        seen_text.setdefault(key, split)


def audit(rows: list[Json], *, min_margin: float = 0.02) -> Audit:
    """Check labels are blind, frozen and split-clean."""

    errors: list[str] = []
    warnings: list[str] = []
    by_split: Counter[str] = Counter()
    by_label: Counter[str] = Counter()
    seen_ids: dict[str, str] = {}
    seen_text: dict[str, str] = {}

    for line, row in enumerate(rows, 1):
        row_id = str(row.get("id") or "")
        split = str(row.get("split") or "")
        label = row.get("label_validation")
        if not row_id:
            errors.append(f"line {line}: missing id")
        if split not in VALID_SPLITS:
            errors.append(f"line {line}: split must be one of {sorted(VALID_SPLITS)}")
        else:
            by_split[split] += 1
        if not isinstance(label, dict):
            errors.append(f"line {line}: missing label_validation")
            continue

        _audit_validation(label, line, min_margin, errors)
        by_label[str(label.get("label") or "")] += 1
        _audit_leakage(row, line, seen_ids, seen_text, errors)

    if "final" not in by_split:
        warnings.append("no final split present")
    if len(by_label) < 2:
        warnings.append("only one label present")
    return Audit(
        rows=len(rows),
        passed=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        by_split=dict(by_split),
        by_label=dict(by_label),
    )


def report(result: Audit) -> Json:
    """A JSON-safe audit report."""

    return {
        "rows": result.rows,
        "passed": result.passed,
        "errors": list(result.errors),
        "warnings": list(result.warnings),
        "by_split": result.by_split,
        "by_label": result.by_label,
    }
