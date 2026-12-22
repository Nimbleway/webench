"""The frozen key rules: exact values for fixed inputs, so a change to how a key is built fails here."""

from __future__ import annotations

import pytest

from web_evals import JUDGE_VERSION
from web_evals.scoring.evidence import evidence_keys
from web_evals.scoring.judge_version import load_version

SCHEMA = {"type": "object", "properties": {"b": 1, "a": 2}}


@pytest.mark.parametrize(
    ("schema", "expected"),
    [(None, "66eb3ba61b457e11e28ff4ad618a1c3b"), (SCHEMA, "9ba3e4aa137d9e8606bc99de40cf962c")],
)
def test_evidence_key_golden_value(schema: object, expected: str) -> None:
    assert evidence_keys.evidence_key("web-evals-v1.0", "Q?", "A.", schema) == expected


@pytest.mark.parametrize(
    ("schema", "expected"),
    [(None, "f4614f0752583d41d0444fdfcd8cd3d7"), (SCHEMA, "d0151ca6dbe735251e34b50cd818c219")],
)
def test_question_key_golden_value(schema: object, expected: str) -> None:
    assert evidence_keys.question_key("web-evals-v1.0", "Q?", schema) == expected


@pytest.mark.parametrize(
    ("question", "provider"),
    [
        ("Q?", "exa"),
        ("Who is the CEO of Microsoft?", "parallel"),
        ("When did the Berlin Wall fall?", "nimble"),
    ],
)
def test_evidence_provider_golden_pick(question: str, provider: str) -> None:
    key = evidence_keys.question_key("web-evals-v1.0", question, None)
    assert evidence_keys.evidence_provider(load_version("web-evals-v1.0").evidence.search_providers, key) == provider


def test_evidence_key_is_the_version_question_answer_and_schema() -> None:
    key = evidence_keys.evidence_key(JUDGE_VERSION, "Q?", "A.", None)
    assert key != evidence_keys.evidence_key(JUDGE_VERSION, "Q?", "A. changed", None)
    assert key != evidence_keys.evidence_key("web-evals-v1.1", "Q?", "A.", None)
    assert key != evidence_keys.evidence_key(JUDGE_VERSION, "Q?", "A.", {"type": "object"})


def test_an_excluded_pick_moves_to_another_provider_the_same_way() -> None:
    providers = ["nimble", "exa", "parallel"]
    assert evidence_keys.evidence_provider(providers, "00000001") == "exa"
    assert evidence_keys.evidence_provider(providers, "00000001", exclude=["nimble"]) == "exa"
    assert evidence_keys.evidence_provider(providers, "00000001", exclude=["exa"]) == "parallel"  # 1 % 2 over the rest


def test_several_excluded_providers_leave_the_pick_to_the_rest() -> None:
    providers = ["nimble", "exa", "parallel"]
    assert evidence_keys.evidence_provider(providers, "00000001", exclude=["exa", "parallel"]) == "nimble"
    assert evidence_keys.evidence_provider(providers, "00000000", exclude=["nimble", "parallel"]) == "exa"
    assert evidence_keys.evidence_provider(providers, "00000002", exclude=["nimble", "exa"]) == "parallel"


def test_excluding_the_only_provider_keeps_it() -> None:
    assert evidence_keys.evidence_provider(["exa"], "00000001", exclude=["exa"]) == "exa"
