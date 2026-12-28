"""``Judge.evidence_sha256``: whether two judges gather and show the same evidence."""

from collections.abc import Callable
from typing import Any

import pytest

from fakes import JUDGE_MODEL, ShipVersion
from web_evals import Judge

OTHER_MODEL = "openrouter/z-ai/glm-5"
CHANGED = "web-evals-v1.1"
Change = Callable[[dict[str, Any]], object]


def digest(version: str = "web-evals-v1.0", *, judge: str = JUDGE_MODEL, verifier: str = JUDGE_MODEL) -> str:
    made = Judge(model={"judge": judge, "verifier": verifier}, valar_api_key="valar-test", version=version)
    return made.evidence_sha256


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda d: d["evidence"].update(repair_prompt="Reply with JSON only."), id="evidence prompt"),
        pytest.param(lambda d: d["evidence"]["budgets"].update(max_claims=9), id="evidence budget"),
        pytest.param(lambda d: d["answer_format"].update(max_chars=99999), id="answer_format"),
        pytest.param(lambda d: d["params"]["verifier"].update(max_tokens=8001), id="verifier params"),
        pytest.param(lambda d: d["params"]["thinking_budget"]["verifier"].update(verify=4097), id="verifier budget"),
        pytest.param(lambda d: d["params"]["effort"]["verifier"].update(verify="low"), id="verifier effort"),
    ],
)
def test_the_digest_is_one_per_version_and_changes_with_what_decides_the_evidence(
    change: Change, ship_version: ShipVersion
) -> None:
    ship_version(CHANGED)
    unchanged = digest(CHANGED)
    assert digest(CHANGED) == unchanged
    ship_version(CHANGED, change)
    assert digest(CHANGED) != unchanged


def test_the_digest_changes_with_the_verifier_model() -> None:
    assert digest(verifier=OTHER_MODEL) != digest()


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda d: d["metrics"]["coverage"].update(prompt="Judge {question}: {answer}"), id="metrics"),
        pytest.param(lambda d: d["scoring"].update(strict_json_retry="Reply with JSON only."), id="scoring"),
        pytest.param(lambda d: d["params"]["judge"].update(max_tokens=1025), id="judge params"),
        pytest.param(lambda d: d["params"]["thinking_budget"]["judge"].update(default=2049), id="judge budget"),
        pytest.param(lambda d: d["params"]["effort"]["judge"].update(default="low"), id="judge effort"),
    ],
)
def test_a_version_that_only_scores_differently_has_the_same_digest(change: Change, ship_version: ShipVersion) -> None:
    ship_version(CHANGED, change)
    assert digest(CHANGED) == digest("web-evals-v1.0")


def test_the_digest_does_not_depend_on_the_judge_role_model() -> None:
    assert digest(judge=OTHER_MODEL) == digest()
