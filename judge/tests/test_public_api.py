"""What ``web_evals`` exports, and the shapes of its errors."""

import subprocess
import sys

import pytest

import web_evals
from fakes import JUDGE_MODEL
from web_evals import (
    ErrorType,
    EvidenceAuthError,
    EvidenceCallFailed,
    EvidenceForAnotherAnswer,
    EvidenceFromAnotherVersion,
    EvidenceRefused,
    JudgeError,
    JudgeNotConfigured,
    LiteLLMUnavailable,
    MissingModel,
    ModelCallError,
    PageNotOpened,
    UnknownJudgeVersion,
    UnknownRole,
    WebEvalsError,
)


def test_error_types_keep_the_values_results_record() -> None:
    assert [t.value for t in ErrorType] == [
        "provider_transient",
        "provider_rejected",
        "provider_fatal",
        "parse",
        "budget",
    ]


@pytest.mark.parametrize(
    "error",
    [
        JudgeError,
        ModelCallError,
        JudgeNotConfigured,
        EvidenceAuthError,
        EvidenceRefused,
        EvidenceCallFailed,
        PageNotOpened,
        UnknownJudgeVersion,
        UnknownRole,
        LiteLLMUnavailable,
        MissingModel,
        EvidenceFromAnotherVersion,
        EvidenceForAnotherAnswer,
    ],
)
def test_every_error_of_its_own_is_a_web_evals_error(error: type[Exception]) -> None:
    assert issubclass(error, WebEvalsError)


def test_a_failed_model_call_is_a_judge_error() -> None:
    assert issubclass(ModelCallError, JudgeError)
    assert "ModelCallError" in web_evals.__all__


def test_a_judge_error_reads_its_type_from_a_string_too() -> None:
    error = JudgeError("blip", error_type="provider_transient")  # type: ignore[arg-type]
    assert error.error_type is ErrorType.PROVIDER_TRANSIENT
    with pytest.raises(ValueError):
        JudgeError("?", error_type="unknown")  # type: ignore[arg-type]


def test_every_name_in_all_is_exported() -> None:
    assert all(hasattr(web_evals, name) for name in web_evals.__all__)


def test_the_evidence_tools_and_the_blocklist_are_exported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXA_API_KEY", "k")
    tools = web_evals.WebRouterEvidence("exa")
    assert tools.provider == "exa"
    assert web_evals.is_blocked("https://huggingface.co/datasets/any/thing")
    assert not web_evals.is_blocked("https://example.com/")


def test_a_judges_models_are_read_only() -> None:
    judge = web_evals.Judge(model=JUDGE_MODEL)
    with pytest.raises(TypeError):
        judge.models["judge"] = "valar:other"  # type: ignore[index]
    assert dict(judge.models) == judge.settings().models


def test_the_cli_records_are_public_types() -> None:
    assert web_evals.ScoreRecord.model_fields["cost"].annotation == web_evals.Cost | None
    assert issubclass(web_evals.AnswerRecord, web_evals.JudgeInput)


def test_python_dash_m_runs_the_cli() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "web_evals", "--version"], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith(f"web-evals {web_evals.__version__} (judge {web_evals.JUDGE_VERSION})")
