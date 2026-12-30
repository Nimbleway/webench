"""web-evals: an LLM judge for web agents that fact-checks answers on the live web. See ``web_evals.judge``.

Only the names in ``__all__`` are the public, stable API; every module beneath may change in any release.
"""

from web_evals._version import __version__
from web_evals.clients.evidence.blocklist import is_blocked
from web_evals.clients.evidence.web_tools import WebRouterEvidence
from web_evals.errors import (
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
    UnknownEvidenceProvider,
    UnknownJudgeVersion,
    UnknownRole,
    WebEvalsError,
)
from web_evals.harness.costs import token_cost_usd, web_calls_cost_usd
from web_evals.harness.records import AnswerRecord, Cost, ScoreRecord
from web_evals.judge import Judge, reference_models
from web_evals.scoring.evidence.evidence_report import EvidenceReport
from web_evals.scoring.judge_version import DIMENSIONS, JUDGE_VERSION
from web_evals.types import (
    Citation,
    Dimension,
    Evidence,
    EvidenceTools,
    JudgeInput,
    Judgement,
    Settings,
    Usage,
)

__all__ = [
    "DIMENSIONS",
    "JUDGE_VERSION",
    "__version__",
    "AnswerRecord",
    "Citation",
    "Cost",
    "Dimension",
    "ErrorType",
    "Evidence",
    "EvidenceAuthError",
    "EvidenceCallFailed",
    "EvidenceForAnotherAnswer",
    "EvidenceFromAnotherVersion",
    "EvidenceRefused",
    "EvidenceReport",
    "EvidenceTools",
    "Judge",
    "JudgeError",
    "JudgeInput",
    "JudgeNotConfigured",
    "Judgement",
    "LiteLLMUnavailable",
    "MissingModel",
    "ModelCallError",
    "PageNotOpened",
    "ScoreRecord",
    "Settings",
    "UnknownEvidenceProvider",
    "UnknownJudgeVersion",
    "UnknownRole",
    "Usage",
    "WebEvalsError",
    "WebRouterEvidence",
    "is_blocked",
    "reference_models",
    "token_cost_usd",
    "web_calls_cost_usd",
]
