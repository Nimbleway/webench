"""The parts of judge/'s web-evals that scoring uses, mirrored so nothing here imports web-evals: ``JudgeInput``,
``Citation``, ``Usage``, ``Dimension``, ``Judgement``, ``Evidence`` and ``Judge``.

The field names are web-evals' own: its ``JudgeInput`` calls the prompt ``question`` and the response ``answer``.
"""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

DimensionStatus = Literal["scored", "not_applicable", "error"]


@dataclass(frozen=True)
class Citation:
    url: str
    title: str | None = None


@dataclass(frozen=True)
class JudgeInput:
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    output_schema: dict[str, Any] | None = None


JudgeTokenPrice = Callable[[str, int, int, int, int], float | None]
"""``(model, uncached tokens in, tokens out, cache-read tokens, cache-write tokens) -> USD``, or None when the price
isn't known: web-evals' ``token_cost_usd`` in production, so a judge model is priced as web-evals prices it."""


WebCallsPrice = Callable[[Sequence[str], str | None], float | None]
"""``(the web calls made, the evidence vendor) -> USD``, or None when a call's price isn't known: web-evals'
``web_calls_cost_usd`` in production."""


@dataclass(frozen=True)
class Usage:
    role: Literal["verifier", "judge"]
    model: str
    calls: int
    input_tokens: int  # uncached input only: cached prompt tokens are the two fields below
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass(frozen=True)
class Dimension:
    score: float | None
    text: str
    status: DimensionStatus
    error: str | None = None


@dataclass(frozen=True)
class Judgement:
    judge_version: str
    dimensions: Mapping[str, Dimension]
    scored: int
    usage: list[Usage]


class EvidenceLike(Protocol):
    """web-evals' ``Evidence``: what ``gather_evidence`` returns and ``score`` takes back."""

    key: str
    report: dict[str, Any] | None
    error: str | None
    evidence_provider: str | None
    usage: list[Usage]

    @property
    def tool_calls(self) -> list[str]:
        """The web calls the fact-check made, also of one that failed."""
        ...

    def model_dump(self, *, mode: str = ...) -> dict[str, Any]: ...


class JudgeLike(Protocol):
    """web-evals' ``Judge``, as far as the adapter calls it."""

    version: str
    version_sha256: str

    @property
    def evidence_sha256(self) -> str: ...

    @property
    def evidence_providers(self) -> list[str]: ...

    def check(self) -> None: ...

    def evidence_key(self, item: JudgeInput) -> str: ...

    def evidence_provider_for(self, item: JudgeInput, exclude: str | Collection[str] | None = None) -> str: ...

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> EvidenceLike: ...

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement: ...
