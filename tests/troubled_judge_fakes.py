"""A judge that meets trouble on the answers it is told to, at made-up prices: for what a judging is known to cost."""

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, Literal

from tests.judge_fakes import FakeEvidence, FakeJudge, FakeJudgeNotConfigured
from webench.scoring.judge_shapes import EvidenceLike, JudgeInput, Judgement, Usage

# An answer costs $0.25 to check on the web and $0.50 to judge. Sums of these are exact, so a cap can be hit exactly.
PRICES: Mapping[str, float] = {"valar:verifier": 0.25, "valar:judge": 0.5}
UNPRICED_WEB = Usage(role="verifier", model="valar:unlisted", calls=1, input_tokens=100, output_tokens=10)
UNPRICED_JUDGE = Usage(role="judge", model="valar:unlisted", calls=6, input_tokens=20, output_tokens=5)

Trouble = Literal[
    "scoring raises",
    "scoring raises after a failed web check",
    "scoring times out",
    "judge has no price",
    "a second judge model has no price",
    "web check has no price",
    "evidence key refused",
    "out of credit",
]


class TroubledJudge(FakeJudge):
    """``trouble`` says what happens to the nth answer it is given, counted from 1. As web-evals does, it raises only
    for a refusal (its own ``provider_fatal``)."""

    def __init__(self, trouble: Mapping[int, Trouble] | None = None, hang: Callable[[], None] | None = None) -> None:
        super().__init__()
        self.trouble = dict(trouble or {})
        self.hang = hang
        self.given: list[str] = []  # question texts, in the order their answers came

    def nth(self, item: JudgeInput) -> int:
        with self._lock:
            if item.question not in self.given:
                self.given.append(item.question)
            return self.given.index(item.question) + 1

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> FakeEvidence:
        trouble = self.trouble.get(self.nth(item))
        if trouble == "evidence key refused":
            raise FakeJudgeNotConfigured("exa rejected the request (401): invalid API key")
        gathered = super().gather_evidence(item, tools)
        if trouble == "web check has no price":
            return gathered.model_copy(update={"usage": [UNPRICED_WEB]})
        if trouble == "scoring raises after a failed web check":
            return gathered.model_copy(update={"report": None, "error": "exa search failed: HTTP 503"})
        return gathered

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        trouble = self.trouble.get(self.nth(item))
        judgement = super().score(item, evidence)
        if trouble in ("scoring raises", "scoring raises after a failed web check"):
            raise FakeJudgeNotConfigured("Valar HTTP 400: prompt is too long: 6191596 tokens > 200000 maximum")
        if trouble == "out of credit":
            raise FakeJudgeNotConfigured("Valar HTTP 402: billing_error: out of credits")
        if trouble == "scoring times out" and self.hang is not None:
            self.hang()
        if trouble == "judge has no price":
            return replace(judgement, usage=[*evidence.usage, UNPRICED_JUDGE])
        if trouble == "a second judge model has no price":
            return replace(judgement, usage=[*judgement.usage, UNPRICED_JUDGE])
        return judgement
