"""FakeJudge: web-evals' Judge without the network. Scripted per response text; counts its calls."""

import hashlib
import threading
import time
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from tests.fixtures import config_hash
from webench.models import Prompt, Response
from webench.scoring.judge_shapes import (
    Dimension,
    EvidenceLike,
    JudgeInput,
    Judgement,
    JudgeTokenPrice,
    Usage,
    WebCallsPrice,
)
from webench.scoring.web_evals import WebEvalsScorer
from webench.store import RunFolder

APPLICABLE = ("factual_accuracy", "coverage", "result_quality", "sources_cited", "hallucination")


class FakeJudgeNotConfigured(Exception):
    """Stands in for web_evals.JudgeNotConfigured."""


class FakeEvidence(BaseModel):
    """Stands in for web_evals.Evidence."""

    key: str
    report: dict[str, Any] | None
    error: str | None = None
    evidence_provider: str | None = None
    usage: list[Usage] = []
    unreported_tool_calls: list[str] = []

    @property
    def tool_calls(self) -> list[str]:
        """The report's web calls, or those of a fact-check that failed."""
        return self.unreported_tool_calls if self.report is None else list(self.report.get("tool_calls", []))


def dims(*scores: float, errors: int = 0) -> dict[str, Dimension]:
    """The applicable dimensions scored in order, then ``errors`` errored ones; schema_compliance not applicable."""
    out: dict[str, Dimension] = {}
    names = iter(APPLICABLE)
    for s in scores:
        out[next(names)] = Dimension(score=s, text=f"scored {s}", status="scored")
    for _ in range(errors):
        out[next(names)] = Dimension(score=None, text="", status="error", error="judge model failed")
    out["schema_compliance"] = Dimension(score=None, text="n/a", status="not_applicable")
    return out


class FakeJudge:
    def __init__(self, version: str = "web-evals-v1.0") -> None:
        self.version = version
        self.version_sha256 = f"sha of {version}"
        self.evidence_sha256 = "the same evidence"
        self.keys: dict[str, str] = {}  # answer text → evidence key
        self.question_keys: dict[str, str] = {}  # question text → the key its evidence provider is picked from
        self.judgements: dict[str, dict[str, Dimension]] = {}  # answer text → dimensions
        self.raises: dict[str, str] = {}  # answer text → error raised by score()
        self.fatal: dict[str, str] = {}  # answer text → JudgeNotConfigured raised by score(), as for provider_fatal
        self.gather_fails: set[str] = set()  # answer texts whose evidence comes back without a report
        self.web_calls: dict[str, list[str]] = {}  # answer text → the web calls each fact-check of it makes
        self.sleeps: dict[str, float] = {}  # answer text → seconds score() sleeps
        self.verifier_usage = [
            Usage(role="verifier", model="valar:verifier", calls=1, input_tokens=100, output_tokens=10)
        ]
        self.judge_usage = [Usage(role="judge", model="valar:judge", calls=6, input_tokens=20, output_tokens=5)]
        self.not_configured: str | None = None
        self.gathered: list[tuple[str, str]] = []  # (answer text, evidence vendor)
        self.scored: list[str] = []  # answer texts
        self.questions: list[str] = []  # the question texts score() was given
        self._lock = threading.Lock()
        self.providers = ["nimble", "exa", "parallel"]  # the version's evidence providers

    @property
    def evidence_providers(self) -> list[str]:
        return self.providers

    def check(self) -> None:
        if self.not_configured:
            raise FakeJudgeNotConfigured(self.not_configured)

    def evidence_key(self, item: JudgeInput) -> str:
        """As web-evals keys evidence: from the question and the answer (``keys`` overrides it per answer)."""
        return self.keys.get(item.answer) or hashlib.md5(f"{item.question}\0{item.answer}".encode()).hexdigest()

    def evidence_provider_for(self, item: JudgeInput, exclude: str | Collection[str] | None = None) -> str:
        """As web-evals picks: one provider per question, from its key; one in ``exclude`` only when no other is
        left."""
        kept_out = [exclude] if isinstance(exclude, str) else list(exclude or ())
        key = self.question_keys.get(item.question) or hashlib.md5(item.question.encode()).hexdigest()
        seed = int(key[:8], 16)
        pick = self.evidence_providers[seed % len(self.evidence_providers)]
        rest = [p for p in self.evidence_providers if p not in kept_out]
        return pick if pick not in kept_out or not rest else rest[seed % len(rest)]

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> FakeEvidence:
        with self._lock:
            self.gathered.append((item.answer, str(tools)))
        failed = item.answer in self.gather_fails
        calls = self.web_calls.get(item.answer, [])
        return FakeEvidence(
            key=self.evidence_key(item),
            report=None if failed else {"facts": ["checked"], "tool_calls": calls},
            error="search failed" if failed else None,
            evidence_provider=str(tools),
            usage=self.verifier_usage,
            unreported_tool_calls=calls if failed else [],
        )

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        with self._lock:
            self.scored.append(item.answer)
            self.questions.append(item.question)
        time.sleep(self.sleeps.get(item.answer, 0))
        if item.answer in self.fatal:
            raise FakeJudgeNotConfigured(self.fatal[item.answer])
        if item.answer in self.raises:
            raise RuntimeError(self.raises[item.answer])
        d = self.judgements.get(item.answer) or dims(8, 6, 7, 9, 10)
        return Judgement(
            judge_version=self.version,
            dimensions=d,
            scored=sum(x.status == "scored" for x in d.values()),
            usage=[*evidence.usage, *self.judge_usage],
        )


def scorer(
    judge: FakeJudge,
    release: str = "1.0.0",
    price: JudgeTokenPrice = lambda model, *tokens: None,
    web_price: WebCallsPrice = lambda calls, vendor: None if calls else 0.0,
    **options: Any,
) -> WebEvalsScorer:
    """Unpriced unless ``price`` is given: every verdict's cost is unknown. So are web calls without ``web_price``."""
    return WebEvalsScorer(
        judge,
        **options,
        release=release,
        tools_for=lambda vendor: vendor,
        load_evidence=FakeEvidence.model_validate,
        not_configured=FakeJudgeNotConfigured,
        price=price,
        web_price=web_price,
    )


VENDOR_OF: Mapping[str, str] = {
    config_hash(cfg): cfg.split(".")[0]
    for cfg in ("exa.research@high", "nimble.research@high", "parallel.research@high")
}


def vendor_of(vendor_config_hash: str) -> str:
    return VENDOR_OF[vendor_config_hash]


def write_run(root: Path, prompts: list[Prompt], responses: list[Response]) -> RunFolder:
    """A run folder with prompts.jsonl and responses.jsonl written directly (not through store)."""
    folder = RunFolder(root)
    folder.prompts.write_text("".join(p.model_dump_json(by_alias=True) + "\n" for p in prompts))
    folder.responses.write_text("".join(r.model_dump_json() + "\n" for r in responses))
    return folder


class FakeModel:
    """A model client without the network: ``reply`` maps a prompt to the model's text; counts its calls."""

    def __init__(self, reply: Any = lambda prompt: "", cost_usd: float | None = 0.01) -> None:
        self.reply = reply
        self.cost_usd = cost_usd
        self.calls: list[tuple[str, str]] = []  # (model, prompt)
        self._lock = threading.Lock()

    def complete(self, model: str, prompt: str, *, max_tokens: int) -> Any:
        from webench.scoring.checks.models import Completion

        with self._lock:
            self.calls.append((model, prompt))
        return Completion(text=self.reply(prompt), cost_usd=self.cost_usd)
