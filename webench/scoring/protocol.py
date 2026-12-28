"""The Scorer protocol and the stored evidence record.

web-evals blocks on network calls, so the protocol is synchronous and ``score_run`` puts it on a thread pool.
"""

from datetime import datetime
from typing import Any, Literal, Protocol

from pydantic import Field

from webench.models import Prompt, Record, Response, Verdict


class ScoreItem(Record):
    """What a scorer needs from the run's records: a final ok response, its prompt, and who answered.

    An agent's answer has no one answering vendor: its ``vendor`` is empty, and ``also_used`` names every vendor
    whose results it was written from (``scoring.used.vendors_used``). None of them fact-checks it.
    """

    prompt: Prompt
    response: Response
    vendor: str
    also_used: tuple[str, ...] = ()

    def kept_out(self) -> tuple[str, ...]:
        """The vendors that must not fact-check this answer, each once, the answering one first."""
        return tuple(dict.fromkeys(name for name in (self.vendor, *self.also_used) if name))


class EvidenceRecord(Record):
    """What the judge gathered for one response, stored at ``evidence/<scorer-version>/<key>-<vendor>.json``."""

    schema_version: Literal[1] = 1
    scorer_version: str
    evidence_key: str
    evidence_vendor: str
    web_evals: dict[str, Any]
    ok: bool
    error: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float | None = None
    # Only a fresh gather incurs these charges. Reusing the stored record incurs none.
    usage_costs: tuple[float | None, ...] | None = Field(default=None, exclude=True)
    gathered_at: datetime


class Scorer(Protocol):
    scorer_version: str
    evidence_vendors: tuple[str, ...]

    @property
    def version_sha256(self) -> str:
        """The digest of the judge version's file: two scorers with the same one ask the same questions."""
        ...

    @property
    def evidence_sha256(self) -> str:
        """The digest of what decides the evidence a judge version gathers and shows its scoring prompts."""
        ...

    def evidence_key(self, item: ScoreItem) -> str: ...

    def evidence_vendor(self, item: ScoreItem) -> str:
        """The vendor whose web search fact-checks ``item``: never the vendor that answered it, nor one an agent's
        answer was written from.

        Raises:
            NoNeutralEvidenceVendor: no vendor is left but those.
        """
        ...

    def gather_evidence(self, item: ScoreItem, evidence_vendor: str) -> EvidenceRecord: ...

    def score(self, item: ScoreItem, evidence: EvidenceRecord, *, reused: bool = False) -> Verdict:
        """With ``reused`` (evidence stored by an earlier pass), the verdict counts only the judge's tokens."""
        ...

    def check(self) -> None: ...

    def check_evidence(self) -> None:
        """ScorerNotConfigured naming every evidence vendor with no key. Apart from ``check``, since a re-score from
        stored evidence needs none."""
        ...
