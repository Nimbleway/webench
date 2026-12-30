"""The adapter over judge/'s web-evals Judge, as a ``Scorer``.

web-evals is imported only by ``web_evals_scorer``: the adapter works on ``judge_shapes``, so tests can drive it with a
fake judge.
"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from webench.errors import InvalidCalibration, InvalidEvidencePolicy, NoNeutralEvidenceVendor, ScorerNotConfigured
from webench.models import Verdict, asked
from webench.scoring.judge_shapes import Citation, EvidenceLike, JudgeInput, JudgeLike, JudgeTokenPrice, WebCallsPrice
from webench.scoring.policy import DEFAULT_POLICY, EvidencePolicy
from webench.scoring.protocol import EvidenceRecord, ScoreItem
from webench.scoring.verdicts import judgement_to_verdict, tokens_in, total_cost, usage_costs


def to_judge_input(item: ScoreItem, *, as_asked: bool = True) -> JudgeInput:
    """The prompt's text, the response's text, its citations in order (web-evals numbers them) and the prompt's
    ``output_schema`` when its data file gives one, so web-evals scores ``schema_compliance``.

    The question is as the response was asked it (a job's ``{today}`` set to the response's own day, ``asked``), unless
    ``as_asked`` is False: the stored question, the same whatever day an answer was made."""
    return JudgeInput(
        question=(asked(item.prompt, item.response.asked_on()) if as_asked else item.prompt).text,
        answer=item.response.text or "",
        citations=[Citation(url=url) for url in item.response.citations],
        output_schema=item.prompt.output_schema,
    )


class WebEvalsScorer:
    """A ``Scorer`` over a web-evals judge. ``scorer_version`` is ``f"{judge.version}@{release}"``."""

    scorer_version: str
    evidence_vendors: tuple[str, ...]

    def __init__(
        self,
        judge: JudgeLike,
        *,
        release: str,
        tools_for: Callable[[str], Any],
        load_evidence: Callable[[dict[str, Any]], EvidenceLike],
        not_configured: type[BaseException] | tuple[type[BaseException], ...],
        price: JudgeTokenPrice,
        web_price: WebCallsPrice,
        policy: EvidencePolicy = DEFAULT_POLICY,
        dimensions: tuple[str, ...] | None = None,
        version_values: Mapping[str, Any] | None = None,
    ) -> None:
        """In production: ``release`` is ``web_evals.__version__``; ``tools_for`` is ``web_evals.WebRouterEvidence``;
        ``load_evidence`` is ``web_evals.Evidence.model_validate``; ``not_configured`` is
        ``web_evals.JudgeNotConfigured`` and ``web_evals.EvidenceAuthError`` (``tools_for`` raises it, outside the
        judge, for an evidence vendor it can't serve), which every call turns into ScorerNotConfigured;
        ``dimensions`` are those the judge's version scores, and ``version_values`` all its file holds but its name and
        description, which no judge call reads (None: not known, for a judge the caller made).
        """
        self.judge = judge
        self.release = release
        self.tools_for = tools_for
        self.load_evidence = load_evidence
        self.not_configured = not_configured
        self.price = price
        self.web_price = web_price
        self.policy = policy
        self.dimensions = dimensions
        self.version_values = version_values
        self.scorer_version = f"{judge.version}@{release}{policy.version_suffix}"
        self.evidence_vendors = tuple(judge.evidence_providers)

    @property
    def version_sha256(self) -> str:
        return self.judge.version_sha256

    @property
    def evidence_sha256(self) -> str:
        return self.judge.evidence_sha256

    @contextmanager
    def _ours_when_not_configured(self) -> Iterator[None]:
        """web-evals' ``not_configured`` (a key missing or refused) as ScorerNotConfigured, which stops scoring."""
        try:
            yield
        except self.not_configured as error:
            raise ScorerNotConfigured(str(error)) from error

    def evidence_key(self, item: ScoreItem) -> str:
        """The key ``gather_evidence`` stores this answer's evidence under, so a re-score finds it: web-evals keys it on
        the question as asked (dated) and the answer. Answers never share evidence (the answer is in the key); what
        answers to a job made on different days share is the evidence vendor (``evidence_vendor``)."""
        return self.judge.evidence_key(to_judge_input(item))

    def evidence_vendor(self, item: ScoreItem) -> str:
        """web-evals' own pick (``Judge.evidence_provider_for``): one vendor per question, so every vendor's answer to
        it is checked against the same search index, and never a vendor behind the answer when there is another. Picked
        from the stored question, so answers to a job made on different days (``{today}``) still share one vendor.
        When every vendor is behind the answer, a policy with ``exclude_only_when_none_left`` picks again keeping out
        only its own exclusions."""
        kept_out = item.kept_out()
        question = to_judge_input(item, as_asked=False)
        pick = self.judge.evidence_provider_for(question, exclude=kept_out or None)
        if pick in kept_out and self.policy.exclude_only_when_none_left:
            return self.judge.evidence_provider_for(question, exclude=list(self.policy.exclude) or None)
        if pick in kept_out and not self.policy.allow_own:
            raise NoNeutralEvidenceVendor(", ".join(kept_out), self.evidence_vendors)
        return pick

    def gather_evidence(self, item: ScoreItem, evidence_vendor: str) -> EvidenceRecord:
        with self._ours_when_not_configured():
            gathered = self.judge.gather_evidence(to_judge_input(item), tools=self.tools_for(evidence_vendor))
        costs = (*usage_costs(gathered.usage, self.price), self.web_price(gathered.tool_calls, evidence_vendor))
        return EvidenceRecord(
            scorer_version=self.scorer_version,
            evidence_key=gathered.key,
            evidence_vendor=evidence_vendor,
            web_evals=gathered.model_dump(mode="json"),
            ok=gathered.report is not None,
            error=gathered.error,
            tokens_in=tokens_in(gathered.usage),
            tokens_out=sum(row.output_tokens for row in gathered.usage),
            cost_usd=total_cost(costs),
            usage_costs=costs,
            gathered_at=datetime.now(UTC),
        )

    def score(self, item: ScoreItem, evidence: EvidenceRecord, *, reused: bool = False) -> Verdict:
        with self._ours_when_not_configured():
            gathered = self.load_evidence(evidence.web_evals)
            judgement = self.judge.score(to_judge_input(item), gathered)
        return judgement_to_verdict(
            item,
            evidence,
            judgement=judgement,
            scorer_version=self.scorer_version,
            reused=reused,
            price=self.price,
            web_calls_usd=0.0 if reused else self.web_price(gathered.tool_calls, evidence.evidence_vendor),
        )

    def check(self) -> None:
        with self._ours_when_not_configured():
            self.judge.check()

    def check_evidence(self) -> None:
        missing = []
        for vendor in self.evidence_vendors:
            try:
                self.tools_for(vendor)
            except self.not_configured as error:
                missing.append(str(error))
        if missing:
            raise ScorerNotConfigured("; ".join(missing))


def web_evals_scorer(
    judge: JudgeLike | None = None, *, policy: EvidencePolicy = DEFAULT_POLICY, version: str | None = None
) -> WebEvalsScorer:
    """The production scorer over judge/'s web-evals (``judge`` defaults to a ``web_evals.Judge`` on the version's
    reference models, the ones its published scores were measured with, without the vendors ``policy`` excludes).
    ``version`` is a shipped judge version, by default the one runs use.

    InvalidEvidencePolicy for a vendor web-evals doesn't know, or for excluding every one; InvalidCalibration for a
    ``version`` that doesn't ship, or whose file says another name or can't be read. The scorer's version carries the
    policy.
    web-evals is imported inside this module's functions only, so the rest of scoring (and its tests) never loads it or
    litellm.
    """
    import web_evals
    from web_evals.scoring.judge_version import MisnamedJudgeVersion, load_version

    chosen = web_evals.JUDGE_VERSION if version is None else version
    real: Any = judge
    dimensions = version_values = None
    try:
        if judge is None:
            real = web_evals.Judge(
                version=chosen,
                model=web_evals.reference_models(chosen),
                exclude_evidence_providers=list(policy.exclude),
            )
            dimensions = real.dimensions
            version_values = load_version(chosen).model_dump(exclude={"version", "description"})
    except web_evals.UnknownEvidenceProvider as error:
        raise InvalidEvidencePolicy(str(error)) from error
    except MisnamedJudgeVersion as error:
        raise InvalidCalibration(f"judge version {chosen}: {error.reason}") from error
    except web_evals.UnknownJudgeVersion as error:
        raise InvalidCalibration(f"{error}: name one that ships in judge/src/web_evals/scoring/versions/") from error
    except ValueError as error:  # a key of the version's file is missing, unknown or wrong
        raise InvalidCalibration(f"judge version {chosen}: its file can't be read: {error}") from error
    load: Any = web_evals.Evidence.model_validate  # its Usage is web-evals' own; ours reads the same fields
    return WebEvalsScorer(
        real,
        release=web_evals.__version__,
        tools_for=web_evals.WebRouterEvidence,
        load_evidence=load,
        not_configured=(web_evals.JudgeNotConfigured, web_evals.EvidenceAuthError),
        price=web_evals.token_cost_usd,
        web_price=web_evals.web_calls_cost_usd,
        policy=policy,
        dimensions=dimensions,
        version_values=version_values,
    )


def scores_schema(output_schema: dict[str, Any] | None) -> bool:
    """Whether web-evals scores ``schema_compliance`` against this ``output_schema``, by its own rule."""
    from web_evals.scoring.schema_check import root_schema, schema_declared

    return schema_declared(root_schema(output_schema))
