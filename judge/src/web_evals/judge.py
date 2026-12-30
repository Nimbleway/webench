"""The web-evals judge: scoring one answer, with no reference answer, on its six dimensions.

Two steps, so a caller can keep what each costs and retry them apart: ``gather_evidence`` fact-checks the answer on
the web (the caller's ``EvidenceTools`` searching and reading pages, read by the verifier model), then ``score`` asks
one prompt per dimension with that evidence. Both block on network calls: run them in a thread.
"""

import hashlib
import json
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from types import MappingProxyType

from web_evals.clients.evidence.web_tools import WebRouterEvidence
from web_evals.clients.models.base import CallSettings, ModelClient
from web_evals.clients.models.calls import converse_text
from web_evals.clients.models.catalog import litellm_problem
from web_evals.clients.models.refs import client_class, model_ref, provider_of
from web_evals.clients.models.usage import llm_usage_meter
from web_evals.errors import (
    ErrorType,
    EvidenceAuthError,
    EvidenceForAnotherAnswer,
    EvidenceFromAnotherVersion,
    JudgeError,
    JudgeNotConfigured,
    LiteLLMUnavailable,
    MissingModel,
    UnknownEvidenceProvider,
    UnknownRole,
    result_error,
)
from web_evals.judge_clients import JudgeClients
from web_evals.judge_settings import page_hosts, recorded_settings, thinking_control
from web_evals.observe import step
from web_evals.scoring.answer_format import format_answer_for_judge
from web_evals.scoring.evidence.evidence_keys import evidence_key, evidence_provider, question_key
from web_evals.scoring.evidence.evidence_report import EvidenceReport
from web_evals.scoring.evidence.fact_check import fact_check
from web_evals.scoring.evidence.verifier import check_tools
from web_evals.scoring.judge_version import JUDGE_VERSION, ThinkingBudget, ThinkingEffort, load_version
from web_evals.scoring.replies import DimensionGrade
from web_evals.scoring.roles import RoleCall
from web_evals.scoring.schema_check import is_empty_answer
from web_evals.scoring.scorer import grade_prompt, score_answer
from web_evals.types import Dimension, Evidence, EvidenceTools, JudgeInput, Judgement, Settings, Usage

# The roles that call a model, each named by the user (``Judge(model=...)``, ``--model``).
ROLES = ("judge", "verifier")
# An example of each kind of model ref but Valar's, whose example is the version's reference model (when on Valar).
_BEDROCK_EXAMPLE = ("a Bedrock model", "bedrock:global.anthropic.claude-sonnet-4-6", "needs AWS_REGION and credentials")
_LITELLM_EXAMPLE = (
    "a LiteLLM model name",
    "openrouter/z-ai/glm-5",
    "needs that provider's key, here OPENROUTER_API_KEY",
)


def reference_models(version: str = JUDGE_VERSION) -> dict[str, str]:
    """The model of each role ``version``'s published scores were measured with: ``Judge(model=reference_models())``
    scores as those did.

    Raises:
        ValueError: ``version`` doesn't ship.
    """
    return load_version(version).reference_models.model_dump()


def missing_model(version: str, roles: Iterable[str], *, given_as: str) -> str:
    """Why a judge can't be made without a model for ``roles``, said for where the model is given (``given_as``):
    the version's reference model and an example of each kind of ref.

    Raises:
        ValueError: ``version`` doesn't ship.
    """
    reference = reference_models(version)
    on_valar = [ref for ref in reference.values() if provider_of(ref) == "valar"]
    valar = ("a Valar model", on_valar[0] if on_valar else "valar:<model>", "needs VALAR_API_KEY")
    measured = (
        reference["judge"]
        if len(set(reference.values())) == 1
        else ", ".join(f"{role} {ref}" for role, ref in reference.items())
    )
    forms = "\n".join(f"  {kind}: {ex} ({needs})" for kind, ex, needs in (valar, _BEDROCK_EXAMPLE, _LITELLM_EXAMPLE))
    return (
        f"{given_as} is required: no model for {' and '.join(roles)}. web-evals has no default model; name one:\n"
        f"{forms}\n{version}'s published scores were measured with {measured}."
    )


def _excluded(providers: list[str], exclude: Iterable[str]) -> tuple[str, ...]:
    """``exclude``, checked against the version's ``providers`` and in their order.

    Raises:
        UnknownEvidenceProvider: a provider the version doesn't search with, or all of them.
    """
    if isinstance(exclude, str):
        exclude = [exclude]
    asked = set(exclude)
    if unknown := sorted(asked - set(providers)):
        raise UnknownEvidenceProvider(
            f"can't exclude evidence provider {', '.join(map(repr, unknown))}: this version searches with {providers}"
        )
    if asked >= set(providers):
        raise UnknownEvidenceProvider(f"can't exclude every evidence provider of this version ({providers})")
    return tuple(p for p in providers if p in asked)


class Judge:
    def __init__(
        self,
        *,
        valar_api_key: str | None = None,
        version: str = JUDGE_VERSION,
        model: str | Mapping[str, str] | None = None,
        call_settings: CallSettings | None = None,
        exclude_evidence_providers: Iterable[str] = (),
    ) -> None:
        """``model`` is required: the model of both roles, judge and verifier (``valar:<m>``, ``bedrock:<m>``, or any
        LiteLLM model name), or a mapping that names the model of each role (``{"judge": ..., "verifier": ...}``).
        There is no default: the version's ``reference_models`` only record what its published scores were measured
        with. Every result records the models it ran on (``settings``). ``call_settings`` replaces what the environment
        would set for each field it sets (``model_fields_set``), on the clients that send that field: a recorded run's
        settings, replayed. ``exclude_evidence_providers`` are evidence providers that never check an answer (one whose
        data wrote the answers, say): a question whose pick is one of them is picked again among the rest, the same
        way (``evidence_provider_for``); every result records them (``Settings.excluded_evidence``).

        Raises:
            ValueError: no model for a role, a version that doesn't ship, a role that doesn't exist, a model ref
                naming no provider, a model but Valar's without a LiteLLM the ``litellm`` extra allows, or an excluded
                provider the version doesn't search with (or all of them). Raised here, before any call.
        """
        self.version = version
        self._version_file = load_version(version)  # ValueError for a version that doesn't ship
        self.version_sha256 = self._version_file.sha256  # the file's, whatever model is used
        check_tools(self._version_file.evidence)
        providers = self._version_file.evidence.search_providers
        self.excluded_evidence_providers = _excluded(providers, exclude_evidence_providers)
        self._allowed_providers = [p for p in providers if p not in self.excluded_evidence_providers]
        refs = dict.fromkeys(ROLES, model) if isinstance(model, str) else dict(model or {})
        if unknown := sorted(set(refs) - set(ROLES)):
            raise UnknownRole(f"unknown role {', '.join(map(repr, unknown))}: expected one of {list(ROLES)}")
        if missing := [role for role in ROLES if not refs.get(role)]:
            raise MissingModel(missing_model(version, missing, given_as="Judge(model=...)"))
        self._models = {role: model_ref(refs[role]) for role in ROLES}
        # Checked here: a missing LiteLLM, or one outside the range, would first show as a wrong price or setting.
        on_litellm = sorted({ref for ref in self._models.values() if provider_of(ref) != "valar"})
        if on_litellm and (problem := litellm_problem()):
            raise LiteLLMUnavailable(f"{', '.join(on_litellm)} {problem}")
        self._clients = JudgeClients({"valar": valar_api_key}, call_settings)

    @property
    def models(self) -> Mapping[str, str]:
        """The model of each role (``judge``, ``verifier``), as its id; read-only."""
        return MappingProxyType(self._models)

    @property
    def dimensions(self) -> tuple[str, ...]:
        """The dimensions this judge's version scores, in the order results list them."""
        return self._version_file.dimensions

    @property
    def evidence_sha256(self) -> str:
        """The digest of what decides this version's evidence: its ``evidence`` and ``answer_format`` sections, its
        verifier settings and the verifier model. Two versions with different ones don't judge the same evidence."""
        file = self._version_file
        decides = {
            "evidence": file.evidence.model_dump(),
            "answer_format": file.answer_format.model_dump(),
            "params": file.params.verifier.model_dump(),
            "thinking_budget": file.params.thinking_budget.verifier.model_dump(),
            "effort": file.params.effort.verifier.model_dump(),
            "model": self._models["verifier"],
        }
        return hashlib.sha256(json.dumps(decides, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    @property
    def evidence_providers(self) -> list[str]:
        """The web providers this judge spreads its answers' evidence across: its version's, less those it excludes."""
        return list(self._allowed_providers)

    @property
    def thinking_budget(self) -> ThinkingBudget:
        """How many tokens each call of this judge may think for: its version's, per stage and dimension."""
        return self._version_file.params.thinking_budget

    @property
    def effort(self) -> ThinkingEffort:
        """How hard each call of this judge thinks, for a model that thinks by effort: its version's, per stage and
        dimension."""
        return self._version_file.params.effort

    @property
    def thinking_control(self) -> dict[str, str]:
        """Which of the version's thinking settings each role's model is sent (``ModelClient.thinking_control``):
        ``effort``, ``budget`` or ``none``."""
        return thinking_control(self.models, ROLES)

    def key_label(self, role: str) -> str:
        """Where the key of ``role``'s model comes from, as a name, never a value (``web-evals check``)."""
        model = self._models[role]
        return client_class(model).key_label(model)

    def check(self, role: str | None = None) -> None:
        """Raise now what every call would: a key or AWS setting missing, or the Valar settings invalid. No call is
        made, and a passed check is not redone: it made the clients every later call uses. ``role`` (``judge`` or
        ``verifier``) checks one model; None checks both.

        Raises:
            JudgeNotConfigured: with the reason; ``gather_evidence`` and ``score`` raise it too.
        """
        for each in self._roles(role):
            self._client(each)

    def probe(self, role: str | None = None) -> None:
        """One short live call to each model, so a key that is set but refused, or a host that is down, shows before a
        long run. ``role`` (``judge`` or ``verifier``) probes one model; None probes both.

        Raises:
            JudgeNotConfigured: a key missing or refused.
            ModelCallError: the call failed for another reason.
        """
        for each in self._roles(role):
            with _fatal_is_not_configured():
                converse_text(
                    "Reply OK", client=self._client(each), model_id=self._models[each], max_tokens=5, retries=1
                )

    def _roles(self, role: str | None) -> list[str]:
        if role is None:
            return list(self._models)
        if role not in self._models:
            raise UnknownRole(f"unknown role {role!r}: expected one of {sorted(self._models)}")
        return [role]

    def settings(self, provider: str | None = None) -> Settings:
        """What this judge asks with; ``provider`` names the evidence provider pinned instead of the version's pick."""
        return self._settings(provider or "version", page_hosts([provider] if provider else self.evidence_providers))

    @property
    def call_settings(self) -> CallSettings:
        """What every call of this judge's models sends beyond the version (each client's ``call_settings``, laid
        over one another; each client sets only its own fields)."""
        return self._sent_by(ROLES)

    def _sent_by(self, roles: Iterable[str]) -> CallSettings:
        """What the calls of ``roles``' models send (``JudgeClients.sent_by``)."""
        return self._clients.sent_by(self._models[role] for role in roles)

    def _settings(self, evidence: str, hosts: Mapping[str, str], verifier: str | None = None) -> Settings:
        """Settings recording ``evidence``, this judge's models and what their calls send (``call_settings``), their
        hosts laid over the page-read ``hosts``. ``verifier`` names the model that gathered a judgement's evidence: it
        replaces this judge's verifier, and only the judge model's calls are this judge's."""
        models = dict(self.models)
        roles = ["judge", "verifier"]
        if verifier is not None:
            models["verifier"] = verifier
            roles = ["judge"]
        return recorded_settings(
            models=models,
            roles=roles,
            sent=self._sent_by(roles),
            evidence=evidence,
            excluded_evidence=self.excluded_evidence_providers,
            hosts=hosts,
            version_sha256=self.version_sha256,
            thinking_budget=self.thinking_budget,
            effort=self.effort,
        )

    def _client(self, role: str) -> ModelClient:
        """The model client for ``role`` (``judge`` or ``verifier``), made once per model and shared by every thread.

        Raises:
            JudgeNotConfigured: the role's provider isn't set up (a key, the Valar settings, AWS).
        """
        return self._clients.client(self._models[role])

    def _role_call(self, role: str) -> RoleCall:
        """How ``role``'s model is called: its client, its model and the version's params for the role."""
        return RoleCall(self._client(role), self._models[role], getattr(self._version_file.params, role))

    def _answer(self, item: JudgeInput) -> tuple[str, str]:
        """The answer as the judge reads it, and its evidence key."""
        answer = format_answer_for_judge(item.answer, item.citations, version_file=self._version_file)
        return answer, evidence_key(self.version, item.question, answer, item.output_schema)

    def evidence_key(self, item: JudgeInput) -> str:
        """The key of ``item``'s evidence (``Evidence.key``): a hash of the version, question, answer and schema.

        It is the key to cache evidence under: a saved ``Evidence``
        (``model_dump_json``) can be loaded (``Evidence.model_validate_json``) and passed to ``score`` instead of
        gathering it again. Computed without any call.
        """
        return self._answer(item)[1]

    def evidence_provider_for(self, item: JudgeInput, exclude: str | Collection[str] | None = None) -> str:
        """The evidence provider this version picks for ``item``: one per question (with its schema), so every answer to
        it is checked by the same provider. A pick this judge excludes (``exclude_evidence_providers``), or one in
        ``exclude`` (the provider that wrote this answer, or every provider an agent wrote it from), is made again
        among the rest. With only providers in ``exclude`` left, one of them is returned: the caller decides what an
        answer with no other provider gets. Computed without any call."""
        providers = self._version_file.evidence.search_providers
        own = [exclude] if isinstance(exclude, str) else list(exclude or ())
        key = question_key(self.version, item.question, item.output_schema)
        pick = evidence_provider(providers, key, {*self.excluded_evidence_providers, *own})
        # The pick stands only when nothing else is left: then the providers this judge allows are all in ``exclude``.
        own_allowed = [p for p in providers if p in own and p not in self.excluded_evidence_providers]
        return own_allowed[0] if pick in self.excluded_evidence_providers and own_allowed else pick

    def gather_evidence(self, item: JudgeInput, tools: EvidenceTools | None = None) -> Evidence:
        """Fact-check the answer, searching with ``tools``, or by default with the evidence provider the judge
        version picks for this answer's question (``evidence_provider_for``). A failure that only this answer meets (a
        blip, an unparseable reply) is the evidence's error, and the dimensions needing it then fail when scored. An
        answer with nothing to check (``is_empty_answer``: empty, whitespace, or JSON with no populated value) is not
        fact-checked: its report is empty and says so (``skipped``), with no model or web call.

        Raises:
            JudgeNotConfigured: a key missing or refused, or ``tools`` refused for good.
            UnknownEvidenceProvider: ``tools`` search with a provider this judge excludes.
        """
        if (named := getattr(tools, "provider", None)) in self.excluded_evidence_providers:
            raise UnknownEvidenceProvider(f"evidence provider {named!r} is excluded from this judge")
        self.check()
        answer, key = self._answer(item)
        if tools is None:
            pinned = None
            provider = self.evidence_provider_for(item)
        else:
            # Tools of the caller's own that don't name their provider are recorded as ``custom``.
            pinned = provider = str(getattr(tools, "provider", None) or "custom")
        gathered_at = datetime.now(UTC)
        started = time.monotonic()
        with llm_usage_meter() as meter:
            report, failure = self._fact_check(item, answer, tools, provider)
        return Evidence(
            judge_version=self.version,
            key=key,
            report=report,
            error=result_error(failure) if failure else None,
            error_type=failure.error_type if failure else None,
            evidence_provider=provider,
            gathered_at=gathered_at,
            settings=self._settings(pinned or "version", page_hosts([provider])),
            seconds=round(time.monotonic() - started, 1),
            usage=[Usage(role="verifier", **asdict(row)) for row in meter.records()],
            unreported_tool_calls=failure.tool_calls if failure else [],
        )

    def _fact_check(
        self, item: JudgeInput, answer: str, tools: EvidenceTools | None, provider: str
    ) -> tuple[EvidenceReport | None, JudgeError | None]:
        """The answer's evidence report, searching with ``tools`` (by default ``provider``'s), or the failure only it
        met. An answer with nothing to check gets an empty report that says so, with no verifier or web call; the
        dimensions score it (an empty answer: 1).

        Raises:
            JudgeNotConfigured: a key missing or refused, or ``tools`` refused for good.
        """
        if is_empty_answer(item.answer):
            return EvidenceReport(skipped="empty answer"), None
        try:
            with _fatal_is_not_configured():
                report = fact_check(
                    item.question,
                    answer,
                    item.output_schema,
                    version_file=self._version_file,
                    verifier=self._role_call("verifier"),
                    tools=tools if tools is not None else WebRouterEvidence(provider),
                )
        except JudgeError as exc:
            return None, exc
        return report, None

    def score(self, item: JudgeInput, evidence: Evidence) -> Judgement:
        """Score every dimension with ``evidence``. One the judge failed on is an error, never a score.

        Raises:
            JudgeNotConfigured: a key missing or refused.
            ValueError: ``evidence`` gathered under another judge version, which reads it differently, or for another
                answer (its key is not ``item``'s), or a report that can't be read (``pydantic.ValidationError``).
        """
        answer = self._answer_for(item, evidence)
        self.check()
        started = time.monotonic()
        grade = self._grader()
        failure = (
            JudgeError(
                evidence.error or "evidence unavailable", error_type=evidence.error_type or ErrorType.PROVIDER_TRANSIENT
            )
            if evidence.report is None
            else None
        )
        with llm_usage_meter() as meter, _fatal_is_not_configured():
            dimensions = score_answer(
                question=item.question,
                answer=answer,
                output_schema=item.output_schema,
                grade=grade,
                version_file=self._version_file,
                evidence=evidence.report,
                evidence_error=failure,
                as_of=evidence.gathered_at.date(),
            )
        scored = [d.score for d in dimensions.values() if d.status == "scored" and d.score is not None]
        return Judgement(
            judge_version=self.version,
            dimensions=dimensions,
            overall=_overall(scored, dimensions),
            scored=len(scored),
            evidence_web_calls=evidence.web_calls,
            evidence_web_evals=evidence.settings.web_evals,
            settings=self._settings(
                evidence.settings.evidence, evidence.settings.hosts, verifier=evidence.settings.models["verifier"]
            ),
            seconds=round(evidence.seconds + time.monotonic() - started, 1),
            usage=[*evidence.usage, *(Usage(role="judge", **asdict(row)) for row in meter.records())],
        )

    def _answer_for(self, item: JudgeInput, evidence: Evidence) -> str:
        """The answer as the judge reads it, once ``evidence`` is known to be this version's, for this answer.

        Raises:
            EvidenceFromAnotherVersion: ``evidence`` was gathered under another judge version.
            EvidenceForAnotherAnswer: its key is not ``item``'s.
        """
        if evidence.judge_version != self.version:
            raise EvidenceFromAnotherVersion(
                f"evidence from {evidence.judge_version!r} can't be scored by {self.version!r}: gather it again with "
                f"this judge (gather_evidence), or score it with a {evidence.judge_version!r} judge"
            )
        answer, key = self._answer(item)
        if evidence.key != key:
            raise EvidenceForAnotherAnswer(
                "evidence for another answer can't score this one: its key is not this answer's. Gather this answer's "
                "evidence (gather_evidence), or load the evidence saved under its key (evidence_key)"
            )
        return answer

    def _grader(self) -> Callable[[str, str], DimensionGrade]:
        """One dimension's grading: the judge model at the version's thinking budget and effort for that dimension."""
        call = self._role_call("judge")
        budget, effort = self.thinking_budget.judge, self.effort.judge

        def grade(dimension: str, prompt: str) -> DimensionGrade:
            judge = call.with_thinking(budget.for_dimension(dimension), effort.for_dimension(dimension))
            with step(f"judge:{dimension}"):
                return grade_prompt(prompt, judge=judge, texts=self._version_file.scoring)

        return grade


def _overall(scored: list[float], dimensions: Mapping[str, Dimension]) -> float | None:
    """The equal-weight mean of the ``scored`` dimensions' scores; None if any dimension errored or none scored."""
    if not scored or any(d.status == "error" for d in dimensions.values()):
        return None
    return round(sum(scored) / len(scored), 2)


@contextmanager
def _fatal_is_not_configured() -> Iterator[None]:
    """A failure every answer would meet (a key missing or refused: ``provider_fatal``, or the evidence tools' auth
    error) is raised as ``JudgeNotConfigured``; any other passes through."""
    try:
        yield
    except EvidenceAuthError as exc:
        raise JudgeNotConfigured(str(exc)) from exc
    except JudgeError as exc:
        if exc.error_type == ErrorType.PROVIDER_FATAL:
            raise JudgeNotConfigured(str(exc)) from exc
        raise
