"""The lines of a run's files: the input's (``AnswerRecord``, read by ``read_answers``), the output's
(``ScoreRecord``, with its ``Cost``) and a run directory's ``manifest.json`` (``Manifest``)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from typing import Any, Literal, TextIO

from pydantic import Field, ValidationError, field_serializer

from web_evals.clients.models.base import CallSettings
from web_evals.clients.models.refs import client_class
from web_evals.errors import describe
from web_evals.scoring.judge_version import ThinkingBudget, ThinkingEffort
from web_evals.strict import Strict
from web_evals.types import Evidence, JudgeInput, Judgement, Settings


class Cost(Strict):
    """What one answer (or a run) cost. A part that couldn't be priced is None, and so is the total."""

    models_usd: float | None = Field(
        description="Model tokens, verifier and judge together; None if a model's price is unknown."
    )
    web_calls_usd: float | None = Field(
        description="The evidence provider's searches and page reads; None if unpriced."
    )
    total_usd: float | None = Field(description="Both parts; None unless both are known.")
    unpriced: list[str] = Field(
        default_factory=list, description="What had no price: model ids and 'web_calls:<provider>'."
    )


class AnswerRecord(JudgeInput):
    """One line of the input file. An unknown key is an error, so a misnamed field (``sources`` for ``citations``) is
    never scored as missing."""

    id: str | None = Field(default=None, description="Your id for the answer; copied to its score line.")


class ScoreRecord(Strict):
    """One line of the output file: the answer's fact-check and scores, or why it has none."""

    id: str | None
    line: int = Field(description="1-based line of the answer in the input file.")
    judge_version: str
    evidence: Evidence | None = None
    judgement: Judgement | None = None
    repeats: list[Judgement] = Field(
        default_factory=list,
        description="With --repeats N: the judge's other N-1 scorings of the same evidence, in order. The run's means "
        "use ``judgement`` alone; these measure how much the judge moves (summary ``judge_spread``).",
    )
    cost: Cost | None = Field(default=None, description="What the answer cost, priced as the run was asked to.")
    seconds: float | None = Field(default=None, description="Wall time for this answer, failed ones included.")
    error: str | None = None
    failure: Literal["invalid_line", "failed"] | None = Field(
        default=None,
        description="Why the answer has no result, with ``error`` saying more: 'invalid_line' (the input line isn't "
        "an answer, nothing ran) or 'failed' (it ran and failed). None when it ran to a judgement.",
    )
    evidence_reused_from: str | None = Field(
        default=None,
        description="The run directory or scores file this answer's evidence was reused from (--reuse-evidence): its "
        "cost is the scoring alone. None: this run gathered it.",
    )


# The call settings a manifest leaves out, so a resume may differ in them and ``--like`` doesn't replay them. ``hosts``:
# where calls go, not what they send (another endpoint of the same service, or a provider's page reads, may finish a
# run). ``fallback_window``: set by the client's code, which the ``web_evals`` release already pins.
_NOT_FINGERPRINTED = {"hosts", "fallback_window"}
_REPLAYED_CALL_SETTINGS = set(CallSettings.model_fields) - _NOT_FINGERPRINTED


class Configuration(Strict):
    """What a run asks the judge with, beyond its input: what a resume must match and ``--like`` replays."""

    judge_version: str
    version_sha256: str
    models: dict[str, str]
    thinking_budget: ThinkingBudget | None = Field(
        default=None,
        description="The version's thinking budget per stage and dimension, as the run sent it; None for a run "
        "recorded before it was.",
    )
    effort: ThinkingEffort | None = Field(
        default=None,
        description="The version's thinking effort per stage and dimension, as the run sent it; None for a run "
        "recorded before it was.",
    )
    thinking_control: dict[str, str] | None = Field(
        default=None,
        description="Which thinking setting each role's model was sent ('effort', 'budget' or 'none'); None for a "
        "run recorded before it was.",
    )
    evidence: str = Field(description="'version', or the provider pinned for every answer.")
    excluded_evidence: list[str] = Field(
        default_factory=list, description="Evidence providers the judge never picked; empty for none."
    )
    call_settings: CallSettings = Field(description="What every call sends beyond the version file.")
    web_evals: str

    @field_serializer("call_settings")
    def _fingerprinted(self, settings: CallSettings) -> dict[str, Any]:
        return settings.model_dump(exclude=_NOT_FINGERPRINTED)

    @classmethod
    def of_record(cls, record: ScoreRecord) -> Configuration | None:
        """What ``record`` was produced with; None for one with neither evidence nor a judgement (an invalid line).

        A judgement's settings name the version, models and evidence, but hold only the judge model's own call
        settings; the evidence's hold both roles' of the judge that gathered it. So the judge model's fields come from
        the judgement and the rest from the evidence.
        """
        judged = record.judgement.settings if record.judgement else None
        gathered = record.evidence.settings if record.evidence else None
        settings = judged or gathered
        if settings is None:
            return None
        calls = (gathered or settings).model_dump(include=_REPLAYED_CALL_SETTINGS)
        if judged is not None:
            judge_fields = client_class(judged.models["judge"]).read_call_settings().model_fields_set
            calls.update(judged.model_dump(include=judge_fields & _REPLAYED_CALL_SETTINGS))
        return cls(
            judge_version=record.judge_version,
            version_sha256=settings.version_sha256,
            models=settings.models,
            thinking_budget=settings.thinking_budget,
            effort=settings.effort,
            thinking_control=_thinking_control(judged, gathered),
            evidence=settings.evidence,
            excluded_evidence=settings.excluded_evidence,
            call_settings=CallSettings(**calls),
            web_evals=settings.web_evals,
        )


def _thinking_control(judged: Settings | None, gathered: Settings | None) -> dict[str, str] | None:
    """Each role's thinking control: the evidence's for both roles of the judge that gathered it, the judgement's for
    its judge model; None when neither recorded one."""
    found = [s.thinking_control for s in (gathered, judged) if s is not None and s.thinking_control is not None]
    return {role: control for each in found for role, control in each.items()} if found else None


class Like(Strict):
    """Where a run's configuration was replayed from (``--like``)."""

    source: str = Field(description="The run directory or scores file it was read from, as given.")
    changed: list[str] = Field(
        default_factory=list,
        description="What differed from the source and --allow-release-change let through, as 'name: recorded -> "
        "here' (the web-evals release, the version file's digest).",
    )


class Manifest(Configuration):
    """What a run was asked with (``manifest.json``)."""

    input: str = Field(description="The input file's name.")
    input_sha256: str
    started_at: datetime
    command: list[str] | None = Field(
        default=None,
        description="The command line that started the run: its arguments only, never the environment or a key. None "
        "for a run not started by the CLI.",
    )
    like: Like | None = Field(default=None, description="The run whose configuration this one replayed (--like).")
    reuse_evidence: str | None = Field(
        default=None,
        description="The run directory or scores file whose saved evidence this run reused where it matched "
        "(--reuse-evidence); each answer's ``evidence_reused_from`` says whether its was.",
    )
    repeats: int = Field(
        default=1, description="Judge calls per answer on the same evidence (--repeats); a resume must match it."
    )

    def fingerprint(self) -> dict[str, Any]:
        """What a resume must match: anything that can change a score, so its ``Configuration`` and the input's
        digest. Not the input's name, the start, nor how the run was asked for (the command line, ``like``): what
        they resolved to is in the configuration. Nor where evidence was reused from: evidence is reused only for the
        same evidence key, and each answer records whether its evidence was."""
        return self.model_dump(mode="json", exclude={"input", "started_at", "command", "like", "reuse_evidence"})


Item = tuple[int, AnswerRecord | str]  # an input line's number, and its answer or why it is invalid


def read_answers(lines: TextIO) -> Iterator[Item]:
    """Each non-blank line as an answer, or why it isn't one; read lazily, as answers start. ``lines`` is opened with
    ``errors="surrogateescape"``, so a line that isn't UTF-8 is that line's error, not the run's."""
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            line.encode("utf-8")
        except UnicodeEncodeError:
            yield number, "invalid line: not UTF-8"
            continue
        try:
            yield number, AnswerRecord.model_validate_json(line)
        except ValidationError as exc:
            yield number, f"invalid line: {describe(exc)}"
