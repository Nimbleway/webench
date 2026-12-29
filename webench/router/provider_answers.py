"""Every provider setting's judged answers, by question, from one run folder."""

import statistics
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from webench.config import SEARCH_BACKED_RESEARCH, VendorConfig
from webench.errors import ModeNotSendable, NoProviderVerdict
from webench.models import ManifestVendorConfig, Record, Response, Verdict, Vertical
from webench.report.board import RunData, load_run
from webench.router.modes import Tier, providers_of, tier_of
from webench.rules import headline_quality, select_prompts
from webench.scoring.checks.closed_book import source_of
from webench.store import RunFolder, read_jsonl
from webench.vendors.research_request import sent_as_job


class Answer(Record):
    """One answer; ``points`` (0-100) is None when nobody scored it, and 0 when the provider failed."""

    points: float | None
    failed: bool
    usd: float | None
    seconds: float | None


class Setting(Record):
    """One provider at one tier. ``answers`` are by question, then by prompt id: a question listed twice in the suite,
    for a second answer to it, is still one question."""

    name: str
    answers: dict[str, dict[str, Answer]]
    tier: Tier | None = None
    refused: str | None = None  # why WebRouter can't run it as measured


class ProviderAnswers(Record):
    run_hash: str
    scorer_version: str
    settings: dict[str, Setting]
    sources: dict[str, frozenset[str]]  # by question: where it comes from, more than one when listed in several


def complete_questions(settings: Sequence[Setting], asked: Iterable[str]) -> list[str]:
    """Those of ``asked`` that every setting answered equally often, with a score for each answer."""

    def complete(question: str) -> bool:
        each = [setting.answers.get(question, {}) for setting in settings]
        equally_often = all(answers.keys() == each[0].keys() for answers in each)
        return equally_often and all(answer.points is not None for answers in each for answer in answers.values())

    return sorted(question for question in asked if complete(question))


def points_of(setting: Setting, questions: Iterable[str]) -> dict[str, float]:
    """The mean of each question's answers."""
    return {
        question: statistics.fmean(
            answer.points for answer in setting.answers[question].values() if answer.points is not None
        )
        for question in questions
    }


def _answer(response: Response, verdicts: Mapping[str, Verdict]) -> Answer:
    quality = headline_quality(response, verdicts)
    points = None if quality is None else 100 * quality
    if response.status != "ok":
        return Answer(points=points, failed=True, usd=None, seconds=None)
    calls = [step for step in response.steps if step.kind == "vendor"]
    costs = [step.cost_usd for step in calls if step.cost_usd is not None]
    usd = sum(costs) if calls and len(costs) == len(calls) else None
    return Answer(points=points, failed=False, usd=usd, seconds=sum(step.latency_s for step in calls))


def setting_of(asked: VendorConfig, answers: dict[str, dict[str, Answer]]) -> Setting:
    """``answers`` with how WebRouter runs what ``asked`` asks, or why it can't."""
    try:
        tier = tier_of(asked)
    except ModeNotSendable as error:
        return Setting(name=asked.name, answers=answers, refused=error.problems[asked.name])
    if tier.provider not in providers_of(asked.tool):
        return Setting(name=asked.name, answers=answers, refused=f"it has no {asked.tool} backend for {tier.provider}")
    return Setting(name=asked.name, answers=answers, tier=tier)


def _entries(run: RunData, folder: Path, tool: Vertical) -> dict[str, ManifestVendorConfig]:
    """The run's settings of ``tool`` by config hash; NoProviderVerdict when what they measured isn't what an
    assistant gets."""
    entries = {key: entry for key, entry in run.manifest.vendor_configs.items() if entry.tool == tool}
    names = [entry.name for entry in entries.values()]
    if twice := sorted({name for name in names if names.count(name) > 1}):
        raise NoProviderVerdict(f"{folder}: {', '.join(twice)} was asked with two sets of params")
    writer = run.manifest.answer_writer
    written = tool == "search" or any(entry.vendor in SEARCH_BACKED_RESEARCH for entry in entries.values())
    if written and writer.results_as != "server_reply":
        raise NoProviderVerdict(
            f'{folder}: the answer writer read {writer.results_as}, a text no assistant sees; set results_as = "server'
            '_reply" in vendor_configs.toml and ask again'
        )
    return entries


def load_answers(folder: Path, tool: Vertical, scorer_version: str | None) -> ProviderAnswers:
    run = load_run(RunFolder(folder), scorer_version)
    if run.scorer_version is None:
        raise NoProviderVerdict(f"{folder} has no scores yet: run `webench judge --run {folder}` first")
    prompts = select_prompts(run.prompts, vertical=tool, split="test")
    # A failed call that `run --retry-failed` asked again still failed for a user: its second answer doesn't count.
    failed = {
        (one.prompt_id, one.vendor_config_hash): one
        for one in read_jsonl(RunFolder(folder).responses, Response)
        if one.status == "vendor_error"
    }
    finals = {**run.finals, **failed}
    settings = {}
    for config_hash, entry in _entries(run, folder, tool).items():
        answers: dict[str, dict[str, Answer]] = {}
        for one in prompts:
            if (response := finals.get((one.id, config_hash))) is None:
                continue
            if sent_as_job(entry.vendor, one):
                raise NoProviderVerdict(f"{folder}: {one.id} was sent as a job, and the router sends a question")
            answers.setdefault(one.text, {})[one.id] = _answer(response, run.verdicts)
        variant = entry.name.partition(f"@{entry.tier}.")[2] or None
        asked = VendorConfig(
            vendor=entry.vendor, tool=entry.tool, tier=entry.tier, variant=variant, params=dict(entry.params)
        )
        settings[entry.name] = setting_of(asked, answers)
    sources: dict[str, frozenset[str]] = {}
    for one in prompts:
        sources[one.text] = sources.get(one.text, frozenset()) | {source_of(one)}
    return ProviderAnswers(
        run_hash=run.manifest.run_hash, scorer_version=run.scorer_version, settings=settings, sources=sources
    )
