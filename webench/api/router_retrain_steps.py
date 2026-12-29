"""The steps of ``webench router retrain providers``: ask and judge some questions, read the answers, save the table."""

import csv
import tempfile
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from itertools import product
from pathlib import Path
from typing import Literal

from webench.api.commands import judge, run
from webench.api.models import Env, RunRequest
from webench.api.router_build import git_state, web_router_version
from webench.api.router_retrain_folder import Spent, keep_unscored_judging, spent_on
from webench.api.runtime import Runtime
from webench.config import VendorConfig, VendorConfigs
from webench.hashing import file_sha256, sha256_hex, vendor_config_hash
from webench.models import Record, Response, Verdict, Vertical
from webench.router.candidate import Artifact, MeasuredDays, candidate_lock, read_candidate, write_candidate
from webench.router.method_table import METHOD_TABLE_FILE, PreviousTable
from webench.router.provider_answers import Setting, load_answers
from webench.router.provider_compare import RivalVerdict, compare
from webench.router.provider_rule import ProviderRule
from webench.router.retrain_settings import RetrainSettings
from webench.router.retrained_table import NewNumbers, RetrainedTable
from webench.rules import Key, final_responses
from webench.runner.plan import still_to_ask
from webench.scoring.policy import EvidencePolicy
from webench.scoring.run import Charge, failed_by_themselves, is_same_error_stop, responses_to_score
from webench.scoring.store import first_pass
from webench.store import RunFolder, read_jsonl
from webench.vendors.errors import is_out_of_credit


@dataclass(frozen=True)
class Compared:
    """What the settings compare, with the files they name read."""

    settings: RetrainSettings
    settings_sha256: str
    rule: ProviderRule
    rule_sha256: str
    table: PreviousTable
    configs: VendorConfigs
    today: VendorConfig
    rivals: tuple[VendorConfig, ...]


@contextmanager
def ids_file(ids: Sequence[str]) -> Iterator[Path]:
    """``ids`` in a file that ``RunRequest.ids`` takes."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "ids.csv"
        with path.open("w", newline="") as file:
            csv.writer(file).writerows([["id"], *([one] for one in ids)])
        yield path


def keys_of(configs: VendorConfigs, vendor_configs: Sequence[str], ids: Sequence[str]) -> frozenset[Key]:
    """The answers of ``vendor_configs`` to ``ids``."""
    hashes = [vendor_config_hash(one, configs.answer_writer) for one in configs.select(vendor_configs)]
    return frozenset(product(ids, hashes))


def unscored_in(run_dir: Path, scorer_version: str, keys: Collection[Key] | None = None) -> frozenset[str]:
    """The response ids of the answers (of ``keys``, when given) that are made and have no score."""
    folder = RunFolder(run_dir)
    unscored = responses_to_score(folder, scorer_version, first_pass(folder, scorer_version), only=keys)
    return frozenset(one.response_id for one in unscored)


class Missing(Record):
    """What a step still lacks."""

    answers: int  # those the runner would ask (again): a provider's own failure and a cut-off answer aren't
    scores: int


def missing_in(run_dir: Path, scorer_version: str, keys: Collection[Key]) -> Missing:
    finals = final_responses(read_jsonl(RunFolder(run_dir).responses, Response))
    return Missing(
        answers=sum(still_to_ask(finals.get(key)) for key in keys),
        scores=len(unscored_in(run_dir, scorer_version, keys)),
    )


@dataclass(frozen=True)
class Asking:
    """How every step asks and judges."""

    root: Path
    out: Path
    run: RunRequest  # the tool, the suite and where the run folder goes
    run_dir: Path
    ids: tuple[str, ...]  # of every planned question
    configs: VendorConfigs
    evidence: EvidencePolicy
    scorer_version: str  # the judge's under ``evidence``
    judge_usd_per_answer: float
    leave_out_unscored: bool
    env: Env
    runtime: Runtime
    workers: int
    max_usd: float  # over every step and attempt

    @property
    def verdict_file(self) -> Path:
        return first_pass(RunFolder(self.run_dir), self.scorer_version).verdict_file

    def spent(self) -> Spent:
        return spent_on(self.out, self.run_dir, self.ids, self.configs)


class Stopped(Record):
    """Something is still to ask or judge."""

    why: str
    missing: Missing
    spent: Spent


class Judged(Record):
    """Every answer asked for is there and scored, but for those left out."""

    run_dir: Path
    scorer_version: str
    spent: Spent
    unscored: int  # answers in the folder that are left out because they have no score


def _ask(
    asking: Asking, vendor_configs: Sequence[str], ids: Sequence[str], *, max_usd: float
) -> Literal["capped", "interrupted"] | None:
    """Asks what is missing; what ended it early, if anything."""
    if max_usd <= 0:
        return "capped"
    with ids_file(ids) as path:
        changes = {"vendor_configs": [*vendor_configs], "ids": path, "max_usd": max_usd}
        asked = run(asking.root, asking.run.model_copy(update=changes), asking.env, asking.runtime)
    if asked.cancelled:
        return "interrupted"
    return "capped" if asked.stopped is not None else None


@dataclass(frozen=True)
class _Judging:
    """What one call to the judge did."""

    lines: tuple[Verdict, ...] = ()  # what it wrote to the verdict file
    error: str | None = None  # never passed on: it can quote an answer
    capped: bool = False


def _judge(asking: Asking, keys: Collection[Key]) -> _Judging:
    """Judges the answers of ``keys`` without a score, for what is left of the cap."""
    if (left := asking.max_usd - asking.spent().usd) <= 0:
        return _Judging(capped=True)
    lines_before = len(read_jsonl(asking.verdict_file, Verdict))
    charges: list[Charge] = []
    try:
        judged = judge(
            asking.run_dir,
            asking.env,
            workers=asking.workers,
            evidence=asking.evidence,
            only=keys,
            max_usd=left,
            charges=charges,
            runtime=asking.runtime,
        )
    finally:  # after Ctrl-C as well: what was charged stays spent
        lines = tuple(read_jsonl(asking.verdict_file, Verdict)[lines_before:])
        keep_unscored_judging(asking.out, charges, lines)
    return _Judging(lines=lines, error=judged.first_error, capped=judged.spent_usd >= left)


def _refuses_the_rest(asking: Asking, keys: Collection[Key], judging: _Judging) -> bool:
    """Whether the judge failed on each answer of ``keys`` without a score for that answer's own reason: in this
    ``judging``, or in any attempt when the same error several times in a row stopped it. After another stop nobody
    knows what it would say of those it didn't come to."""
    any_attempt = judging.error is not None and is_same_error_stop(judging.error)
    lines = read_jsonl(asking.verdict_file, Verdict) if any_attempt else judging.lines
    return unscored_in(asking.run_dir, asking.scorer_version, keys) <= failed_by_themselves(lines)


def _why_unscored(asking: Asking, keys: Collection[Key], judging: _Judging, *, refused: bool) -> str:
    """How many answers have no score, where the reasons are, and what to do. ``refused``: ``_refuses_the_rest``."""
    unscored = unscored_in(asking.run_dir, asking.scorer_version, keys)
    tried = {line.response_id for line in judging.lines}
    said = [f"{len(unscored)} answers have no score"]
    if unscored & tried:
        said.append(f"the reasons are in {asking.verdict_file}")
    if refused:
        said.append(
            "if the judge works and still refuses these answers, --leave-out-unscored goes on without their scores: "
            "the result is final"
        )
    elif judging.error and unscored - tried:
        out_of_credit = is_out_of_credit(judging.error)
        said.append("the judge is out of credit" if out_of_credit else "the judge stopped: --dry-run checks its keys")
    return "; ".join(said)


def ask_and_judge(asking: Asking, vendor_configs: Sequence[str], ids: Sequence[str]) -> Judged | Stopped:
    """Asks ``vendor_configs`` those of ``ids`` they have no answer to, and judges their answers without a score. The
    cap stops the asking while the judge can still be paid for each answer made and to be made, so what was made is
    judged then too. After Ctrl-C it isn't."""
    keys = keys_of(asking.configs, vendor_configs, ids)
    missing, ended, judging = missing_in(asking.run_dir, asking.scorer_version, keys), None, _Judging()
    if missing.answers:
        for_the_judge = (missing.answers + missing.scores) * asking.judge_usd_per_answer
        ended = _ask(asking, vendor_configs, ids, max_usd=asking.max_usd - asking.spent().usd - for_the_judge)
        missing = missing_in(asking.run_dir, asking.scorer_version, keys)
    if ended == "interrupted":
        why = "interrupted: the same command goes on with the rest"
        return Stopped(why=why, missing=missing, spent=asking.spent())
    if missing.scores:
        judging = _judge(asking, keys)
        missing = missing_in(asking.run_dir, asking.scorer_version, keys)
    spent = asking.spent()
    refused = bool(missing.scores) and not missing.answers and _refuses_the_rest(asking, keys, judging)
    if not missing.answers and (not missing.scores or (refused and asking.leave_out_unscored)):
        unscored = len(unscored_in(asking.run_dir, asking.scorer_version))
        return Judged(run_dir=asking.run_dir, scorer_version=asking.scorer_version, spent=spent, unscored=unscored)
    if not refused and (ended == "capped" or judging.capped or spent.usd >= asking.max_usd):
        why = f"--max-usd ${asking.max_usd:.2f} stopped it, with ${spent.usd:.2f} spent: raise it to go on"
    elif missing.scores:
        why = _why_unscored(asking, keys, judging, refused=refused)
    else:
        why = f"{missing.answers} answers are missing: their calls failed on our side or were never made"
    return Stopped(why=why, missing=missing, spent=spent)


@dataclass(frozen=True)
class Look:
    """What the answers to some questions say of every rival the run was started with."""

    answers: Mapping[str, Setting]
    verdicts: tuple[RivalVerdict, ...]

    @property
    def still_in(self) -> tuple[str, ...]:
        return tuple(one.rival for one in self.verdicts if one.word not in ("OUT", "NO"))


def answers_to(ids: Collection[str], run_dir: Path, scorer_version: str, tool: Vertical) -> dict[str, Setting]:
    """Every config's answers to the questions ``ids`` alone: a resumed run holds more than a first look reads."""
    asked, kept = {*ids}, {}
    for name, setting in load_answers(run_dir, tool, scorer_version).settings.items():
        answers = {question: given for question, given in setting.answers.items() if given.keys() <= asked}
        kept[name] = setting.model_copy(update={"answers": answers})
    return kept


def look_at(
    ids: Collection[str], run_dir: Path, scorer_version: str, compared: Compared, rivals: Sequence[str]
) -> Look:
    """``rivals`` are all that the run was started with, those dropped as well: how sure a lead has to be depends on how
    many started."""
    tool = compared.settings.tool
    answers = answers_to(ids, run_dir, scorer_version, tool)
    verdicts = compare(answers[compared.today.name], [answers[name] for name in rivals], compared.rule, tool)
    return Look(answers=answers, verdicts=tuple(verdicts))


def save_candidate(
    root: Path,
    folder: Path,
    compared: Compared,
    table: RetrainedTable,
    numbers: Mapping[str, NewNumbers],
    judged: Judged,
) -> None:
    """Writes the table and its entry in candidate.json as ``webench router build plan-providers`` does."""
    commit, dirty = git_state(root)
    measured_on = {
        name: MeasuredDays(first_day=date.fromisoformat(one.first_day), last_day=date.fromisoformat(one.last_day))
        for name, one in numbers.items()
    }
    artifact = Artifact(
        file=METHOD_TABLE_FILE,
        version=compared.settings.version,
        trained_at=max(days.last_day for days in measured_on.values()),
        inputs={
            "rule.toml": compared.rule_sha256,
            f"previous/{METHOD_TABLE_FILE}": compared.table.sha256,
            "responses.jsonl": file_sha256(RunFolder(judged.run_dir).responses),
        },
        release_sha256=compared.settings_sha256,
        web_router_version=web_router_version(),
        webench_commit=commit,
        webench_dirty=dirty,
        scorer_version=judged.scorer_version,
        measured_rows=len(numbers),
        measured_on=measured_on,
        carried=table.carried,
        carried_from_sha256=compared.table.sha256,
        carried_arms=table.carried_arms,
        carried_from_version=web_router_version() if compared.settings.previous is None else None,
    )
    folder.mkdir(parents=True, exist_ok=True)
    with candidate_lock(folder):
        write_candidate(
            folder=folder,
            previous=read_candidate(folder),
            name="method_table",
            artifact=artifact,
            data=table.data,
            sha256=sha256_hex(table.data),
        )
