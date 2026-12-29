"""What the folder of ``webench router retrain providers`` keeps beside the answers, and which folders are refused.

``retrain.json`` is what the run was started with. The spend cap, the number of workers and whether answers without a
score may be left out aren't recorded: they may change between attempts."""

from collections.abc import Collection, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import JsonValue
from webrouter_data_driven.methods import checked_rows

from webench import datasets
from webench.api.layout import data_sets_dir, load_configs
from webench.api.models import Env
from webench.api.runtime import Runtime
from webench.config import VendorConfig, VendorConfigs
from webench.errors import NotARunFolder, RetrainInputsChanged
from webench.hashing import file_sha256
from webench.models import AnswerWriterConfig, Record, Response, Verdict, Vertical
from webench.router.method_table import PreviousTable, previous_table
from webench.router.pick_grid import pick, within_reach
from webench.router.provider_rule import ProviderRule, load_provider_rule
from webench.router.retrain_settings import RetrainSettings, load_retrain_settings
from webench.runner.plan import STUCK_OUR_ERRORS
from webench.scoring.policy import DEFAULT_POLICY, EvidencePolicy
from webench.scoring.run import Charge
from webench.store import RunFolder, atomic_write, read_json_record, read_jsonl
from webench.validation.manifest import is_leftover
from webench.validation.stage_spend import stage_spend, total

RECORD_FILE = "retrain.json"
UNSCORED_JUDGING_FILE = "unscored_judging.json"
RETRAIN_OWNER = "webench router retrain providers"


class RetrainInputs(Record):
    """What the first paid call fixes. Files go by their sha256, not by their path."""

    schema_version: Literal[1] = 1
    settings: dict[str, JsonValue]  # every field but the paths of the rule and the table
    rule: str
    table: str
    questions: tuple[str, ...]  # the suite's files, sorted: their order changes nothing
    today: str | None  # None when the table has no row to pick
    judge: str  # the scorer version
    vendor_configs: dict[str, str]  # the hash of each one the run asks, by name
    answer_writer: AnswerWriterConfig  # a run folder's name depends on it, also when it writes no answer
    left_out: dict[str, str] = {}  # the settings' other rivals, each with why the run was started without it


class UnscoredJudging(Record):
    """What the judge charged that no line of a verdict file carries, over every attempt: say, a fact-check it paid for
    before it ran out of credit."""

    schema_version: Literal[1] = 1
    usd: float = 0.0
    unknown_costs: int = 0  # calls whose cost nobody knows


def todays_choice(table: PreviousTable, rule: ProviderRule, tool: Vertical) -> str | None:
    """The config ``table`` picks on a call with no preference and no limit; None when it has no row for one."""
    reachable = within_reach(checked_rows(table.rows), rule, tool)
    row = pick(reachable, tool, prefer=None, cap=None, limit_s=None, first=table.first.get(tool))
    return None if row is None else row.point.id


@dataclass(frozen=True)
class Checkers:
    """Which of the judge's vendors check the run's answers. None that the run asks does, so that all answers to a
    question have the same checker."""

    policy: EvidencePolicy
    left: tuple[str, ...]
    compared: tuple[str, ...]
    excluded: tuple[str, ...]  # by the settings, and not compared
    scorer_version: str  # empty when nobody is left


def who_checks(settings: RetrainSettings, asked: Iterable[VendorConfig], env: Env, runtime: Runtime) -> Checkers:
    judges: tuple[str, ...] = ()
    with suppress(ImportError):  # the ``judge`` check says that web-evals isn't there
        judges = runtime.scorer(env, DEFAULT_POLICY).evidence_vendors
    vendors = {one.vendor for one in asked}
    compared = tuple(name for name in judges if name in vendors)
    policy = EvidencePolicy.of([*settings.exclude_evidence, *compared], allow_own=False)
    left = tuple(name for name in judges if name not in policy.exclude)
    return Checkers(
        policy=policy,
        left=left,
        compared=compared,
        excluded=tuple(name for name in judges if name not in left and name not in compared),
        scorer_version=runtime.scorer(env, policy).scorer_version if left else "",
    )


def fixed_inputs(
    root: Path, settings_file: Path, asked: Collection[str], left_out: Mapping[str, str], env: Env, runtime: Runtime
) -> RetrainInputs:
    """The inputs as they are now, with those of the vendor configs ``asked`` that still exist. Whether they can be
    compared isn't checked: a folder that was started with others is refused for that first."""
    settings = load_retrain_settings(settings_file)
    rule, table = load_provider_rule(settings.rule), previous_table(settings.previous)
    suite = datasets.load_suite(settings.suite, data_sets=data_sets_dir(root))
    suite_files = [*suite.files, *([suite.ids_file] if suite.ids_file else [])]
    configs = load_configs(root)
    asked_configs = {config_hash: one for config_hash, one in configs.configs.items() if one.name in asked}
    return RetrainInputs(
        settings=settings.model_dump(mode="json", exclude={"rule", "previous"}),
        rule=file_sha256(settings.rule),
        table=table.sha256,
        questions=tuple(sorted(file.sha256 for file in suite_files)),
        today=todays_choice(table, rule, settings.tool),
        judge=who_checks(settings, asked_configs.values(), env, runtime).scorer_version,
        vendor_configs={one.name: config_hash for config_hash, one in asked_configs.items()},
        answer_writer=configs.answer_writer,
        left_out={**left_out},
    )


def started_with(root: Path, out: Path, settings_file: Path, env: Env, runtime: Runtime) -> RetrainInputs | None:
    """What the run in ``out`` was started with; None before its first paid call. RetrainInputsChanged when the inputs
    are others now."""
    started = read_json_record(out / RECORD_FILE, RetrainInputs)
    if started is None:
        return None
    now = fixed_inputs(root, settings_file, started.vendor_configs, started.left_out, env, runtime)
    before, after = (
        {**one.settings, **one.vendor_configs, **one.model_dump(exclude={"settings", "vendor_configs"})}
        for one in (started, now)
    )
    if changed := sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name)):
        raise RetrainInputsChanged(
            f"{out / RECORD_FILE}: this folder was started with other inputs ({', '.join(changed)}): put them back as "
            "they were, or give a new --out folder"
        )
    return started


def _unscored_judging(out: Path) -> UnscoredJudging:
    return read_json_record(out / UNSCORED_JUDGING_FILE, UnscoredJudging) or UnscoredJudging()


def keep_unscored_judging(out: Path, charges: Sequence[Charge], lines: Sequence[Verdict]) -> None:
    """Adds what ``lines``, the verdicts of the judging that made these ``charges``, don't carry to the folder's
    ``UnscoredJudging``."""
    charged = sum(charge.usd for charge in charges if charge.usd is not None)
    usd = max(0.0, round(float(charged) - sum(line.cost_usd or 0 for line in lines), 6))
    with_a_line = {line.response_id for line in lines}
    unknown = sum(charge.usd is None and charge.response_id not in with_a_line for charge in charges)
    if usd or unknown:
        before = _unscored_judging(out)
        kept = UnscoredJudging(usd=round(before.usd + usd, 6), unknown_costs=before.unknown_costs + unknown)
        atomic_write(out / UNSCORED_JUDGING_FILE, (kept.model_dump_json(indent=2) + "\n").encode())


class Spent(Record):
    """What a folder's calls cost over every attempt."""

    usd: float = 0.0
    unknown_costs: int = 0  # calls whose cost nobody knows; they aren't in ``usd``


def spent_on(out: Path, run_dir: Path, ids: Collection[str], configs: VendorConfigs) -> Spent:
    """What the answers to ``ids`` and all judging in the folder ``out`` cost."""
    folder = RunFolder(run_dir)
    spend = total(stage_spend(folder, ids, configs.configs).values())
    lines = [
        line
        for line in read_jsonl(folder.responses, Response)
        if line.prompt_id in ids and line.vendor_config_hash in configs.configs
    ]
    ended = {line.response_id for line in lines if line.status != "pending"}
    # Paid once, on two lines: a job's submission is on its last line again, with its cost, and a saved search on the
    # line of each later try to write from it.
    twice = [
        step.cost_usd
        for line in lines
        for step in line.steps
        if (line.status == "pending" and line.response_id in ended) or (line.asked_at and step.kind == "vendor")
    ]
    # The line of an answer that the writer's length limit cut off has no step for the writer.
    cut_off = sum((line.failed_step, line.error_kind) in STUCK_OUR_ERRORS for line in lines)
    unscored = _unscored_judging(out)
    return Spent(
        usd=round(spend.total_usd - sum(usd or 0 for usd in twice) + unscored.usd, 6),
        unknown_costs=spend.unknown - twice.count(None) + cut_off + unscored.unknown_costs,
    )


def refuse_others_files(out: Path) -> None:
    """NotARunFolder for a file, and for a folder with files and no record of a run. One stopped before its record was
    written leaves its locks and the record's temp file."""
    if not out.exists():
        return
    if not out.is_dir():
        raise NotARunFolder(f"--out {out} is a file: give a new or empty folder")
    if (out / RECORD_FILE).is_file():
        return
    if any(
        entry.name != "locks" and not entry.name.startswith(f".{RECORD_FILE}.") and not is_leftover(entry.name)
        for entry in out.iterdir()
    ):
        raise NotARunFolder(f"--out {out} holds files but no {RECORD_FILE}: give a new or empty folder")
