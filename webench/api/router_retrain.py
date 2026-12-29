"""``webench router retrain providers``: from questions to a table that names a better first choice, or to the word that
today's stays."""

from pathlib import Path
from typing import Literal

from webrouter_data_driven.methods import checked_rows

from webench.api.models import Env
from webench.api.router_retrain_asked import SentCheck
from webench.api.router_retrain_folder import (
    RECORD_FILE,
    RETRAIN_OWNER,
    fixed_inputs,
    refuse_others_files,
    started_with,
    who_checks,
)

# A name given twice is re-exported: what a caller of the two functions below needs is in this module.
from webench.api.router_retrain_plan import RetrainPlan as RetrainPlan
from webench.api.router_retrain_plan import RetrainProvidersRequest as RetrainProvidersRequest
from webench.api.router_retrain_plan import Study, study_of
from webench.api.router_retrain_steps import (
    Asking,
    Judged,
    Look,
    Missing,
    Stopped,
    ask_and_judge,
    look_at,
    save_candidate,
)
from webench.api.runtime import Runtime
from webench.api.setup import run_setup
from webench.errors import RetrainNotReady
from webench.models import Record, Vertical
from webench.report.board import load_run
from webench.router.pick_grid import WholeLine, whole_line, within_reach
from webench.router.provider_compare import Result, RivalVerdict, min_added, result_of
from webench.router.provider_rule import ProviderRule
from webench.router.retrain_odds import Odds as Odds
from webench.router.retrained_table import NewNumbers, new_numbers, retrained_table
from webench.router.sent_requests import SentRequest as SentRequest
from webench.store import FileLock, RunFolder, atomic_write, read_json_record

RESULT_FILE = "retrain_result.json"
CANDIDATE_FOLDER = "candidate"


class RetrainResult(Record):
    """``retrain_result.json``, written last."""

    schema_version: Literal[1] = 1
    result: Result
    why: str
    today: str
    scorer_version: str  # the judge every score came from
    first: str | None = None  # the config the candidate's table names first
    rivals: tuple[RivalVerdict, ...]
    line: WholeLine | None = None
    line_from_today: WholeLine | None = None  # today's table as it is against the new one; it never decides
    numbers: dict[str, NewNumbers]
    spent_usd: float
    unknown_costs: int = 0  # calls whose cost nobody knows; they aren't in ``spent_usd``
    unscored: int = 0  # answers left out because they have no score


class RetrainOutcome(Record):
    out: Path
    result: RetrainResult | None  # None while something is still to ask or judge
    stopped: str | None = None
    missing_answers: int = 0  # planned answers of this step still to ask, or that failed on our side
    missing_scores: int = 0  # answers of this step without a score
    dropped: tuple[str, ...] = ()  # the rivals the first look dropped, when a stopped run's first look is done
    spent_usd: float
    unknown_costs: int = 0  # calls whose cost nobody knows; they aren't in ``spent_usd``


def exit_code_for_retrain(outcome: RetrainOutcome) -> int:
    """0 for each of the three results, 1 while something is still to ask or judge."""
    return 1 if outcome.result is None else 0


def finished_retrain(
    root: Path, request: RetrainProvidersRequest, env: Env, runtime: Runtime | None = None
) -> RetrainOutcome | None:
    """The outcome of a folder that holds its result, as ``retrain_providers`` gives it again; None for any other.
    Writes nothing, and refuses the folders ``retrain_providers`` refuses for what they hold."""
    refuse_others_files(request.out)
    if (result := read_json_record(request.out / RESULT_FILE, RetrainResult)) is None:
        return None
    started_with(root, request.out, request.settings, env, runtime or Runtime())
    return RetrainOutcome(
        out=request.out, result=result, spent_usd=result.spent_usd, unknown_costs=result.unknown_costs
    )


def plan_retrain_providers(
    root: Path,
    request: RetrainProvidersRequest,
    env: Env,
    runtime: Runtime | None = None,
    *,
    sent: SentCheck | None = None,
) -> RetrainPlan:
    """The dry run: calls, cost, checks and how likely each result is. Writes nothing and makes no billed call.

    Refuses the folders ``retrain_providers`` refuses for what they hold (NotARunFolder, RetrainInputsChanged)."""
    runtime = runtime or Runtime()
    refuse_others_files(request.out)
    started = started_with(root, request.out, request.settings, env, runtime)
    return study_of(root, request, env, runtime, sent, started).plan


def _ruled_out(one: RivalVerdict, rule: ProviderRule) -> bool:
    """Whether no gain could make up for it: users can't get the rival, or it surely adds too much cost or time."""
    return not one.can_win or (one.size is not None and min_added(one.size) > rule.may_add_pct)


def _reason(one: RivalVerdict, rule: ProviderRule, tool: Vertical) -> str:
    if one.size is None:
        return f"{one.rival}: {one.why}"
    most = rule.bars(tool).answer.share_using * one.size.change.ci95[1]
    worth = f"{rule.worth_a_test.points:g} are worth a test"
    return f"{one.rival}: {one.why} (at most {most:.1f} points on a whole answer, and {worth})"


def _with_table(root: Path, study: Study, judged: Judged, look: Look, ended: RetrainResult) -> RetrainResult:
    """``ended``, whose first rival won, with what a table that names it first does. One that doesn't fail is saved as
    the candidate."""
    compared, rule, tool = study.compared, study.compared.rule, study.compared.settings.tool
    first = ended.rivals[0].rival
    table = retrained_table(compared.table, ended.numbers, tool, first)
    rows, todays = (within_reach(one, rule, tool) for one in (table.rows, checked_rows(compared.table.rows)))
    # With the same rows on both sides only the named choice can change a pick, so today's is named as well: the
    # new costs alone could move the pick of a table that names none.
    line = whole_line(rows, rows, look.answers, rule, tool, old_first=ended.today, new_first=first)
    todays_first = compared.table.first.get(tool)
    line_from_today = whole_line(todays, rows, look.answers, rule, tool, old_first=todays_first, new_first=first)
    fails = line.word == "FAILS"
    if not fails:
        save_candidate(root, study.plan.out / CANDIDATE_FOLDER, compared, table, ended.numbers, judged)
    said = [f"with {first} named first the whole line says {line.word}: {'; '.join(line.why)}"] if line.why else []
    return ended.model_copy(
        update={
            "result": "not shown" if fails else ended.result,
            "why": "; ".join([ended.why, *said]),
            "first": None if fails else first,
            "line": line,
            "line_from_today": line_from_today,
        }
    )


def _concluded(root: Path, study: Study, judged: Judged, look: Look) -> RetrainResult:
    """What the words come to."""
    rule, tool = study.compared.rule, study.compared.settings.tool
    out_of_reach = [
        RivalVerdict(rival=name, word="NO", why=why, asked=0, read_sha256="")
        for name, why in study.plan.left_out.items()
    ]
    rivals = (*look.verdicts, *out_of_reach)
    ended = RetrainResult(
        result=result_of([one for one in rivals if not _ruled_out(one, rule)], rule, tool),
        why="; ".join(_reason(one, rule, tool) for one in rivals),
        today=study.plan.today,
        scorer_version=judged.scorer_version,
        rivals=rivals,
        numbers=new_numbers(load_run(RunFolder(judged.run_dir), judged.scorer_version), study.ids),
        spent_usd=judged.spent.usd,
        unknown_costs=judged.spent.unknown_costs,
        unscored=judged.unscored,
    )
    return _with_table(root, study, judged, look, ended) if ended.result == "candidate" else ended


def _stopped(out: Path, step: Stopped, dropped: tuple[str, ...] = ()) -> RetrainOutcome:
    """The outcome without a result. What the step read is left out: reading it early would be another look."""
    return RetrainOutcome(
        out=out,
        result=None,
        stopped=step.why,
        missing_answers=step.missing.answers,
        missing_scores=step.missing.scores,
        dropped=dropped,
        spent_usd=step.spent.usd,
        unknown_costs=step.spent.unknown_costs,
    )


def _followed(root: Path, study: Study, asking: Asking, *, first_look_only: bool) -> RetrainOutcome:
    """The plan's two steps, each from where the folder left it."""
    plan_ = study.plan
    judged = ask_and_judge(asking, [plan_.today, *study.rivals], study.first_look_ids)
    if isinstance(judged, Stopped):
        return _stopped(plan_.out, judged)
    look = look_at(study.first_look_ids, judged.run_dir, judged.scorer_version, study.compared, study.rivals)
    if look.still_in:
        dropped = tuple(name for name in study.rivals if name not in look.still_in)
        if first_look_only:
            why = "the first look is done: the same command without --first-look-only asks the rest"
            done = Stopped(why=why, missing=Missing(answers=0, scores=0), spent=judged.spent)
            return _stopped(plan_.out, done, dropped)
        later_ids = study.ids[len(study.first_look_ids) :]
        judged = ask_and_judge(asking, [plan_.today, *look.still_in], later_ids)
        if isinstance(judged, Stopped):
            return _stopped(plan_.out, judged, dropped)
        last = look_at(study.ids, judged.run_dir, judged.scorer_version, study.compared, study.rivals)
        verdicts = (
            *(one for one in last.verdicts if one.rival not in dropped),
            *(one for one in look.verdicts if one.rival in dropped),
        )
        look = Look(answers=last.answers, verdicts=verdicts)
    result = _concluded(root, study, judged, look)
    atomic_write(plan_.out / RESULT_FILE, (result.model_dump_json(indent=2) + "\n").encode())
    return RetrainOutcome(out=plan_.out, result=result, spent_usd=result.spent_usd, unknown_costs=result.unknown_costs)


def retrain_providers(
    root: Path,
    request: RetrainProvidersRequest,
    env: Env,
    runtime: Runtime | None = None,
    *,
    sent: SentCheck | None = None,
) -> RetrainOutcome:
    """Asks, judges and compares. The same command on the same folder resumes it, or gives its result again.

    Refused before any call: a folder with other files (NotARunFolder), one another process is writing to (LockHeld),
    one that was started with other inputs (RetrainInputsChanged), and a check that says NO (RetrainNotReady)."""
    out, runtime = request.out, runtime or Runtime()
    refuse_others_files(out)  # before the lock, which would leave a folder of its own there
    with FileLock(out / RECORD_FILE, owner=RETRAIN_OWNER, clock=runtime.clock):
        if (finished := finished_retrain(root, request, env, runtime)) is not None:
            return finished
        started = started_with(root, out, request.settings, env, runtime)
        study = study_of(root, request, env, runtime, sent, started)
        if failed := [check for check in study.plan.checks if not check.ok]:
            raise RetrainNotReady("; ".join(f"{check.name}: {check.detail}" for check in failed))
        asked = [study.plan.today, *study.rivals]
        if started is None:
            started = fixed_inputs(root, request.settings, asked, study.plan.left_out, env, runtime)
            atomic_write(out / RECORD_FILE, (started.model_dump_json(indent=2) + "\n").encode())
        asking = Asking(
            root=root,
            out=out,
            run=study.run,
            run_dir=run_setup(root, study.run).run_dir,
            ids=study.ids,
            configs=study.compared.configs,
            evidence=who_checks(study.compared.settings, study.compared.configs.select(asked), env, runtime).policy,
            scorer_version=started.judge,
            judge_usd_per_answer=study.compared.settings.judge_usd_per_answer,
            leave_out_unscored=request.leave_out_unscored,
            env=env,
            runtime=runtime,
            workers=request.workers,
            max_usd=request.max_usd,
        )
        return _followed(root, study, asking, first_look_only=request.first_look_only)
