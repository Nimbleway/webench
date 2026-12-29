"""The dry run of ``webench router retrain providers``: whom it asks, what that costs, and what stops it."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import Field
from webrouter_data_driven.methods import checked_rows

from webench import datasets
from webench.api.checks import checks
from webench.api.commands import plan
from webench.api.layout import data_sets_dir, load_configs
from webench.api.models import Check, Env, RunRequest
from webench.api.router_retrain_asked import Asked, RequestDifference, SentCheck, who_is_asked
from webench.api.router_retrain_checks import (
    evidence_check,
    max_usd_check,
    prices_check,
    questions_check,
    request_check,
    text_check,
)
from webench.api.router_retrain_folder import Checkers, RetrainInputs, Spent, spent_on, todays_choice, who_checks
from webench.api.router_retrain_steps import Compared, Missing, ids_file, keys_of, look_at, missing_in, unscored_in
from webench.api.runtime import Runtime
from webench.api.setup import run_setup
from webench.errors import InvalidProviderRule, InvalidRetrainSettings, WebenchError
from webench.hashing import file_sha256, sha256_hex
from webench.models import Prompt, Record
from webench.router.method_table import previous_table
from webench.router.provider_rule import load_provider_rule
from webench.router.retrain_odds import Odds, odds_of
from webench.router.retrain_settings import RetrainSettings, load_retrain_settings
from webench.router.sent_requests import SentRequest


class RetrainProvidersRequest(Record):
    settings: Path
    out: Path
    max_usd: float = Field(gt=0, allow_inf_nan=False)  # answers and judging together, over every attempt
    workers: int = 16
    leave_out_unscored: bool = False  # go on without the scores the judge can't give
    first_look_only: bool = False  # stop when the first look is done


class RetrainPlan(Record):
    out: Path
    today: str
    rivals: tuple[str, ...]  # those that would be asked
    left_out: dict[str, str]  # the other rivals of the settings, each with why it isn't asked
    dropped: tuple[str, ...] = ()  # the rivals the first look dropped, which cost nothing more
    first_look_questions: int
    questions: int
    calls_first_look: int
    calls_at_most: int
    first_look_usd: float | None  # None when a call has no price
    at_most_usd: float | None
    spent_usd: float
    unknown_costs: int = 0  # calls in this folder whose cost nobody knows; they aren't in ``spent_usd``
    max_usd: float
    sent: tuple[SentRequest, ...]
    differences: tuple[RequestDifference, ...]
    checks: tuple[Check, ...]
    odds: tuple[Odds, ...]  # none when no rival is left to ask


def _compared(root: Path, path: Path) -> Compared:
    settings = load_retrain_settings(path)
    rule, tool, configs = load_provider_rule(settings.rule), settings.tool, load_configs(root)
    rivals = configs.select(settings.rivals, tool=tool)
    if rule.rivals is not None and len(rivals) > rule.rivals:
        raise InvalidProviderRule(
            f"{settings.rule} names {rule.rivals} rivals, and {path} {len(rivals)}: ask no more than the rule names"
        )
    table = previous_table(settings.previous)
    if (choice := todays_choice(table, rule, tool)) is None:
        raise InvalidRetrainSettings(f"{path}: the method table has no {tool} row the installed WebRouter can run")
    (today,) = configs.select([choice], tool=tool)
    if today in rivals:
        raise InvalidRetrainSettings(f"{path}: rivals names {today.name}, which is today's choice: leave it out")
    measured = {row.point.id for row in checked_rows(table.rows) if row.method == tool}
    if missing := [rival.name for rival in rivals if rival.name not in measured]:
        raise InvalidRetrainSettings(
            f"{path}: the method table has no row for {', '.join(missing)}: build a table that has one with `webench "
            "router build plan-providers` first"
        )
    return Compared(
        settings=settings,
        settings_sha256=file_sha256(path),
        rule=rule,
        rule_sha256=file_sha256(settings.rule),
        table=table,
        configs=configs,
        today=today,
        rivals=tuple(rivals),
    )


@dataclass(frozen=True)
class _Suite:
    """The suite's test questions, or why they can't be read."""

    questions: Sequence[Sequence[Prompt]] = ()  # each different text as the prompts that ask it, in asking order
    unreadable: str | None = None


def _suite(root: Path, settings: RetrainSettings) -> _Suite:
    """The order goes by each text's sha256: a suite's own may go by topic."""
    try:
        suite = datasets.load_suite(settings.suite, data_sets=data_sets_dir(root))
        prompts = datasets.load_prompts(suite, vertical=settings.tool, split="test", data_sets=data_sets_dir(root))
    except (WebenchError, OSError) as error:
        return _Suite(unreadable=str(error))
    by_text: dict[str, list[Prompt]] = {}
    for prompt in prompts:
        by_text.setdefault(prompt.text, []).append(prompt)
    return _Suite(questions=[by_text[text] for text in sorted(by_text, key=lambda text: sha256_hex(text.encode()))])


def _ids(questions: Sequence[Sequence[Prompt]]) -> tuple[str, ...]:
    return tuple(prompt.id for prompts in questions for prompt in prompts)


def _dropped(
    run_dir: Path, scorer_version: str, compared: Compared, rivals: Sequence[str], ids: Sequence[str]
) -> tuple[str, ...]:
    """The rivals that the first look, the questions ``ids``, dropped. None while an answer or a score of it is missing:
    nobody may see a word before."""
    keys = keys_of(compared.configs, [compared.today.name, *rivals], ids)
    if missing_in(run_dir, scorer_version, keys) != Missing(answers=0, scores=0):
        return ()
    still_in = look_at(ids, run_dir, scorer_version, compared, rivals).still_in
    return tuple(name for name in rivals if name not in still_in)


class _ToAsk(Record):
    """What is still to ask and to judge on some of the questions."""

    answers: int = 0  # to ask
    usd: float | None = 0.0  # vendors, answer writer and judge; None when a call has no price
    unpriced: tuple[str, ...] = ()


def _to_ask(
    root: Path, run: RunRequest, env: Env, compared: Compared, ids: Sequence[str], started: RetrainInputs | None
) -> _ToAsk:
    if not ids:
        return _ToAsk()
    with ids_file(ids) as path:
        planned = plan(root, run.model_copy(update={"ids": path}), env)
    answers = sum(row.calls for row in planned.rows)
    costs = {row.vendor_config: row.estimated_cost_usd for row in planned.rows}
    if planned.answer_writer_calls:
        costs["the answer writer"] = planned.answer_writer_estimated_cost_usd
    unpriced = tuple(name for name, usd in costs.items() if usd is None)
    asking = sum(usd for usd in costs.values() if usd is not None)
    keys = keys_of(compared.configs, run.vendor_configs or [], ids)
    unscored = unscored_in(planned.run_dir, started.judge, keys) if started else ()
    judging = (answers + len(unscored)) * compared.settings.judge_usd_per_answer
    return _ToAsk(answers=answers, usd=None if unpriced else asking + judging, unpriced=unpriced)


@dataclass(frozen=True)
class _Scope:
    """Whom the run asks, and which questions, as its folder leaves them."""

    compared: Compared
    users: Asked
    suite: _Suite
    first_look: Sequence[Sequence[Prompt]]
    planned: Sequence[Sequence[Prompt]]  # the first look's included
    dropped: tuple[str, ...]  # at the first look
    rivals: tuple[str, ...]  # those still in
    run: RunRequest  # of today's choice and the rivals still in
    spent: Spent


def _scope(
    root: Path, request: RetrainProvidersRequest, sent: SentCheck | None, started: RetrainInputs | None
) -> _Scope:
    compared = _compared(root, request.settings)
    settings, bars = compared.settings, compared.rule.bars(compared.settings.tool)
    users, suite = who_is_asked(compared, sent, started), _suite(root, settings)
    first_look, planned = suite.questions[: bars.first_look], suite.questions[: bars.verdict]
    today = compared.today.name
    run = RunRequest(tool=settings.tool, suite=settings.suite, vendor_configs=[today, *users.rivals], runs=request.out)
    dropped: tuple[str, ...] = ()
    spent = Spent()
    if planned:
        run_dir = run_setup(root, run).run_dir
        spent = spent_on(request.out, run_dir, _ids(planned), compared.configs)
        dropped = _dropped(run_dir, started.judge, compared, users.rivals, _ids(first_look)) if started else ()
    rivals = tuple(name for name in users.rivals if name not in dropped)
    return _Scope(
        compared=compared,
        users=users,
        suite=suite,
        first_look=first_look,
        planned=planned,
        dropped=dropped,
        rivals=rivals,
        run=run.model_copy(update={"vendor_configs": [today, *rivals]}),
        spent=spent,
    )


def _checks(
    root: Path,
    request: RetrainProvidersRequest,
    env: Env,
    checkers: Checkers,
    scope: _Scope,
    first: _ToAsk,
    every: _ToAsk,
) -> tuple[Check, ...]:
    """``first`` is what the first look still has to ask, and ``every`` what the whole run has."""
    compared, asked, settings = scope.compared, scope.users.configs, scope.compared.settings
    found = {check.name: check for check in checks(root, scope.run, env, checkers.policy)}
    if scope.suite.unreadable is not None:
        found["suite"] = Check(name="suite", ok=False, detail=scope.suite.unreadable)
    asking, capped = ("the first look", first) if request.first_look_only else ("the run", every)
    return (
        *found.values(),
        questions_check(scope.suite.questions, settings.tool, compared.rule.bars(settings.tool).verdict, asked),
        text_check(compared),
        request_check(scope.users),
        evidence_check(checkers),
        prices_check(every.unpriced),
        max_usd_check(capped.usd, scope.spent.usd, request.max_usd, asking=asking),
    )


@dataclass(frozen=True)
class Study:
    """The plan, and what the run needs to follow it."""

    plan: RetrainPlan
    compared: Compared
    rivals: tuple[str, ...]  # all that the run asks from its start, those dropped as well
    run: RunRequest
    first_look_ids: tuple[str, ...]
    ids: tuple[str, ...]  # of every planned question, the first look's included


def study_of(
    root: Path,
    request: RetrainProvidersRequest,
    env: Env,
    runtime: Runtime,
    sent: SentCheck | None,
    started: RetrainInputs | None,
) -> Study:
    """What the settings ask for, as things are now. Writes nothing and makes no billed call."""
    scope = _scope(root, request, sent, started)
    compared, users, first_look_ids, ids = scope.compared, scope.users, _ids(scope.first_look), _ids(scope.planned)
    checkers = who_checks(compared.settings, users.configs, env, runtime)
    # With every rival dropped nothing is asked after the first look.
    to_the_end = first_look_ids if scope.dropped and not scope.rivals else ids
    first, every = (_to_ask(root, scope.run, env, compared, step, started) for step in (first_look_ids, to_the_end))
    plan_ = RetrainPlan(
        out=request.out,
        today=compared.today.name,
        rivals=scope.rivals,
        left_out=users.left_out,
        dropped=scope.dropped,
        first_look_questions=len(scope.first_look),
        questions=len(scope.planned),
        calls_first_look=first.answers,
        calls_at_most=every.answers,
        first_look_usd=first.usd,
        at_most_usd=every.usd,
        spent_usd=scope.spent.usd,
        unknown_costs=scope.spent.unknown_costs,
        max_usd=request.max_usd,
        sent=users.requests,
        differences=users.differences,
        checks=_checks(root, request, env, checkers, scope, first, every),
        odds=odds_of(len(users.rivals), compared.rule, compared.settings.tool, compared.settings.score_spread),
    )
    return Study(
        plan=plan_, compared=compared, rivals=users.rivals, run=scope.run, first_look_ids=first_look_ids, ids=ids
    )
