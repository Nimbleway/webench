"""``webench router compare-providers --final``: whether two judges both see one rival ahead of today's choice, on
questions from sources the rule named before the run."""

from pathlib import Path
from typing import Literal

from webrouter_data_driven.methods import checked_rows

from webench.api.router_compare_providers import ProviderChoice, todays_choice
from webench.errors import NoProviderVerdict, ProvidersAlreadyRead
from webench.models import Record, Vertical
from webench.router.method_table import previous_table
from webench.router.pick_grid import within_reach
from webench.router.provider_answers import ProviderAnswers, load_answers, points_of
from webench.router.provider_compare import out_of_reach, read_sha256, sizes
from webench.router.provider_final import Judged, by_both_judges, compared_questions, why_not_shown
from webench.router.provider_rule import FinalTest, ProviderRule, load_provider_rule
from webench.stats import PairedDiff, paired_bootstrap
from webench.store import RunFolder, atomic_write, read_json_record

READ_FROM = {"tool", "rule", "run_hash", "read_sha256", "first_scorer_version", "second_scorer_version"}
"""What a second reading has to share with the recorded one; ``read_sha256`` covers both providers' names."""


class ProviderFinalRequest(Record):
    tool: Vertical
    run: Path
    rule: Path  # with a [final] table
    previous: Path | None = None  # a method table; the installed WebRouter's when unset
    today: str | None = None  # the setting to compare with; the router's own first pick when unset
    scorer_version: str | None = None  # the first judge's; the rule names the second's


class Lead(Record):
    """The rival's points less those of today's choice."""

    change: PairedDiff
    leads: float  # the share of redraws in which it is above 0


class GroupChange(Record):
    """One source, or all the ``beside`` ones together. It never decides."""

    name: str  # the source; "beside" for those together
    questions: int
    first_judge: PairedDiff
    second_judge: PairedDiff


class ProviderFinal(Record):
    """``provider_final.json``, read once."""

    schema_version: Literal[1] = 1
    tool: Vertical
    rule: ProviderRule
    run_hash: str
    read_sha256: str  # of the answers and scores it was read from
    first_scorer_version: str
    second_scorer_version: str
    today: str
    rival: str
    result: Literal["confirmed", "not shown"]
    why: str
    questions: int  # the deciding ones that were compared
    average: Lead  # of both judges, question by question
    first_judge: Lead
    second_judge: Lead
    answer_cost: PairedDiff  # added to a whole answer, in percent
    answer_time: PairedDiff
    groups: tuple[GroupChange, ...]


def _second_judges(request: ProviderFinalRequest, first: ProviderAnswers, final: FinalTest) -> ProviderAnswers:
    """The answers of ``first`` with the second judge's points; NoProviderVerdict when there is no second judge."""
    if final.second_judge.partition("+")[0] == first.scorer_version.partition("+")[0]:
        raise NoProviderVerdict(
            f"[final] names {final.second_judge} as the second judge, and it is the same judge as the first one, "
            f"{first.scorer_version}: what follows a + says only which evidence vendors were left out"
        )
    if final.second_judge not in RunFolder(request.run).scorer_versions():
        raise NoProviderVerdict(f"{request.run} has no scores by the second judge, {final.second_judge}")
    return load_answers(request.run, request.tool, final.second_judge)


def _todays_choice_and_rival(request: ProviderFinalRequest, answers: ProviderAnswers, rule: ProviderRule) -> Judged:
    previous = previous_table(request.previous)
    rows = within_reach(checked_rows(previous.rows), rule, request.tool)
    today = todays_choice(answers, rows, request.tool, request.today, first=previous.first.get(request.tool))
    rivals = [setting for name, setting in answers.settings.items() if name != today.name]
    if len(rivals) != 1:
        held = ", ".join(rival.name for rival in rivals) or "none"
        raise NoProviderVerdict(f"the final test needs one rival of today's choice, {today.name}; the run holds {held}")
    if why := out_of_reach(rivals[0], rule):
        raise NoProviderVerdict(f"users can't get {rivals[0].name}: {why}")
    return Judged(today=today, rival=rivals[0])


def _read_once(run: Path, now: ProviderFinal) -> ProviderFinal:
    """The recorded result when there is one, else ``now``, recorded; ProvidersAlreadyRead when that one was read from
    anything else, or when there is none and a reading without ``--final`` compared the tool's answers before."""
    path = run / "provider_final.json"
    if (before := read_json_record(path, ProviderFinal)) is None:
        for plain in sorted(run.glob("provider_choice-*.json")):
            choice = read_json_record(plain, ProviderChoice)
            if choice is not None and choice.tool == now.tool and choice.compared:
                raise ProvidersAlreadyRead(
                    f"{plain} compared these answers already, and the final test needs questions nobody has read: ask "
                    "new ones"
                )
        atomic_write(path, now.model_dump_json(indent=2).encode() + b"\n")
        return now
    if before.model_dump(include=READ_FROM) != now.model_dump(include=READ_FROM):
        raise ProvidersAlreadyRead(
            f"{path} was read by another rule, or from other answers or scores, and it stands: ask new questions"
        )
    return before


def read_provider_final(request: ProviderFinalRequest) -> ProviderFinal:
    """Reads the final test and writes it to the run folder. No call is made.

    Raises:
        NoProviderVerdict: the run can't carry it, naming what is missing. Nothing is written.
        ProvidersAlreadyRead: it was read before with another rule, other answers or other scores, or the answers were
            compared without ``--final`` first.
    """
    rule = load_provider_rule(request.rule)
    if (final := rule.final) is None:
        raise NoProviderVerdict(f"{request.rule} has no [final] table: write it before the run")
    answers = load_answers(request.run, request.tool, request.scorer_version)
    again = _second_judges(request, answers, final)
    first = _todays_choice_and_rival(request, answers, rule)
    second = Judged(today=again.settings[first.today.name], rival=again.settings[first.rival.name])
    both = Judged(today=by_both_judges(first.today, second.today), rival=by_both_judges(first.rival, second.rival))
    compared = compared_questions(first, both, answers.sources, rule, final)
    size, size_by_first, size_by_second = (
        sizes(judged.today, judged.rival, compared.deciding, rule.bars(request.tool), rule)
        for judged in (both, first, second)
    )
    failed = why_not_shown(size, size_by_first, size_by_second, rule, final)

    def change(judged: Judged, questions: list[str]) -> PairedDiff:
        new, old = points_of(judged.rival, questions), points_of(judged.today, questions)
        return paired_bootstrap(new, old, resamples=rule.resamples)

    result = ProviderFinal(
        tool=request.tool,
        rule=rule,
        run_hash=answers.run_hash,
        read_sha256=read_sha256(first.today, first.rival, second.today, second.rival),
        first_scorer_version=answers.scorer_version,
        second_scorer_version=again.scorer_version,
        today=first.today.name,
        rival=first.rival.name,
        result="not shown" if failed else "confirmed",
        why="; ".join(failed) or "both judges see the gain, within the cost and time the rule allows",
        questions=len(compared.deciding),
        average=Lead(change=size.change, leads=size.leads),
        first_judge=Lead(change=size_by_first.change, leads=size_by_first.leads),
        second_judge=Lead(change=size_by_second.change, leads=size_by_second.leads),
        answer_cost=size.answer_cost,
        answer_time=size.answer_time,
        groups=tuple(
            GroupChange(
                name=name,
                questions=len(questions),
                first_judge=change(first, questions),
                second_judge=change(second, questions),
            )
            for name, questions in compared.apart.items()
        ),
    )
    return _read_once(request.run, result)


def exit_code_for_final(final: ProviderFinal) -> int:
    """0 for ``confirmed``, 1 for ``not shown``."""
    return 0 if final.result == "confirmed" else 1
