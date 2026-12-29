"""``webench router compare-providers``: which provider is worth a test against the router's choice of today, and what a
table built from the winner would change, from answers already saved."""

from collections.abc import Sequence
from pathlib import Path

from webrouter_data_driven.methods import MethodRow, checked_rows

from webench.errors import NoProviderVerdict, ProvidersAlreadyRead
from webench.models import Record, Vertical
from webench.router.method_table import candidate_table, previous_table
from webench.router.modes import Tier
from webench.router.pick_grid import WholeLine, pick, whole_line, within_reach
from webench.router.provider_answers import ProviderAnswers, Setting, load_answers
from webench.router.provider_compare import RivalVerdict, compare
from webench.router.provider_rule import ProviderRule, load_provider_rule
from webench.store import atomic_write, read_json_record


class CompareProvidersRequest(Record):
    tool: Vertical
    run: Path
    rule: Path
    previous: Path | None = None  # a method table; the installed WebRouter's when unset
    candidate: Path | None = None  # a candidate folder with the new table
    today: str | None = None  # the setting to compare with; the router's own first pick when unset
    scorer_version: str | None = None


class TableReading(Record):
    """What a new table changes, and all it was read with that a later reading may change."""

    candidate_sha256: str
    time_limits_s: tuple[float, ...]
    without_key: tuple[str, ...]
    line: WholeLine


class ProviderChoice(Record):
    """``provider_choice-<today>.json``: the verdicts, and the rule, answers and tables they were read from."""

    tool: Vertical
    rule: ProviderRule
    run_hash: str
    scorer_version: str
    previous_sha256: str
    today: str
    rivals: list[RivalVerdict]
    compared: bool  # whether answers were compared, in this reading or an earlier one: the bars and rivals are fixed
    table: TableReading | None = None
    tables_before: list[TableReading] = []  # the other readings of a new table on these answers

    @property
    def passed(self) -> bool:
        """Every rival got a word, and the new table, when there is one, shows no loss above the rule's limit."""
        read = all(one.word != "NO VERDICT" for one in self.rivals)
        return read and (self.table is None or self.table.line.word in ("PASSES", "NOTHING CHANGES"))


def _runs_as_measured(setting: Setting, rows: Sequence[MethodRow]) -> bool:
    """Whether every row of that name sends the request the run asked."""
    tiers = [
        Tier(provider=row.provider, effort=row.effort, mode=row.mode) for row in rows if row.point.id == setting.name
    ]
    return all(tier == setting.tier for tier in tiers)


def todays_choice(
    answers: ProviderAnswers, rows: Sequence[MethodRow], tool: Vertical, named: str | None, *, first: str | None
) -> Setting:
    if named is None:
        if (row := pick(rows, tool, prefer=None, cap=None, limit_s=None, first=first)) is None:
            raise NoProviderVerdict(f"the method table has no {tool} row the installed WebRouter can run")
        named = row.point.id
    if (today := answers.settings.get(named)) is None:
        raise NoProviderVerdict(f"the run doesn't hold today's choice, {named}: ask it the same questions")
    if not _runs_as_measured(today, rows):
        raise NoProviderVerdict(f"{today.name}: the table's row sends another request than the run asked")
    return today


def _refuse_a_second_reading(path: Path, before: ProviderChoice, now: ProviderChoice) -> None:
    if before.compared and before.rule.word_bars(now.tool) != now.rule.word_bars(now.tool):
        raise ProvidersAlreadyRead(f"{path} was read by other bars: keep them, or ask new questions")
    read = {(one.rival, one.word, one.read_sha256) for one in now.rivals}
    for one in before.rivals:
        if one.settled and (one.rival, one.word, one.read_sha256) not in read:
            raise ProvidersAlreadyRead(
                f"{path} holds {one.word} for {one.rival}, and it stands: neither other answers, other rivals nor a "
                "provider without a key may change it. Ask more questions only of today's choice and of rivals "
                "without a word"
            )
    was, is_now = ({one.rival for one in choice.rivals if one.can_win} for choice in (before, now))
    if before.compared and (changed := sorted(was ^ is_now)):
        raise ProvidersAlreadyRead(
            f"{path} was read with other rivals than now: {', '.join(changed)}. One that joins or leaves changes the "
            "chance that somebody leads by luck: keep the rivals, or ask today's choice and all of them new questions"
        )


def compare_providers(request: CompareProvidersRequest) -> ProviderChoice:
    """Every rival's verdict, and the new table's when ``candidate`` is given, written to the run folder. No call is
    made. More answers may follow a first look, by the same bars and of the same rivals; after a verdict its answers may
    not change either."""
    tool, rule = request.tool, load_provider_rule(request.rule)
    bars = rule.bars(tool)
    answers = load_answers(request.run, tool, request.scorer_version)
    previous = previous_table(request.previous)
    old = within_reach(checked_rows(previous.rows), rule, tool)
    old_first = previous.first.get(tool)
    today = todays_choice(answers, old, tool, request.today, first=old_first)
    if not (others := [setting for name, setting in answers.settings.items() if name != today.name]):
        raise NoProviderVerdict(f"the run holds no other {tool} setting than today's choice, {today.name}")
    rivals = compare(today, others, rule, tool)
    choice = ProviderChoice(
        tool=tool,
        rule=rule,
        run_hash=answers.run_hash,
        scorer_version=answers.scorer_version,
        previous_sha256=previous.sha256,
        today=today.name,
        rivals=rivals,
        compared=any(one.size is not None for one in rivals),
    )
    if request.candidate is not None:
        candidate = candidate_table(request.candidate)
        new = within_reach(checked_rows(candidate.rows), rule, tool)
        measured = {n: one for n, one in answers.settings.items() if _runs_as_measured(one, (*old, *new))}
        table = TableReading(
            candidate_sha256=candidate.sha256,
            time_limits_s=bars.time_limits_s,
            without_key=rule.without_key,
            line=whole_line(old, new, measured, rule, tool, old_first=old_first, new_first=candidate.first.get(tool)),
        )
        choice = choice.model_copy(update={"table": table})
    path = request.run / f"provider_choice-{today.name}.json"
    if (before := read_json_record(path, ProviderChoice)) is not None:
        _refuse_a_second_reading(path, before, choice)
        tables = [*before.tables_before, *([before.table] if before.table else [])]
        kept = {
            "compared": choice.compared or before.compared,
            "tables_before": [one for one in tables if one != choice.table],
        }
        choice = choice.model_copy(update=kept)
    atomic_write(path, choice.model_dump_json(indent=2).encode() + b"\n")
    return choice
