"""The final test of one provider: what two judges' scores of the same answers say, on the questions the rule lets
decide."""

from collections.abc import Mapping

from webench.errors import NoProviderVerdict
from webench.models import Record
from webench.router.provider_answers import Setting, complete_questions
from webench.router.provider_compare import Sizes, unreadable
from webench.router.provider_rule import FinalTest, ProviderRule


class Judged(Record):
    """Both providers' answers, with the points of one judge or of both (``by_both_judges``)."""

    today: Setting
    rival: Setting


def by_both_judges(first: Setting, second: Setting) -> Setting:
    """One provider's answers, each held once with either judge's points: a question's mean is then the average of both
    judges, and a score that one of them didn't give is missing."""
    answers = {
        question: {
            f"{judge}: {prompt_id}": answer
            for judge, given in (("first", scored), ("second", second.answers[question]))
            for prompt_id, answer in given.items()
        }
        for question, scored in first.answers.items()
    }
    return first.model_copy(update={"answers": answers})


class Compared(Record):
    """The questions with every answer and both judges' scores."""

    deciding: list[str]
    apart: dict[str, list[str]]  # those of each deciding source, then the ``beside`` ones when there are any


def compared_questions(
    first: Judged, both: Judged, sources: Mapping[str, frozenset[str]], rule: ProviderRule, final: FinalTest
) -> Compared:
    """The questions the final test reads. One that is also listed in a ``beside`` source doesn't decide.

    Raises:
        NoProviderVerdict: they can't carry it, naming what is missing.
    """
    asked = both.today.answers.keys() | both.rival.answers.keys()
    named = {*final.deciding, *final.beside}
    if stray := sorted({source for question in asked for source in sources[question]} - named):
        raise NoProviderVerdict(f"the run holds questions of {', '.join(stray)}, which [final] doesn't name")
    deciding = {question for question in asked if sources[question] <= {*final.deciding}}
    if len(deciding) < final.questions:
        raise NoProviderVerdict(f"{len(deciding)} deciding questions were asked, and [final] plans {final.questions}")
    complete = complete_questions([both.today, both.rival], asked)
    questions = [question for question in complete if question in deciding]
    if why := unreadable(first.today, first.rival, deciding, questions, rule):
        raise NoProviderVerdict(f"of the deciding questions, {why}")
    apart = {source: [question for question in questions if source in sources[question]] for source in final.deciding}
    if missing := [source for source, of_source in apart.items() if not of_source]:
        raise NoProviderVerdict(
            f"no question of {', '.join(missing)}, a deciding source, has every answer and both judges' scores"
        )
    if beside := [question for question in complete if question not in deciding]:
        apart["beside"] = beside
    return Compared(deciding=questions, apart=apart)


def why_not_shown(average: Sizes, first: Sizes, second: Sizes, rule: ProviderRule, final: FinalTest) -> list[str]:
    """Each condition of the final test that failed; empty when the gain is confirmed."""
    failed = []
    if average.leads < final.lead_average:
        failed.append(
            f"the average of both judges is above 0 in {average.leads:.2%} of the redraws, and needs "
            f"{final.lead_average:.2%}"
        )
    leads = {"first": first.leads, "second": second.leads}
    sees = [judge for judge, share in leads.items() if share >= final.lead_each]
    short = [f"the {judge} judge's is above 0 in {share:.2%}" for judge, share in leads.items() if judge not in sees]
    if short:
        who = f"only the {sees[0]} judge" if sees else "neither judge"
        failed.append(
            f"{who} sees the gain: {' and '.join(short)} of the redraws, and each needs {final.lead_each:.2%}"
        )
    could_add = {"cost": average.answer_cost.ci95[1], "time": average.answer_time.ci95[1]}
    failed += [
        f"it could add {percent:.2f}% to an answer's {what}, and the rule allows {rule.may_add_pct:g}%"
        for what, percent in could_add.items()
        if percent > rule.may_add_pct
    ]
    return failed
