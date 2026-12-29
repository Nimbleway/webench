"""What ``webench router retrain providers`` checks before its first call, beside the checks of every run."""

from collections.abc import Sequence
from itertools import chain

from webench.api.layout import VENDOR_CONFIGS_FILE
from webench.api.models import Check
from webench.api.router_retrain_asked import Asked
from webench.api.router_retrain_folder import Checkers
from webench.api.router_retrain_steps import Compared
from webench.config import VendorConfig
from webench.models import Prompt, Vertical
from webench.stats import TOLERANCE
from webench.vendors.research_request import sent_as_job


def questions_check(
    questions: Sequence[Sequence[Prompt]], tool: Vertical, needed: int, asked: Sequence[VendorConfig]
) -> Check:
    """``questions`` are the suite's different ones in asking order, each as every prompt that asks it."""
    said = [f"{len(questions)} different {tool} test questions, and the rule's verdict takes {needed}"]
    if len(questions) < needed:
        said.append("add questions to the suite")
    planned = questions[:needed]
    takers = [one for one in asked if any(sent_as_job(one.vendor, prompt) for prompt in chain.from_iterable(planned))]
    if takers:
        jobs = sum(any(sent_as_job(one.vendor, prompt) for one in takers for prompt in prompts) for prompts in planned)
        said.append(
            f"{jobs} of those to ask would go to {', '.join(one.name for one in takers)} as a job, and the router "
            "sends a question: leave them out of the suite"
        )
    return Check(name="questions", ok=len(said) == 1, detail="; ".join(said))


def text_check(compared: Compared) -> Check:
    if compared.settings.tool != "search":
        return Check(name="text", ok=True, detail="the vendors write these answers themselves")
    results_as = compared.configs.answer_writer.results_as
    if results_as != "server_reply":
        detail = (
            f"the answer writer reads {results_as}, a text no assistant sees: set results_as = "
            f'"server_reply" in {VENDOR_CONFIGS_FILE}'
        )
        return Check(name="text", ok=False, detail=detail)
    return Check(name="text", ok=True, detail="the answer writer reads the server's reply, as assistants do")


def request_check(users: Asked) -> Check:
    names = [one.name for one in users.configs]
    if unknown := ", ".join(name for name in names if name not in users.stopping):
        detail = f"nobody compared the request of {unknown} with users' calls, or WebRouter can't run it"
        return Check(name="request", ok=False, detail=detail)
    if differ := [f"{name} send another {', '.join(users.stopping[name])}" for name in names if users.stopping[name]]:
        what_to_do = (
            "the installed WebRouter changed since the run was started: put that one back, or give a new --out folder"
            if users.resumed
            else "ask what they send, or add it to may_differ"
        )
        detail = f"users' calls of {' and those of '.join(differ)} than the run: {what_to_do}"
        return Check(name="request", ok=False, detail=detail)
    if not users.rivals:
        why = "; ".join(f"{name}: {reason}" for name, reason in users.left_out.items())
        return Check(name="request", ok=False, detail=f"no rival is left to ask, name another one ({why})")
    return Check(name="request", ok=True, detail="the run asks what users' calls send")


def evidence_check(checkers: Checkers) -> Check:
    left = ", ".join(checkers.left)
    said = [f"all answers to a question are checked by one of {left}" if left else "nobody is left to check an answer"]
    if checkers.compared:
        what_to_do = "" if left else ", so compare fewer"
        said.append(f"{', '.join(checkers.compared)} can't: compared in this run{what_to_do}")
    if checkers.excluded:
        what_to_do = "" if left else ", so take one out"
        said.append(f"{', '.join(checkers.excluded)} can't: named in exclude_evidence{what_to_do}")
    return Check(name="evidence", ok=bool(left), detail="; ".join(said))


def prices_check(unpriced: Sequence[str]) -> Check:
    if unpriced:
        detail = f"no price for {', '.join(unpriced)}: give a vendor config its price_usd in {VENDOR_CONFIGS_FILE}"
        return Check(name="prices", ok=False, detail=detail)
    return Check(name="prices", ok=True, detail="every call has a price")


def max_usd_check(to_ask_usd: float | None, spent_usd: float, max_usd: float, *, asking: str) -> Check:
    """``asking`` names what ``to_ask_usd`` pays for: the run, or its first look alone."""
    if to_ask_usd is None:
        return Check(name="max-usd", ok=False, detail="the cost isn't known: a call has no price")
    needed = to_ask_usd + spent_usd
    detail = f"{asking} can cost ${needed:.2f} with what is spent, and --max-usd is ${max_usd:.2f}"
    if needed > max_usd + TOLERANCE:
        return Check(name="max-usd", ok=False, detail=f"{detail}: raise it")
    return Check(name="max-usd", ok=True, detail=detail)
