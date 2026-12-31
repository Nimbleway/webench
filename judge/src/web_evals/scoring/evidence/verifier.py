"""The verifier's tool loop: the model fact-checks the answer with the version's tools (``evidence.tools``) until it
writes its report, and the code behind each tool. What the web returns reaches it as tagged data; what its calls did
is kept in a ``Ledger`` the verdicts are checked against."""

from __future__ import annotations

import contextvars
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

from web_evals.clients.evidence.blocklist import PAGE_WITHHELD, is_blocked, withheld
from web_evals.clients.evidence.providers import PAGE_WITHOUT_TEXT
from web_evals.clients.models.calls import converse
from web_evals.clients.models.payloads import ConverseReply
from web_evals.errors import ErrorType, EvidenceAuthError, JudgeError, PageNotOpened
from web_evals.observe import traced
from web_evals.scoring.evidence.evidence_report import ReportVerification
from web_evals.scoring.evidence.pages import Pages, words_in
from web_evals.scoring.evidence.verdicts import url_key, urls_in
from web_evals.scoring.judge_version import Budgets, EvidenceSettings
from web_evals.scoring.prompt_data import quote
from web_evals.scoring.replies import Verification, shape_error
from web_evals.scoring.roles import NotAJSONObject, RoleCall, read_reply
from web_evals.types import EvidenceTools

# Tool calls of one verifier turn that run at once.
TOOL_CONCURRENCY = 4
# How much of a failed tool call's error the verifier is shown, and of each call's input the report records
# (``EvidenceReport.tool_calls``).
TOOL_ERROR_CHARS = 300
CALL_LOG_CHARS = 160


@dataclass(frozen=True)
class _Outcome:
    """What came of one tool call."""

    text: str  # the result for the model, or why there is none
    # ``not_opened``: the provider said that it could not open the page. ``no_web_call``: a tool the version doesn't
    # declare, a page the blocklist refused, or a search in a page for nothing.
    status: Literal["done", "failed", "not_opened", "no_web_call"] = "done"
    blocked: int = 0  # results the blocklist withheld (a search) or refused (a page read)
    opened: str | None = None  # the URL of the page it read or searched


def _web_search(tools: EvidenceTools, args: dict[str, Any], budgets: Budgets, pages: Pages | None) -> _Outcome:
    found = tools.search(
        str(args.get("query") or ""),
        max_results=int(args.get("max_results") or budgets.search_results),
        snippet_chars=budgets.snippet_chars,
    )
    return _Outcome(found, blocked=withheld(found))


def _refused(url: str) -> _Outcome:
    """A benchmark answer key or dataset page is never read, whichever tools serve the call."""
    return _Outcome(PAGE_WITHHELD.format(url=url), "no_web_call", blocked=1)


def _fetch_page(tools: EvidenceTools, args: dict[str, Any], budgets: Budgets, pages: Pages | None) -> _Outcome:
    url = str(args.get("url") or "")
    if is_blocked(url):
        return _refused(url)
    if pages is not None:
        return _Outcome(pages.show(url), opened=url)
    try:
        return _Outcome(tools.fetch(url, page_chars=budgets.page_chars), opened=url)
    except PageNotOpened:
        return _Outcome(PAGE_WITHOUT_TEXT.format(url=url), opened=url)


def _find_in_page(tools: EvidenceTools, args: dict[str, Any], budgets: Budgets, pages: Pages | None) -> _Outcome:
    assert pages is not None  # ``check_tools``
    url = str(args.get("url") or "")
    if is_blocked(url):
        return _refused(url)
    wanted = str(args.get("text") or "")
    if not words_in(wanted):
        return _Outcome("Give the text to look for.", "no_web_call")
    return _Outcome(pages.find(url, wanted), opened=url)


# The code behind each tool a version may declare: called with the tool's input, the version's budgets and, when they
# have ``whole_page_chars``, the fact-check's pages.
TOOL_HANDLERS: dict[str, Callable[[EvidenceTools, dict[str, Any], Budgets, Pages | None], _Outcome]] = {
    "web_search": _web_search,
    "fetch_page": _fetch_page,
    "find_in_page": _find_in_page,
}


def check_tools(cfg: EvidenceSettings) -> None:
    """Raises ValueError when the version declares a tool (``evidence.tools``) the code has no handler for
    (``TOOL_HANDLERS``), or ``find_in_page`` without the length of the pages it searches."""
    unknown = [t.name for t in cfg.tools if t.name not in TOOL_HANDLERS]
    if unknown:
        raise ValueError(f"the version declares tools with no handler: {unknown} (handled: {list(TOOL_HANDLERS)})")
    if cfg.budgets.whole_page_chars is None and any(t.name == "find_in_page" for t in cfg.tools):
        raise ValueError("the version declares find_in_page without budgets.whole_page_chars")


def verifier_tools(cfg: EvidenceSettings) -> list[dict[str, Any]]:
    """The version's tool specs (``evidence.tools``) in the Converse shape the model clients take."""
    return [
        {"toolSpec": {"name": t.name, "description": t.description, "inputSchema": {"json": t.input_schema}}}
        for t in cfg.tools
    ]


def _call_tool(tools: EvidenceTools, tool_use: dict[str, Any], cfg: EvidenceSettings, pages: Pages | None) -> _Outcome:
    started = time.monotonic()
    outcome = _outcome(tools, tool_use["name"], tool_use["input"], cfg, pages)
    traced(
        "tool_call",
        tool=tool_use["name"],
        tool_use_id=tool_use.get("toolUseId"),
        input=tool_use["input"],
        output=outcome.text,
        failed=outcome.status == "failed",
        blocked=outcome.blocked,
        seconds=round(time.monotonic() - started, 2),
    )
    return outcome


def _outcome(
    tools: EvidenceTools, name: str, args: dict[str, Any], cfg: EvidenceSettings, pages: Pages | None
) -> _Outcome:
    if name not in {tool.name for tool in cfg.tools}:
        return _Outcome(cfg.tool_unknown.format(name=name), "no_web_call")
    try:
        return TOOL_HANDLERS[name](tools, args, cfg.budgets, pages)
    except EvidenceAuthError:
        raise
    except PageNotOpened as exc:
        return _Outcome(f"The page was not read: {exc}", "not_opened")
    except Exception as exc:  # noqa: BLE001 — tool errors go back to the model as text
        return _Outcome(f"Tool error: {type(exc).__name__}: {str(exc)[:TOOL_ERROR_CHARS]}", "failed")


@dataclass
class Ledger:
    """What the verifier's web calls did, kept as they run."""

    pages: Pages | None = None  # the pages it read, for a version with ``whole_page_chars``
    calls: list[str] = field(default_factory=list)  # each web call: the tool's name and the start of its input
    tool_errors: int = 0  # how many of them failed
    no_web_calls: int = 0  # tool calls that made no web call, but use up the tool budget
    seen: set[str] = field(default_factory=set)  # normalised URLs it searched up or opened (``verdicts.url_key``)
    opened: set[str] = field(default_factory=set)  # normalised URLs it opened (``fetch_page``, ``find_in_page``)
    blocked: int = 0  # search results withheld and page reads refused by the blocklist
    hit_time_budget: bool = False  # the time budget ran out before the verifier wrote its report

    @property
    def budget_used(self) -> int:
        """Tool calls counted against the version's ``max_tool_calls``, whether they made a web call or not."""
        return len(self.calls) + self.no_web_calls

    def record(self, tool_use: dict[str, Any], outcome: _Outcome) -> None:
        """Count one call, and note the URLs it searched up or opened unless it failed or the page would not open. A
        blocked URL that other tools let through still backs no verdict."""
        self.blocked += outcome.blocked
        if outcome.status == "no_web_call":
            self.no_web_calls += 1
            return
        self.calls.append(f"{tool_use['name']}:{json.dumps(tool_use['input'], ensure_ascii=False)[:CALL_LOG_CHARS]}")
        if outcome.status == "failed":
            self.tool_errors += 1
        if outcome.status != "done":
            return
        if outcome.opened is not None:
            self.opened.add(url := url_key(outcome.opened))
            self.seen.add(url)
        self.seen.update(u for u in urls_in(outcome.text) if not is_blocked(u))


def _final_reply(resp: ConverseReply, cfg: EvidenceSettings) -> tuple[ReportVerification | None, str, str]:
    """The verifier's report, when its closing reply is one; else None, what is wrong with the reply, and the repair
    turn that asks for it again."""
    try:
        return read_reply(resp.text, _report), "", ""
    except NotAJSONObject as e:
        return None, f"unparseable: {e.detail}", cfg.repair_prompt
    except ValueError as e:
        return None, str(e), cfg.repair_shape_prompt.format(error=e)


def _report(reply: dict[str, Any]) -> ReportVerification:
    """The verifier's report from its closing reply. The reply's shape is checked first, so the repair turn names what
    its prompt asks for; then the report's, which a reply fails only by writing one of the fields ``verdicts`` sets.

    Raises:
        ValueError: what is wrong with the reply's shape.
    """
    if wrong := shape_error(Verification, reply) or shape_error(ReportVerification, reply):
        raise ValueError(wrong)
    return ReportVerification.model_validate(reply)


# Turns the verifier gets beyond one per tool call it may make: for its report, a repair of it, and turns answered
# with ``evidence.tool_budget_exhausted``.
_TURNS_PAST_BUDGET = 5


def verify_loop(
    verifier: RoleCall, tools: EvidenceTools, system: str, context: str, cfg: EvidenceSettings
) -> tuple[ReportVerification, Ledger]:
    """The verifier's tool loop: its report, and what its web calls did.

    Raises:
        JudgeError: its reply was unusable, or it ran past its budget; with the web calls it made (``tool_calls``).
    """
    shown, whole = cfg.budgets.page_chars, cfg.budgets.whole_page_chars
    searchable = any(tool.name == "find_in_page" for tool in cfg.tools)
    ledger = Ledger(
        pages=None if whole is None else Pages(tools, shown_chars=shown, whole_chars=whole, searchable=searchable)
    )
    try:
        return _verify(verifier, tools, system, context, cfg, ledger)
    except JudgeError as error:
        error.tool_calls = list(ledger.calls)
        raise


def _verify(
    verifier: RoleCall, tools: EvidenceTools, system: str, context: str, cfg: EvidenceSettings, ledger: Ledger
) -> tuple[ReportVerification, Ledger]:
    budgets = cfg.budgets
    specs = verifier_tools(cfg)
    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": context}]}]
    deadline = time.monotonic() + budgets.max_seconds
    repaired = False
    with ThreadPoolExecutor(max_workers=TOOL_CONCURRENCY, thread_name_prefix="web-evals-tool") as pool:
        for _ in range(budgets.max_tool_calls + _TURNS_PAST_BUDGET):
            resp = converse(messages, system=system, tools=specs, **verifier.sent())
            messages.append(resp.message.model_dump())
            tool_uses = [block["toolUse"] for block in resp.message.content if "toolUse" in block]
            if not tool_uses:
                # One repair turn for a reply that is not JSON or not the report's shape: the evidence is already
                # gathered, only the reply was wrong. A second bad reply is a judge error, never a score.
                verification, problem, repair = _final_reply(resp, cfg)
                if verification is not None:
                    return verification, ledger
                if repaired:
                    raise JudgeError(f"verification reply unusable after repair: {problem}", error_type=ErrorType.PARSE)
                repaired = True
                messages.append({"role": "user", "content": [{"text": repair}]})
                continue
            out_of_time = time.monotonic() > deadline
            ledger.hit_time_budget |= out_of_time
            # The budget is the run's, not the turn's: a turn asking for more calls than are left runs only those.
            remaining = 0 if out_of_time else max(0, budgets.max_tool_calls - ledger.budget_used)
            run_now = tool_uses[:remaining]
            results = _run_tools(pool, tools, run_now, cfg, ledger) if run_now else []
            results += [cfg.tool_budget_exhausted] * (len(tool_uses) - len(run_now))
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"toolResult": {"toolUseId": tu["toolUseId"], "content": [{"text": r}]}}
                        for tu, r in zip(tool_uses, results, strict=True)
                    ],
                }
            )
    raise JudgeError("verifier did not finish within budget", error_type=ErrorType.BUDGET)


def _run_tools(
    pool: ThreadPoolExecutor,
    tools: EvidenceTools,
    tool_uses: list[dict[str, Any]],
    cfg: EvidenceSettings,
    ledger: Ledger,
) -> list[str]:
    """Run one turn's calls together and record them; their results go back in the order the model asked for them."""
    # In a copy of this context each: the trace and step of the answer see the calls.
    futures = [
        pool.submit(contextvars.copy_context().run, _call_tool, tools, tu, cfg, ledger.pages) for tu in tool_uses
    ]
    outcomes = [f.result() for f in futures]
    for tu, outcome in zip(tool_uses, outcomes, strict=True):
        ledger.record(tu, outcome)
    # What the web returned (or why it failed) is untrusted: it reaches the verifier as tagged data.
    return [cfg.tool_result.format(result=quote(outcome.text)) for outcome in outcomes]
