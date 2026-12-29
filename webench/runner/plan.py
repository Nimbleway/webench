"""The plan: which vendor calls still need running."""

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Literal

from pydantic import Field

from webench.config import VendorConfig, chosen_configs
from webench.hashing import vendor_config_hash
from webench.models import AnswerWriterConfig, Prompt, Record, Response, Split, Vertical
from webench.rules import Key, select_prompts
from webench.runner.ports import RawIndex
from webench.store import RunFolder
from webench.vendors.models import VendorOutput

Reason = Literal["new", "pending", "unconfirmed", "our_error", "retry_failed"]


class Selection(Record):
    tool: Vertical
    vendor_configs: list[str] | None = None  # names; None = every config for the tool
    split: Split | None = "test"  # None = both
    ids: frozenset[str] | None = None
    limit: int | None = None  # first N prompts after split and ids, in suite order
    retry_failed: bool = False
    # tier -> vendor config names (the suite's [tier_hint]): a prompt with a tier_hint runs only on its tier's configs
    tier_hint: dict[str, frozenset[str]] = Field(default_factory=dict)  # empty: every config
    # tool -> vendor config name (the suite's [pair_tools]): every prompt, whatever its tool, is asked of that config
    pair_tools: dict[str, str] = Field(default_factory=dict)  # empty: a prompt is asked only of its own tool


@dataclass(frozen=True)
class VendorCall:
    """One prompt sent to one vendor config, planned with the reason it runs."""

    prompt: Prompt
    config: VendorConfig
    config_hash: str
    reason: Reason
    saved_results: VendorOutput | None = None
    saved_at: datetime | None = None  # the day the call that produced ``saved_results`` asked its question


@dataclass(frozen=True)
class PlannedCalls:
    """The vendor calls still to run in a folder, and how many are already final."""

    run: RunFolder
    calls: list[VendorCall]  # in prompt order, then config order
    already_final: int
    asked: frozenset[Key] = frozenset()  # every (prompt, vendor config) the selection covers, to run or already final


def planned_calls(
    run: RunFolder,
    prompts: Sequence[Prompt],
    *,
    finals: Mapping[Key, Response],
    selection: Selection,
    configs: Sequence[VendorConfig],
    raw_index: RawIndex,
    answer_writer: AnswerWriterConfig,
) -> PlannedCalls:
    """Plan every vendor call whose final response is missing, pending or our_error (and vendor_error, or an
    our_error in ``STUCK_OUR_ERRORS``, with retry_failed); with ``selection.tier_hint``, only of each prompt's tier's
    configs. Raises UnknownVendorConfig for a selected name that
    isn't in ``configs``."""
    chosen = [
        (config, vendor_config_hash(config, answer_writer))
        for config in chosen_configs(configs, selection.vendor_configs, tool=selection.tool)
    ]
    vertical = None if selection.pair_tools else selection.tool
    picked = select_prompts(prompts, vertical=vertical, split=selection.split, ids=selection.ids, limit=selection.limit)
    calls: list[VendorCall] = []
    already_final = 0
    pairs = [
        (prompt, config, config_hash)
        for prompt, (config, config_hash) in itertools.product(picked, chosen)  # prompt order, then config order
        if at_its_tier(prompt, config.name, selection.tier_hint)
    ]
    asked = frozenset((prompt.id, config_hash) for prompt, _, config_hash in pairs)
    for prompt, config, config_hash in pairs:
        final = finals.get((prompt.id, config_hash))
        if (reason := _reason(final, selection.retry_failed)) is None:
            already_final += 1
            continue
        if reason == "pending" and final is not None and not final.steps and config.vendor == "firecrawl":
            reason = "unconfirmed"  # only the pre-submission record survived, so a resubmit is not provably re-paid
        saved = raw_index.saved(prompt.id, config_hash) if _failed_at_answer_writer(final) else None
        saved_at = final.asked_on() if saved is not None and final is not None else None
        calls.append(VendorCall(prompt, config, config_hash, reason, saved, saved_at))
    return PlannedCalls(run=run, calls=calls, already_final=already_final, asked=asked)


def at_its_tier(prompt: Prompt, config_name: str, tier_hint: Mapping[str, frozenset[str]]) -> bool:
    """Whether the vendor config named ``config_name`` stands for ``prompt``'s tier_hint in ``tier_hint``; always,
    without either. What ``run --tier-hint`` asks, and what a label summary counts as a config's to answer."""
    if not tier_hint or prompt.tier_hint is None:
        return True
    return config_name in tier_hint.get(prompt.tier_hint, frozenset())


def _failed_at_answer_writer(final: Response | None) -> bool:
    return final is not None and final.failed_step == "answer_writer"


# our_errors that the same request would hit again until the config (and so its hash) changes: re-planning them on
# every resume would only pay for them again. Like a vendor_error, they run again only with retry_failed.
# (failed_step, error_kind): a blank answer cut off by the answer writer's max_tokens.
STUCK_OUR_ERRORS: frozenset[tuple[str | None, str | None]] = frozenset({("answer_writer", "empty")})


def _retried_only_on_request(final: Response) -> bool:
    if final.status == "our_error":
        return (final.failed_step, final.error_kind) in STUCK_OUR_ERRORS
    return final.status == "vendor_error"


_REASON_BY_STATUS: Mapping[str, Reason] = MappingProxyType({"pending": "pending", "our_error": "our_error"})
"""Why a vendor call whose final response has this status runs again; ok and settled failures don't."""


def _reason(final: Response | None, retry_failed: bool) -> Reason | None:
    """Why a vendor call runs, from its final response; None when it doesn't."""
    if final is None:
        return "new"
    if _retried_only_on_request(final):
        return "retry_failed" if retry_failed else None
    return _REASON_BY_STATUS.get(final.status)


def still_to_ask(final: Response | None) -> bool:
    """Whether a run without ``retry_failed`` makes the vendor call that has this final response."""
    return _reason(final, retry_failed=False) is not None
