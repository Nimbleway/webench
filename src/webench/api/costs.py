"""``webench costs reconcile``: a run's estimated costs replaced with measured ones, where the vendor can tell later.

Each measured response is appended to ``responses.jsonl`` under its own response id, so it becomes the final one
(``rules.final_responses``) and the line it replaces stays in the file. Its text, status and ids are unchanged, so
its verdicts still count. Holds the run's lock on ``responses.jsonl``: never while ``webench run`` writes there.
"""

import asyncio
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import computed_field

from webench.api.runtime import Runtime
from webench.models import Record, Response
from webench.rules import final_responses
from webench.store import RUN_OWNER, FileLock, RunFolder, append_jsonl, read_jsonl, read_manifest
from webench.vendors.keys import require_keys
from webench.vendors.ports import HttpClient
from webench.vendors.reconcile import FIRECRAWL_AGENT, RULE_KEYS, RULES, Context, Measured, is_due, reconciled


class ReconciledConfig(Record):
    """One vendor config with a rule: how many of its due responses were measured now, and how many weren't."""

    vendor_config: str
    reconciled: int
    unmeasured: int
    note: str | None = None
    rejected: bool = False


class ReconcileOutcome(Record):
    run_dir: Path
    notices: tuple[str, ...] = ()
    rejected_total: str | None = None
    rows: list[ReconciledConfig]
    no_rule: dict[str, int] = {}  # vendor configs with estimated or unknown costs and no rule -> how many

    @computed_field  # type: ignore[prop-decorator]
    @property
    def exit_code(self) -> int:
        """Return 1 for an outstanding measurement or a rejected correction."""
        return 1 if self.rejected_total or any(row.unmeasured or row.rejected for row in self.rows) else 0


def reconcile_costs(
    run_dir: Path,
    env: Mapping[str, str],
    *,
    firecrawl_credits_used: float | None = None,
    http: HttpClient | None = None,
) -> ReconcileOutcome:
    """Measure what can be measured of the run's estimated or unknown costs; MissingKeys before any call when a
    rule's key isn't set. ``http``: tests pass a fake; else an httpx client."""
    return asyncio.run(_reconcile(RunFolder(run_dir), env, firecrawl_credits_used, http))


async def _reconcile(
    folder: RunFolder, env: Mapping[str, str], firecrawl_credits_used: float | None, http: HttpClient | None
) -> ReconcileOutcome:
    with FileLock(folder.responses, owner=RUN_OWNER, clock=Runtime().clock):
        # Read under the lock: a resume that added a vendor config has finished, and its responses are seen.
        manifest = read_manifest(folder)
        configs = manifest.vendor_configs
        kind = {config_hash: (entry.vendor, entry.tool) for config_hash, entry in configs.items()}
        history = [
            response for response in read_jsonl(folder.responses, Response) if response.vendor_config_hash in kind
        ]
        due = [
            response
            for response in final_responses(history).values()
            if is_due(
                response,
                reallocate=firecrawl_credits_used is not None and kind[response.vendor_config_hash] == FIRECRAWL_AGENT,
            )
        ]
        ruled = [response for response in due if kind[response.vendor_config_hash] in RULES]
        no_rule = Counter(response.vendor_config for response in due if kind[response.vendor_config_hash] not in RULES)
        context = Context(http, env, kind, firecrawl_credits_used, manifest.firecrawl_submissions_logged)
        measured = await _measured(ruled, history, context)
        updated: set[str] = set()
        for response in ruled:
            if (cost := measured.costs.get(response.response_id)) is not None:
                replacement = reconciled(response, cost)
                if replacement != response:
                    append_jsonl(folder.responses, replacement)
                    updated.add(response.response_id)
    rows = [
        ReconciledConfig(
            vendor_config=name,
            reconciled=sum(response.response_id in updated for response in its),
            unmeasured=sum(is_due(response) and response.response_id not in measured.costs for response in its),
            note=_note(its, measured.unmeasured),
            rejected=any(response.response_id in measured.unmeasured and not is_due(response) for response in its),
        )
        for name, its in _by_config(ruled).items()
    ]
    return ReconcileOutcome(
        run_dir=folder.root,
        rows=rows,
        no_rule=dict(no_rule),
        notices=measured.notices,
        rejected_total=measured.rejected_total,
    )


async def _measured(ruled: Sequence[Response], history: Sequence[Response], context: Context) -> Measured:
    """What each rule measured of ``ruled``, one rule after another; MissingKeys before any call. No client is
    opened when there are no rules to run."""
    kind = context.config_kinds
    rule_kinds = {kind[response.vendor_config_hash] for response in ruled}
    if context.firecrawl_credits_used is not None:
        rule_kinds.add(FIRECRAWL_AGENT)
    require_keys(sorted({RULE_KEYS[found] for found in rule_kinds if found in RULE_KEYS}), context.env)
    if not rule_kinds:
        return Measured()
    costs: dict[str, float] = {}
    unmeasured: dict[str, str] = {}
    notices: list[str] = []
    rejected_total = None
    for vendor, tool in sorted(rule_kinds):
        its = [response for response in ruled if kind[response.vendor_config_hash] == (vendor, tool)]
        run = [response for response in history if kind[response.vendor_config_hash][0] == vendor]
        result = await RULES[vendor, tool](its, run, context)
        if result.rejected_total is not None:
            rejected_total = result.rejected_total
            if not its:
                notices.append(result.rejected_total)
        notices.extend(result.notices)
        costs |= result.costs
        unmeasured |= result.unmeasured
    return Measured(costs, unmeasured, tuple(notices), rejected_total)


def _note(responses: Sequence[Response], why: Mapping[str, str]) -> str | None:
    """Why a vendor config's unmeasured responses weren't measured, each reason with its count; None when all were."""
    reasons = Counter(why[response.response_id] for response in responses if response.response_id in why)
    return "; ".join(f"{reason}: {count}" for reason, count in sorted(reasons.items())) or None


def _by_config(responses: Sequence[Response]) -> dict[str, list[Response]]:
    """The responses of each vendor config, by name."""
    grouped: dict[str, list[Response]] = {}
    for response in sorted(responses, key=lambda response: response.vendor_config):
        grouped.setdefault(response.vendor_config, []).append(response)
    return grouped
