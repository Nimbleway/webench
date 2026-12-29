"""summary.md, written after every run. Its numbers are ``metrics``', the board's own."""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence

from webench import llm
from webench.metrics import Latency, VendorConfigResult, vendor_config_result
from webench.models import Prompt, Response, RunManifest, Split, Vertical, uses_answer_writer
from webench.report.tiers import TIERS_NOTE
from webench.rules import Key, final_responses, select_prompts
from webench.runner.plan import at_its_tier
from webench.runner.run import RunTally
from webench.stats import Interval
from webench.store import RunFolder, atomic_write, folder_name, read_jsonl, read_manifest

HEADER = "| vendor config | answered | vendor error | our error | pending | success | latency p50 | cost/query |"
ANSWER_WRITER_HEADER = " writer p50 | writer cost/query |"
NONE = "—"
SPEND_SOURCES = ("reported", "reconciled", "estimated")  # the spend line's order; reconciled only when there is some


def _money(usd: float | None) -> str:
    return NONE if usd is None else f"${usd:,.4f}"


def _seconds(latency: Latency | None) -> str:
    return NONE if latency is None else f"{latency.p50_s:.1f}s"


def _share(interval: Interval | None) -> str:
    return NONE if interval is None else f"{interval.mean:.0%}"


def _row(result: VendorConfigResult, pending: int, with_answer_writer: bool) -> str:
    cells = [
        result.vendor_config,
        str(result.n_answered),
        str(result.n_vendor_error),
        str(result.n_our_error),
        str(pending),
        _share(result.success_rate),
        _seconds(result.latency),
        _money(result.cost_per_query_usd),
    ]
    if with_answer_writer:
        cells += [_seconds(result.answer_writer_latency), _money(result.answer_writer_cost_per_query_usd)]
    return "| " + " | ".join(cells) + " |"


def _results(
    manifest: RunManifest, prompts: Sequence[Prompt], finals: Mapping[Key, Response], split: Split
) -> dict[Vertical, list[VendorConfigResult]]:
    """Per tool, the metrics of every vendor config with a final response in ``finals``, by name."""
    answered_hashes = {config_hash for _, config_hash in finals}
    by_tool: dict[Vertical, list[VendorConfigResult]] = {}
    for config_hash, entry in manifest.vendor_configs.items():
        if config_hash in answered_hashes:
            by_tool.setdefault(entry.tool, []).append(
                vendor_config_result(prompts, finals, verdicts={}, vendor_config_hash=config_hash, split=split)
            )
    return {tool: sorted(results, key=lambda result: result.vendor_config) for tool, results in sorted(by_tool.items())}


def _table(
    tool: Vertical, results: list[VendorConfigResult], pending: Mapping[str, int], tiers: Mapping[str, int] | None
) -> list[str]:
    """The tool's table; with ``tiers`` (config hash -> the board's tier), one table per tier, unscored last. A tool
    with no tiered config keeps its one table: there is nothing to group."""
    with_answer_writer = uses_answer_writer(tool) or any(result.answer_writer_latency for result in results)
    header = HEADER + (ANSWER_WRITER_HEADER if with_answer_writer else "")

    def rows(group: Iterable[VendorConfigResult]) -> list[str]:
        lines = [_row(result, pending[result.vendor_config_hash], with_answer_writer) for result in group]
        return [header, "|" + "---|" * (header.count("|") - 1), *lines, ""]

    if tiers is None or not any(result.vendor_config_hash in tiers for result in results):
        return [f"### {tool}", "", *rows(results)]
    by_tier: dict[int | None, list[VendorConfigResult]] = {}
    for result in results:
        by_tier.setdefault(tiers.get(result.vendor_config_hash), []).append(result)
    lines = [f"### {tool}", "", TIERS_NOTE, ""]
    for tier in sorted(by_tier, key=lambda tier: (tier is None, tier or 0)):
        lines += ["#### Not scored" if tier is None else f"#### Tier {tier}", "", *rows(by_tier[tier])]
    return lines


def _spend(manifest: RunManifest, responses: Sequence[Response]) -> list[str]:
    """Every step's cost, by vendor and answer writer, with reported and estimated totals apart."""
    vendor_of = {config_hash: entry.vendor for config_hash, entry in manifest.vendor_configs.items()}
    totals: dict[tuple[str, str], float] = {}
    for response in responses:
        vendor = vendor_of.get(response.vendor_config_hash, response.vendor_config)
        for step, usd in ((step, usd) for step in response.steps if (usd := step.cost_usd) is not None):
            payer = "answer writer" if step.kind == "answer_writer" else vendor
            key = (payer, step.cost_source or "estimated")
            totals[key] = totals.get(key, 0.0) + usd
    if not totals:
        return ["- Spend: none recorded"]
    by_source = {source: sum(usd for (_, its), usd in totals.items() if its == source) for source in SPEND_SOURCES}
    shown = [f"{_money(by_source[source])} {source}" for source in SPEND_SOURCES if source != "reconciled"]
    if by_source["reconciled"]:
        shown.insert(1, f"{_money(by_source['reconciled'])} reconciled")
    parts = ", ".join(f"{payer} {_money(usd)} ({source})" for (payer, source), usd in sorted(totals.items()))
    return [f"- Spend: {', '.join(shown)} ({parts})"]


def _header(manifest: RunManifest) -> list[str]:
    answer_writer = manifest.answer_writer
    return [
        f"# Run {folder_name(manifest.suite, manifest.run_hash)}",
        "",
        f"- Suite: {manifest.suite} ({', '.join(file.path for file in manifest.files)})",
        f"- Run hash: {manifest.run_hash}",
        f"- Answer writer: {llm.model_name(answer_writer)}, prompt sha256 {answer_writer.prompt_sha256[:12]}, "
        f"reads results as {answer_writer.results_as}",
        f"- Versions: {', '.join(f'{name} {version}' for name, version in sorted(manifest.versions.items()))}",
        *(
            f"- Later versions: {', '.join(f'{name} {version}' for name, version in sorted(later.items()))}"
            for later in manifest.versions_history
        ),
        f"- Created: {manifest.created_at.isoformat()}",
        "",
    ]


def _this_run(tally: RunTally) -> list[str]:
    statuses = ", ".join(f"{status} {count}" for status, count in sorted(tally.by_status.items())) or "none"
    paused = ", ".join(f"{vendor} ({why})" for vendor, why in tally.paused_vendors.items()) or "none"
    return [
        "## This run",
        "",
        f"- Vendor calls made: {tally.calls_made} (finals: {statuses})",
        f"- Attempts in total: {tally.attempts}",
        f"- Re-paid research jobs: {tally.repaid_research}",
        f"- Paused vendors: {paused}",
        f"- Cancelled: {'yes' if tally.cancelled else 'no'}",
        "",
    ]


def _label(
    label: str,
    manifest: RunManifest,
    finals: Mapping[Key, Response],
    prompts: Sequence[Prompt],
    split: Split,
    absent: int,
) -> list[str]:
    """Which label this summary covers (``prompts``, its reported ones), and each vendor config's prompts of it with
    no final response here: those of the config's own tool, and in a ``--tier-hint`` run (run.json's table) only
    those of the tiers the config stands for. An answer to a prompt outside them doesn't count."""
    tier_hint = manifest.tier_hint_asked()
    missing = []
    for config_hash, entry in manifest.vendor_configs.items():
        own = [
            p.id
            for p in prompts
            if (manifest.pair_tools or p.vertical == entry.tool) and at_its_tier(p, entry.name, tier_hint)
        ]
        if unanswered := sum((prompt_id, config_hash) not in finals for prompt_id in own):
            missing.append(f"{entry.name} ({unanswered} of {len(own)})")
    missing.sort()
    return [
        f"- Label: {label} ({len(prompts)} prompts in the {split} split)",
        f"- Not run for this label (the board covers only what was run): {', '.join(missing) or 'none'}",
        *(
            [f"- Not in this run's prompts (added to the label since): {absent}, left out of this board"]
            if absent
            else []
        ),
        "",
    ]


def render_summary(
    manifest: RunManifest,
    prompts: Sequence[Prompt],
    responses: Sequence[Response],
    tally: RunTally | None,
    *,
    redact: Callable[[str], str],
    split: Split = "test",
    label: str | None = None,
    label_absent: int = 0,
    tiers: Mapping[str, int] | None = None,
) -> str:
    """The run, this run's tally, a table per tool (``split``'s prompts, as the board counts them), and the lines
    needing attention (Dropped, paused vendors, re-paid research jobs, spend). Keys are redacted.
    With ``label`` (``prompts`` being that label's), also the label and the prompts of it not run. With ``tiers``
    (config hash -> the board's tier), each tool's rows are grouped by tier."""
    reported_prompts = select_prompts(prompts, split=split)
    reported = {prompt.id for prompt in reported_prompts}
    finals = {key: response for key, response in final_responses(responses).items() if key[0] in reported}
    results = _results(manifest, prompts, finals, split)
    pending = Counter(response.vendor_config_hash for response in finals.values() if response.status == "pending")
    dropped = sorted(result.vendor_config for tool in results.values() for result in tool if result.dropped)
    lines = [
        *_header(manifest),
        *(_label(label, manifest, finals, reported_prompts, split, label_absent) if label is not None else []),
        *(_this_run(tally) if tally is not None else []),
        "## Vendor configs",
        "",
        *(line for tool, tool_results in results.items() for line in _table(tool, tool_results, pending, tiers)),
        "## Needs attention",
        "",
        f"- Dropped (every call failed on our side, not a score of zero): {', '.join(dropped) or 'none'}",
        *_spend(manifest, responses),
        "",
    ]
    return redact("\n".join(lines))


def rewrite_summary(
    folder: RunFolder,
    responses: Iterable[Response],
    tally: RunTally | None,
    *,
    redact: Callable[[str], str] = lambda text: text,
    split: Split = "test",
) -> None:
    """summary.md from the folder's run.json and prompts and these responses, written over the old one."""
    text = render_summary(
        read_manifest(folder), read_jsonl(folder.prompts, Prompt), list(responses), tally, redact=redact, split=split
    )
    write_summary(folder, text)


def write_summary(folder: RunFolder, text: str, *, label: str | None = None) -> None:
    """Writes summary.md, or a label's summary-<label>.md, atomically (temp file + rename)."""
    atomic_write(folder.summary if label is None else folder.label_summary(label), text.encode("utf-8"))
