"""webench's own run folders as the input of ``webench explain``: vendor runs (``run.json``) and agent runs, harness
runs included (``validation.json``). Quality counts as the board and the paired report count it: 0 for a failed
answer, an unjudged one left out."""

import json
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from webench import rules
from webench.compare import ladders
from webench.errors import InvalidExplainInput
from webench.explain.models import (
    Contrast,
    Exclusion,
    ExplainAnswer,
    ExplainCall,
    ExplainInput,
    ExplainManifest,
    Methodology,
    Metric,
    PriceBasis,
)
from webench.harness.answer import REFUSED, TIMEOUT
from webench.harness.budgets import BUDGETS_FILE, BudgetsFile
from webench.harness.proxy.pricing import is_status_poll
from webench.models import AgentConfig, ManifestVendorConfig, Prompt, Record, Response, Step, Verdict
from webench.store import RunFolder, read_json_record, read_jsonl, read_manifest
from webench.validation.manifest import read_validation

CHARS_PER_TOKEN = 4  # the logs count characters
PAGING_TOOLS = frozenset({"fetch_raw"})  # reads more of a result a call already returned
TOKENS_ESTIMATED = (
    f"Result tokens are characters divided by {CHARS_PER_TOKEN}; an agent may read only part of a result."
)
QUALITY = Metric(name="quality", label="Quality", decimals=3)
PRICING = (
    PriceBasis(what="web calls", basis="each provider's stated cost, else its list price when the run was made"),
    PriceBasis(what="models", basis="the CLI's own figure, else tokens at the run's price table"),
)


class _Folder(Record):
    """One run folder: its configs by hash, its settled answers and what they count."""

    root: Path
    suite: str
    versions: dict[str, str]
    configs: dict[str, AgentConfig | ManifestVendorConfig]
    prompts: dict[str, Prompt]
    finals: list[Response]
    verdicts: dict[str, Verdict]
    scorer_version: str | None
    budgets: BudgetsFile | None


def _read(
    root: Path, scorer_version: str | None, config_hashes: Collection[str] | None, prompt_ids: Collection[str] | None
) -> _Folder:
    folder = RunFolder(root)
    manifest = read_validation(folder) if folder.validation.is_file() else read_manifest(folder)
    configs: Mapping[str, AgentConfig | ManifestVendorConfig] = (
        manifest.vendor_configs if hasattr(manifest, "vendor_configs") else manifest.agent_configs
    )
    finals = {
        (prompt_id, config_hash): final
        for (prompt_id, config_hash), final in rules.final_responses(read_jsonl(folder.responses, Response)).items()
        if (config_hashes is None or config_hash in config_hashes) and (prompt_ids is None or prompt_id in prompt_ids)
    }
    scorer = folder.chosen_scorer_version(scorer_version)
    return _Folder(
        root=root,
        suite=manifest.suite,
        versions=manifest.versions,
        configs={key: config for key, config in configs.items() if config_hashes is None or key in config_hashes},
        prompts={prompt.id: prompt for prompt in read_jsonl(folder.prompts, Prompt)},
        finals=list(finals.values()),
        verdicts=rules.counted_verdicts(read_jsonl(folder.verdicts(scorer), Verdict), finals, scorer) if scorer else {},
        scorer_version=scorer,
        budgets=read_json_record(root / BUDGETS_FILE, BudgetsFile),
    )


def _tool(step: Step) -> str:
    """The tool a harness's agent called, from the request its proxy logged; else what the router ran."""
    try:
        request = json.loads(step.request or "")
    except json.JSONDecodeError:
        request = None  # the agent loop's requests are the model's own words, not JSON
    tool = request.get("tool") if isinstance(request, dict) else None
    return tool if isinstance(tool, str) else step.method or "web"


def _web_call(step: Step) -> ExplainCall:
    tool = _tool(step)
    return ExplainCall(
        tool=tool,
        method=step.method if step.method != tool else None,  # a harness stores the tool when no method is known
        provider=step.served_by.rpartition(":")[2] if step.served_by else None,
        effort=step.effort,
        role="poll" if is_status_poll(tool) else "page" if tool in PAGING_TOOLS else "work",
        status="ok" if step.error is None else "refused" if step.error == REFUSED else "error",
        cost_usd=step.cost_usd,
        # the proxy flags a price it stands in for. A failed or refused call may be at $0 because it wasn't billed
        zero_cost="unknown" if step.flagged and step.cost_usd == 0 and step.error is None else None,
        latency_s=step.latency_s,
        provider_retries=None if step.tries is None else step.tries - 1,
        stand_in_price=bool(step.flagged),
        start_s=step.start_s,
        result_tokens=None if step.result_chars is None else step.result_chars // CHARS_PER_TOKEN,
        markup_tokens=None if step.markup_chars is None else step.markup_chars // CHARS_PER_TOKEN,
    )


def _vendor_call(response: Response, config: ManifestVendorConfig) -> ExplainCall:
    """A vendor run's one call. A failed one may have no step stored: its cost and time aren't known."""
    step = next((step for step in response.steps if step.kind == "vendor"), None)
    failed = response.status != "ok" and response.failed_step != "answer_writer"
    return ExplainCall(
        tool=config.tool,
        method=config.tool,
        provider=config.vendor,
        effort=config.tier,
        status="error" if failed else "ok",
        cost_usd=step.cost_usd if step is not None else None,
        latency_s=step.latency_s if step is not None else None,
        provider_retries=0,  # a vendor config names its one vendor
    )


def _calls(response: Response, config: AgentConfig | ManifestVendorConfig) -> list[ExplainCall]:
    if isinstance(config, ManifestVendorConfig):
        return [_vendor_call(response, config)]
    return [_web_call(step) for step in response.steps if step.kind == "web_call"]


def _sum(costs: Sequence[float | None]) -> float | None:
    """None when any is unknown."""
    known = [cost for cost in costs if cost is not None]
    return sum(known) if len(known) == len(costs) else None


def _latency_s(response: Response, config: AgentConfig | ManifestVendorConfig) -> float | None:
    """As each report counts it: a vendor's own time, a harness run's wall-clock time (its one model turn), and every
    step of the agent loop. None when no step says."""
    if isinstance(config, ManifestVendorConfig):
        kinds = {"vendor"}
    elif config.harness is not None:
        kinds = {"model_turn"}
    else:
        kinds = {"model_turn", "web_call"}
    timed = [step.latency_s for step in response.steps if step.kind in kinds]
    return sum(timed) if timed else None


def _turns(response: Response, config: AgentConfig | ManifestVendorConfig) -> int | None:
    turns = [step for step in response.steps if step.kind == "model_turn"]
    if isinstance(config, AgentConfig) and config.harness is not None:
        return turns[0].turns if turns else None
    return len(turns)


def _tokens(response: Response) -> int | None:
    model = [step for step in response.steps if step.kind in ("model_turn", "answer_writer")]
    counted = [step.tokens_in + step.tokens_out for step in model if step.tokens_in is not None and step.tokens_out]
    return sum(counted) if model and len(counted) == len(model) else None


def _setup(config: AgentConfig | ManifestVendorConfig) -> str:
    """Who answers. Vendor configs, and the sides of one model, are compared directly."""
    if isinstance(config, ManifestVendorConfig):
        return "vendor"
    return f"{config.harness.harness}/{config.model}" if config.harness is not None else config.model


def _answer(response: Response, arm: str, folder: _Folder) -> ExplainAnswer:
    config = folder.configs[response.vendor_config_hash]
    harness = config.harness if isinstance(config, AgentConfig) else None
    prompt = folder.prompts.get(response.prompt_id)
    model = [step for step in response.steps if step.kind in ("model_turn", "answer_writer")]
    calls = _calls(response, config)
    budget = folder.budgets.budgets.get(response.prompt_id) if folder.budgets is not None else None
    timed_out = (response.error or "").startswith(TIMEOUT)
    return ExplainAnswer(
        question_id=response.prompt_id,
        question_type=prompt.vertical if prompt is not None else None,
        arm=arm,
        setup=_setup(config),
        status="ok" if response.status == "ok" else "timeout" if timed_out else "failed",
        error=response.error,
        scores={QUALITY.name: rules.headline_quality(response, folder.verdicts)},
        # an agent's call of unknown cost counts 0, as in the paired report; the report lists it as missing
        web_cost_usd=_sum([call.cost_usd for call in calls])
        if isinstance(config, ManifestVendorConfig)
        else sum(call.cost_usd or 0.0 for call in calls),
        model_cost_usd=_sum([step.cost_usd for step in model]),
        latency_s=_latency_s(response, config),
        model_turns=_turns(response, config),
        tokens=_tokens(response),
        budget_usd=budget.cost_usd if budget is not None and harness and harness.cost_budget != "none" else None,
        deadline_s=budget.time_s if budget is not None and harness and harness.time_budget == "told" else None,
        calls=calls,
        trace=response.response_id,
    )


def _arm_name(config: AgentConfig | ManifestVendorConfig, folder: _Folder) -> str:
    """A validation's side (``base``, ``candidate``), so its models are setups of one arm; else its folder's name when
    the folder holds one config, else the config's own."""
    if isinstance(config, AgentConfig) and config.side is not None:
        return config.side
    return folder.root.name if len(folder.configs) == 1 else config.name


def _arm_names(folders: Sequence[_Folder]) -> dict[tuple[Path, str], str]:
    """Each config's arm. InvalidExplainInput when two configs would be the same arm of one setup."""
    configs = [(folder, config_hash) for folder in folders for config_hash in folder.configs]
    names = {(folder.root, key): _arm_name(folder.configs[key], folder) for folder, key in configs}
    if len({(names[folder.root, key], _setup(folder.configs[key])) for folder, key in configs}) != len(configs):
        raise InvalidExplainInput(
            "two configs would be the same arm: rename a run folder, or pass one folder that holds both configs"
        )
    return names


def _arms(folders: Sequence[_Folder], names: Mapping[tuple[Path, str], str]) -> dict[str, str]:
    """Each arm and the configs it is made of."""
    made_of: dict[str, list[str]] = {}
    for folder in folders:
        for config_hash, config in folder.configs.items():
            made_of.setdefault(names[folder.root, config_hash], []).append(config.name)
    return {arm: ", ".join(configs) for arm, configs in made_of.items()}


def _plain(config: ManifestVendorConfig) -> bool:
    """Whether the config is its vendor's tier and nothing more, not a variant of it."""
    return config.name == f"{config.vendor}.{config.tool}@{config.tier}"


def _effort_contrasts(folder: _Folder, names: Mapping[tuple[Path, str], str]) -> list[Contrast]:
    """Each vendor's higher tiers against its lowest, the pairs ``webench check`` calls paying for effort. None for
    agent runs."""
    configs = {key: config for key, config in folder.configs.items() if isinstance(config, ManifestVendorConfig)}
    pairs = [
        (higher, ladder[0])
        for ladder in ladders(configs)
        for higher in ladder[1:]
        if configs[higher].tier != configs[ladder[0]].tier
    ]
    return [
        Contrast(
            name=f"{names[folder.root, higher]} vs {names[folder.root, lower]}",
            later=names[folder.root, higher],
            reference=names[folder.root, lower],
            varies="the effort tier" if _plain(configs[higher]) and _plain(configs[lower]) else None,
        )
        for higher, lower in pairs
    ]


def _contrasts(arms: Sequence[str], reference: str | None) -> list[Contrast]:
    if len(arms) < 2:
        raise InvalidExplainInput(f"{len(arms)} arm(s) leave nothing to be compared with: pass another --run")
    first = reference or arms[0]
    if first not in arms:
        raise InvalidExplainInput(f"no arm is called {first!r}; these runs have {', '.join(arms)}")
    return [Contrast(name=f"{arm} vs {first}", later=arm, reference=first) for arm in arms if arm != first]


def load_runs(
    roots: Sequence[Path],
    *,
    reference: str | None = None,
    scorer_version: str | None = None,
    config_hashes: Collection[str] | None = None,
    prompt_ids: Collection[str] | None = None,
) -> ExplainInput:
    """The runs' settled answers, each other arm against ``reference``; by default, a vendor run's higher tiers
    against the same vendor's lowest, else the first run's first arm. ``config_hashes`` and ``prompt_ids`` keep only
    those. InvalidExplainInput when the runs are of different suites or scorers, or there is nothing to compare."""
    folders = [_read(root, scorer_version, config_hashes, prompt_ids) for root in roots]
    for kind, values in (
        ("suites", {folder.suite for folder in folders}),
        ("scorer versions", {str(folder.scorer_version) for folder in folders}),
    ):
        if len(values) > 1:
            raise InvalidExplainInput(f"the runs have different {kind}: {', '.join(sorted(values))}")
    names = _arm_names(folders)
    settled = [(folder, r) for folder in folders for r in folder.finals if r.status in ("ok", "vendor_error")]
    ours = sum(r.status not in ("ok", "vendor_error") for folder in folders for r in folder.finals)
    efforts = _effort_contrasts(folders[0], names) if reference is None and len(folders) == 1 else []
    versions = {f"{folder.root.name}: {name}": v for folder in folders for name, v in folder.versions.items()}
    return ExplainInput(
        manifest=ExplainManifest(
            benchmark="WebBench",
            dataset=folders[0].suite,
            arms=_arms(folders, names),
            metrics=[QUALITY],
            contrasts=efforts or _contrasts(list(dict.fromkeys(names.values())), reference),
            methodology=Methodology(notes=["Quality is 0-1. A failed answer counts 0; an unjudged one is left out."]),
            versions={**versions, "scorer": folders[0].scorer_version or "none"},
            pricing=list(PRICING),
            exclusions=[Exclusion(what="answers", count=ours, reason="ended our_error or pending: resume the run")]
            if ours
            else [],
            limits=[TOKENS_ESTIMATED] if any(step.result_chars for _, r in settled for step in r.steps) else [],
        ),
        answers=[
            _answer(response, names[folder.root, response.vendor_config_hash], folder) for folder, response in settled
        ],
    )
