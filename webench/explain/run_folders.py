"""webench's own run folders as the input of ``webench explain``: vendor runs (``run.json``) and agent runs, harness
runs included (``validation.json``). Quality counts as the board and the paired report count it: 0 for a failed
answer, an unjudged one left out."""

import json
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

from webench import rules
from webench.compare import ladders
from webench.config import answer_writer_writes
from webench.errors import InvalidExplainInput
from webench.explain.differences import RunConfig, differing
from webench.explain.models import (
    CallRole,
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
from webench.harness.answer import REFUSED, was_stopped
from webench.harness.budgets import BUDGETS_FILE, BudgetsFile, model_seconds, web_cost_usd
from webench.harness.calls import NOT_OFFERED
from webench.harness.proxy.pricing import is_status_poll
from webench.hashing import agent_config_hash
from webench.models import (
    AgentConfig,
    AnswerWriterConfig,
    ManifestVendorConfig,
    Prompt,
    Record,
    Response,
    Split,
    Step,
    Verdict,
)
from webench.scoring.used import served_mode, served_vendor
from webench.store import RunFolder, read_json_record, read_jsonl, read_manifest
from webench.validation.manifest import read_validation

CHARS_PER_TOKEN = 4  # the logs count characters
PAGING_TOOLS = frozenset({"fetch_raw"})  # reads more of a result a call already returned
RESULT_TOOLS = frozenset(
    {"nimble_task_results", "nimble_agents_run_result"}
)  # read the result of a job already started
BUILT_IN_SEARCH = "built_in_search"  # a model's own web search, run inside its turn
BUILT_IN_PROVIDER = "the model's vendor"
BUILT_IN_UNPRICED = (
    "A model's built-in searches ran inside its turns: their fees and time are in the model's, so each is listed as a "
    "call of unknown cost."
)
TOKENS_ESTIMATED = (
    f"Result tokens are characters divided by {CHARS_PER_TOKEN}; an agent may read only part of a result."
)
QUALITY = Metric(name="quality", label="Quality", decimals=3)
PRICING = (
    PriceBasis(what="web calls", basis="each provider's stated cost, else its list price when the run was made"),
    PriceBasis(what="models", basis="the CLI's own figure, else tokens at the run's price table"),
)
NEVER_SENT = (REFUSED, NOT_OFFERED)  # a web call's errors when the proxy didn't send it
SETTLED = ("ok", "vendor_error")  # statuses of answers that count

ConfigKey = tuple[Path, str]
"""A config: its run folder and its hash there."""


class _Folder(Record):
    """One run folder: its configs by hash, its settled answers and what they count."""

    root: Path
    suite: str
    versions: dict[str, str]
    configs: dict[str, RunConfig]
    answer_writer: AnswerWriterConfig | None  # None for agent runs
    prompts: dict[str, Prompt]
    finals: list[Response]
    other_split: int  # a vendor run's answers to questions its board leaves out
    verdicts: dict[str, Verdict]
    scorer_version: str | None
    budgets: BudgetsFile | None


class _Setup(Record):
    """What a run folder's manifest says."""

    suite: str
    versions: dict[str, str]
    configs: dict[str, RunConfig]
    answer_writer: AnswerWriterConfig | None  # None for agent runs
    split: Split | None  # the only questions its own report counts; None: all


def _setup_of(folder: RunFolder) -> _Setup:
    if folder.validation.is_file():
        stage = read_validation(folder)
        return _Setup(
            suite=stage.suite,
            versions=stage.versions,
            configs=dict(stage.agent_configs),
            answer_writer=None,
            split=None,
        )
    run = read_manifest(folder)
    return _Setup(
        suite=run.suite,
        versions=run.versions,
        configs=dict(run.vendor_configs),
        answer_writer=run.answer_writer,
        split="test",
    )


def _read(
    root: Path, scorer_version: str | None, config_hashes: Collection[str] | None, prompt_ids: Collection[str] | None
) -> _Folder:
    folder = RunFolder(root)
    setup = _setup_of(folder)
    prompts = read_jsonl(folder.prompts, Prompt)
    asked = {
        (prompt_id, config_hash): final
        for (prompt_id, config_hash), final in rules.final_responses(read_jsonl(folder.responses, Response)).items()
        if (config_hashes is None or config_hash in config_hashes) and (prompt_ids is None or prompt_id in prompt_ids)
    }
    counted = {prompt.id for prompt in rules.select_prompts(prompts, split=setup.split)}
    every = prompt_ids is not None or setup.split is None
    finals = {key: final for key, final in asked.items() if every or key[0] in counted}
    scorer = folder.chosen_scorer_version(scorer_version)
    return _Folder(
        root=root,
        suite=setup.suite,
        versions=setup.versions,
        configs={key: config for key, config in setup.configs.items() if config_hashes is None or key in config_hashes},
        answer_writer=setup.answer_writer,
        prompts={prompt.id: prompt for prompt in prompts},
        finals=list(finals.values()),
        other_split=len(asked) - len(finals),
        verdicts=rules.counted_verdicts(read_jsonl(folder.verdicts(scorer), Verdict), finals, scorer) if scorer else {},
        scorer_version=scorer,
        budgets=read_json_record(root / BUDGETS_FILE, BudgetsFile),
    )


def _logged_tool(step: Step) -> str | None:
    """The tool a harness's agent called, from the request its proxy logged. None for the agent loop, whose requests
    are the model's own words."""
    try:
        request = json.loads(step.request or "")
    except json.JSONDecodeError:
        return None
    tool = request.get("tool") if isinstance(request, dict) else None
    return tool if isinstance(tool, str) else None


def _role(tool: str) -> CallRole:
    if is_status_poll(tool) or tool in RESULT_TOOLS:
        return "poll"
    return "page" if tool in PAGING_TOOLS else "work"


def _web_call(step: Step) -> ExplainCall:
    logged = _logged_tool(step)
    tool = logged or step.method or "web"
    return ExplainCall(
        tool=tool,
        method=None if step.method == logged else step.method,  # a harness stores the tool when no method is known
        provider=served_vendor(step.served_by) if step.served_by else None,
        effort=step.effort or (served_mode(step.served_by) if step.served_by else None),
        role=_role(tool),
        status="ok" if step.error is None else "refused" if step.error in NEVER_SENT else "error",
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


def _built_in_searches(response: Response) -> int:
    return sum(step.web_searches or 0 for step in response.steps)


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


def _calls(response: Response, config: RunConfig) -> list[ExplainCall]:
    if isinstance(config, ManifestVendorConfig):
        return [_vendor_call(response, config)]
    built_in = ExplainCall(tool=BUILT_IN_SEARCH, method="search", provider=BUILT_IN_PROVIDER)
    return [
        *(_web_call(step) for step in response.steps if step.kind == "web_call"),
        *[built_in] * _built_in_searches(response),
    ]


def _sum(costs: Sequence[float | None]) -> float | None:
    """None when any is unknown."""
    known = [cost for cost in costs if cost is not None]
    return sum(known) if len(known) == len(costs) else None


def _latency_s(response: Response, config: RunConfig) -> float | None:
    """As each report counts it: a vendor's own time, a harness run's wall-clock time (its one model turn), and every
    step of the agent loop. None when no step says."""
    if isinstance(config, ManifestVendorConfig):
        timed = [step.latency_s for step in response.steps if step.kind == "vendor"]
        return sum(timed) if timed else None
    if not response.steps:
        return None
    if config.harness is not None:
        return model_seconds(response)
    return model_seconds(response) + sum(step.latency_s for step in response.steps if step.kind == "web_call")


def _turns(response: Response, config: RunConfig) -> int | None:
    """None for a vendor run: it has no agent to take turns."""
    if isinstance(config, ManifestVendorConfig):
        return None
    turns = [step for step in response.steps if step.kind == "model_turn"]
    if config.harness is not None:
        return turns[0].turns if turns else None
    return len(turns)


def _tokens(response: Response) -> int | None:
    model = [step for step in response.steps if step.kind in ("model_turn", "answer_writer")]
    counted = [step.tokens_in + step.tokens_out for step in model if step.tokens_in is not None and step.tokens_out]
    return sum(counted) if model and len(counted) == len(model) else None


def _setup(config: RunConfig) -> str:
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
    timed_out = was_stopped(response.error) or response.error_kind == "timeout"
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
        else web_cost_usd(response),
        model_cost_usd=_sum([step.cost_usd for step in model]),
        latency_s=_latency_s(response, config),
        model_turns=_turns(response, config),
        tokens=_tokens(response),
        budget_usd=budget.cost_usd if budget is not None and harness and harness.cost_budget != "none" else None,
        deadline_s=budget.time_s if budget is not None and harness and harness.time_budget == "told" else None,
        calls=calls,
        trace=response.response_id,
    )


def _arm_name(config: RunConfig, folder: _Folder) -> str:
    """A validation's side (``base``, ``candidate``), so its models are setups of one arm; else its folder's name when
    the folder holds one config, else the config's own."""
    if isinstance(config, AgentConfig) and config.side is not None:
        return config.side
    return folder.root.name if len(folder.configs) == 1 else config.name


def _joined(*parts: str | None) -> str:
    """The recorded ones: an arm with no web tool has no release or build."""
    return " ".join(part for part in parts if part)


_SIDE_LABELS: tuple[Callable[[AgentConfig], str], ...] = (
    lambda config: config.release or "",
    lambda config: config.webrouter or "",
    lambda config: _joined(config.release, config.webrouter),
    lambda config: _joined(config.release, config.webrouter, agent_config_hash(config)[:8]),
)
"""What tells apart the configs of a side a folder was given twice, the shortest first."""


def _clashes(names: Mapping[ConfigKey, str], configs: Mapping[ConfigKey, RunConfig]) -> set[str]:
    """The arms that two configs of one setup would share."""
    counts = Counter((names[key], _setup(config)) for key, config in configs.items())
    return {arm for (arm, _), count in counts.items() if count > 1}


def _arm_names(folders: Sequence[_Folder]) -> dict[ConfigKey, str]:
    """Each config's arm. A side that a folder holds twice, as one reused for a second candidate does, gets its
    release or build in the name. InvalidExplainInput when two configs would still be the same arm of one setup."""
    configs = {(folder.root, key): config for folder in folders for key, config in folder.configs.items()}
    names = {
        (folder.root, key): _arm_name(config, folder) for folder in folders for key, config in folder.configs.items()
    }
    repeated = _clashes(names, configs)
    for label in _SIDE_LABELS:
        told_apart = {
            key: f"{names[key]} {label(config)}"
            if names[key] in repeated and isinstance(config, AgentConfig) and config.side is not None
            else names[key]
            for key, config in configs.items()
        }
        if not _clashes(told_apart, configs):
            return told_apart
    raise InvalidExplainInput(
        "two configs would be the same arm: rename a run folder, or pass one folder that holds both configs"
    )


def _arms(folders: Sequence[_Folder], names: Mapping[ConfigKey, str]) -> dict[str, str]:
    """Each arm and the configs it is made of."""
    made_of: dict[str, list[str]] = {}
    for folder in folders:
        for config_hash, config in folder.configs.items():
            made_of.setdefault(names[folder.root, config_hash], []).append(config.name)
    return {arm: ", ".join(configs) for arm, configs in made_of.items()}


def _writer(folder: _Folder, config: RunConfig) -> AnswerWriterConfig | None:
    """The answer writer when it writes this config's answers."""
    if isinstance(config, ManifestVendorConfig) and answer_writer_writes(config.vendor, config.tool):
        return folder.answer_writer
    return None


def _contrast(later: str, reference: str, folders: Sequence[_Folder], names: Mapping[ConfigKey, str]) -> Contrast:
    """With what differs between the two arms, over the setups both have."""
    sides: dict[str, dict[str, tuple[_Folder, RunConfig]]] = {later: {}, reference: {}}
    for folder in folders:
        for key, config in folder.configs.items():
            if (arm := names[folder.root, key]) in sides:
                sides[arm][_setup(config)] = (folder, config)
    pairs = [(sides[later][setup], sides[reference][setup]) for setup in sides[later] if setup in sides[reference]]
    differs = differing([(one, other) for (_, one), (_, other) in pairs])
    if any(_writer(*one) != _writer(*other) for one, other in pairs):
        differs.append("the answer writer")
    if any(ran.versions != other_ran.versions for (ran, _), (other_ran, _) in pairs):
        differs.append("the software versions")
    return Contrast(
        name=f"{later} vs {reference}",
        later=later,
        reference=reference,
        varies=differs[0] if len(differs) == 1 else None,
        also_differs=differs if len(differs) > 1 else [],
    )


def _effort_pairs(folder: _Folder, names: Mapping[ConfigKey, str]) -> list[tuple[str, str]]:
    """Each vendor's higher tiers beside its lowest, the pairs ``webench check`` calls paying for effort. None for
    agent runs."""
    configs = {key: config for key, config in folder.configs.items() if isinstance(config, ManifestVendorConfig)}
    return [
        (names[folder.root, higher], names[folder.root, ladder[0]])
        for ladder in ladders(configs)
        for higher in ladder[1:]
        if configs[higher].tier != configs[ladder[0]].tier
    ]


def _arm_pairs(arms: Sequence[str], reference: str | None) -> list[tuple[str, str]]:
    """Every other arm beside ``reference``, by default the first."""
    if len(arms) < 2:
        raise InvalidExplainInput(f"{len(arms)} arm(s) leave nothing to be compared with: pass another --run")
    first = reference or arms[0]
    if first not in arms:
        raise InvalidExplainInput(f"no arm is called {first!r}; these runs have {', '.join(arms)}")
    return [(arm, first) for arm in arms if arm != first]


def _exclusions(folders: Sequence[_Folder]) -> list[Exclusion]:
    unsettled = sum(final.status not in SETTLED for folder in folders for final in folder.finals)
    other_split = sum(folder.other_split for folder in folders)
    listed = [
        Exclusion(what="answers", count=unsettled, reason="ended our_error or pending: resume the run"),
        Exclusion(what="answers", count=other_split, reason="to questions outside the test split, as on the board"),
    ]
    return [exclusion for exclusion in listed if exclusion.count]


def _limits(settled: Sequence[Response]) -> list[str]:
    limits = {
        TOKENS_ESTIMATED: any(step.result_chars for response in settled for step in response.steps),
        BUILT_IN_UNPRICED: any(_built_in_searches(response) for response in settled),
    }
    return [limit for limit, applies in limits.items() if applies]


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
    those. InvalidExplainInput when a run is given twice, the runs are of different suites or scorers, or there is
    nothing to compare."""
    if repeated := [root.name for root, count in Counter(root.resolve() for root in roots).items() if count > 1]:
        raise InvalidExplainInput(f"a run was given twice: {', '.join(repeated)}")
    folders = [_read(root, scorer_version, config_hashes, prompt_ids) for root in roots]
    for kind, values in (
        ("suites", {folder.suite for folder in folders}),
        ("scorer versions", {str(folder.scorer_version) for folder in folders}),
    ):
        if len(values) > 1:
            raise InvalidExplainInput(f"the runs have different {kind}: {', '.join(sorted(values))}")
    names = _arm_names(folders)
    settled = [(folder, final) for folder in folders for final in folder.finals if final.status in SETTLED]
    efforts = _effort_pairs(folders[0], names) if reference is None and len(folders) == 1 else []
    compared = efforts or _arm_pairs(list(dict.fromkeys(names.values())), reference)
    versions = {f"{folder.root.name}: {name}": v for folder in folders for name, v in folder.versions.items()}
    return ExplainInput(
        manifest=ExplainManifest(
            benchmark="WebBench",
            dataset=folders[0].suite,
            arms=_arms(folders, names),
            metrics=[QUALITY],
            contrasts=[_contrast(later, first, folders, names) for later, first in compared],
            methodology=Methodology(notes=["Quality is 0-1. A failed answer counts 0; an unjudged one is left out."]),
            versions={**versions, "scorer": folders[0].scorer_version or "none"},
            pricing=list(PRICING),
            exclusions=_exclusions(folders),
            limits=_limits([response for _, response in settled]),
        ),
        answers=[
            _answer(response, names[folder.root, response.vendor_config_hash], folder) for folder, response in settled
        ],
    )
