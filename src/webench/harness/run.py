"""A harness run folder as the rules and the paired report read it: its one agent config, each question's final
answer with its verdict and budgets, every web call those answers made, and what every attempt and verdict spent."""

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from pydantic import Field

from webench import rules
from webench.errors import NotARunFolder
from webench.harness.answer import TIMEOUT
from webench.harness.budgets import BUDGETS_FILE, BudgetsFile, model_seconds, web_cost_usd
from webench.harness.providers import RESULTS, submitted
from webench.models import AgentConfig, Prompt, Record, Response, ResponseStatus, Step, Verdict
from webench.store import RunFolder, read_json_record, read_jsonl
from webench.validation.manifest import read_validation


class HarnessAnswer(Record):
    """One question's final answer in a harness run, as the rules read it."""

    prompt_id: str
    vertical: str  # the tool the question was written for
    status: ResponseStatus  # the final response's
    error: str | None = None
    quality: float | None = None  # rules.headline_quality: 0-1, 0 for a failed answer, None when left out
    judged: bool = False  # an ok answer with a counted verdict
    evidence_vendor: str | None = None  # the vendor that checked it, from its verdict
    web_cost_usd: float = 0.0  # its web calls' known costs
    model_cost_usd: float | None = None  # None when unknown
    latency_s: float = 0.0
    methods: list[str] = Field(default_factory=list)  # each web call's method, in order
    budget_usd: float | None = None  # its web budget, from budgets.json, when the arm has one

    @property
    def stopped(self) -> bool:
        """Stopped at its time limit."""
        return (self.error or "").startswith(TIMEOUT)


class WebCall(Record):
    """One web call of a final answer, as the report's cost per method and the price and vendor rules read it."""

    method: str | None
    latency_s: float
    cost_usd: float | None  # None when unknown
    served_by: str | None = None
    flagged: bool = False  # priced by a stand-in the proxy flagged
    error: str | None = None


class Spend(Record):
    """What a run folder spent: every attempt in responses.jsonl, superseded ones too, every verdict line, and every
    call its provider checks sent."""

    model_usd: float = 0.0  # known model costs
    web_usd: float = 0.0  # known web call costs
    unknown_model: int = 0  # attempts with a model turn of unknown cost, counted 0
    verdict_costs: list[float | None] = Field(default_factory=list)  # None when unknown
    provider_check_usd: float = 0.0  # the provider checks' sent calls at their known list prices
    provider_check_unknown: int = 0  # of those calls, the ones with no list price, counted 0


class HarnessRun(Record):
    """One harness run folder: its one agent config and the final answer of each question asked."""

    folder: Path
    config: AgentConfig
    scorer_version: str | None
    answers: dict[str, HarnessAnswer]
    calls: list[WebCall] = Field(default_factory=list)  # every final answer's web calls
    spend: Spend = Field(default_factory=Spend)
    dims: dict[str, dict[str, float]] = Field(default_factory=dict)  # by judged answer: its verdict's scored dims
    time_budgets: dict[str, float] = Field(default_factory=dict)  # by question, when the arm is told one


class RunPair(Record):
    """A later run and the first run it is compared with."""

    first: HarnessRun
    later: HarnessRun


def distinct(runs: Sequence[HarnessRun]) -> list[HarnessRun]:
    """Each run folder once, in the order first given: with ``pairs`` one folder can serve two pairs."""
    seen: dict[Path, HarnessRun] = {}
    for run in runs:
        seen.setdefault(run.folder.resolve(), run)
    return list(seen.values())


def _web_calls(response: Response) -> list[Step]:
    return [step for step in response.steps if step.kind == "web_call"]


def _harness_answer(
    response: Response, vertical: str, verdicts: Mapping[str, Verdict], budget: float | None
) -> HarnessAnswer:
    model_costs = [step.cost_usd for step in response.steps if step.kind == "model_turn"]
    verdict = verdicts.get(response.response_id)
    return HarnessAnswer(
        prompt_id=response.prompt_id,
        vertical=vertical,
        status=response.status,
        error=response.error,
        quality=rules.headline_quality(response, verdicts),
        judged=response.status == "ok" and verdict is not None,
        evidence_vendor=verdict.evidence_vendor if verdict is not None else None,
        web_cost_usd=web_cost_usd(response),
        model_cost_usd=None if None in model_costs else sum(cost or 0.0 for cost in model_costs),
        latency_s=model_seconds(response),
        methods=[step.method for step in _web_calls(response) if step.method is not None],
        budget_usd=budget,
    )


def load_run(folder: Path, scorer_version: str | None = None) -> HarnessRun:
    """A harness run folder: its one config, and each prompt's final answer with its verdict and budgets."""
    run = RunFolder(folder)
    configs = list(read_validation(run).agent_configs.values())
    if len(configs) != 1:
        raise NotARunFolder(f"{run.validation} names {len(configs)} agent configs; a harness run folder has one")
    config = configs[0]
    verticals = {prompt.id: prompt.vertical for prompt in read_jsonl(run.prompts, Prompt)}
    responses = read_jsonl(run.responses, Response)
    finals = rules.final_responses(responses)  # the folder's one config
    scorer = run.chosen_scorer_version(scorer_version)
    verdicts = rules.counted_verdicts(read_jsonl(run.verdicts(scorer), Verdict), finals, scorer) if scorer else {}
    cost_budgeted = config.harness is not None and config.harness.cost_budget != "none"
    time_told = config.harness is not None and config.harness.time_budget == "told"
    stored = read_json_record(folder / BUDGETS_FILE, BudgetsFile) if cost_budgeted or time_told else None
    budgets = stored.budgets if stored is not None else {}
    cost_budgets = {prompt_id: budget.cost_usd for prompt_id, budget in budgets.items()} if cost_budgeted else {}
    judged = [r for r in finals.values() if r.status == "ok" and r.response_id in verdicts]
    return HarnessRun(
        folder=folder,
        config=config,
        scorer_version=scorer,
        answers={
            r.prompt_id: _harness_answer(r, verticals[r.prompt_id], verdicts, cost_budgets.get(r.prompt_id))
            for r in finals.values()
        },
        calls=[
            WebCall(
                method=step.method,
                latency_s=step.latency_s,
                cost_usd=step.cost_usd,
                served_by=step.served_by,
                flagged=bool(step.flagged),
                error=step.error,
            )
            for r in finals.values()
            for step in _web_calls(r)
        ],
        spend=_spend(run, responses),
        dims={r.prompt_id: rules.scored_dimensions(verdicts[r.response_id]) for r in judged},
        time_budgets={
            prompt_id: budget.time_s for prompt_id, budget in budgets.items() if time_told and budget.time_s is not None
        },
    )


def _spend(run: RunFolder, responses: list[Response]) -> Spend:
    steps = [step for response in responses for step in response.steps]
    checked = [r for path in run.provider_checks() for r in submitted(RESULTS.validate_json(path.read_bytes()))]
    return Spend(
        model_usd=sum(step.cost_usd or 0.0 for step in steps if step.kind == "model_turn"),
        web_usd=sum(web_cost_usd(response) for response in responses),
        unknown_model=sum(
            any(step.kind == "model_turn" and step.cost_usd is None for step in response.steps)
            for response in responses
        ),
        verdict_costs=[
            line.cost_usd for version in run.scorer_versions() for line in read_jsonl(run.verdicts(version), Verdict)
        ],
        provider_check_usd=sum(r.list_price_usd or 0.0 for r in checked),
        provider_check_unknown=sum(r.list_price_usd is None for r in checked),
    )


def stopped_share(answers: Collection[HarnessAnswer]) -> float:
    """The share of ``answers`` stopped at their time limit; 0 when there are none."""
    return sum(a.stopped for a in answers) / len(answers) if answers else 0.0


def flagged_share(run: HarnessRun) -> float:
    """The share of the run's web cost priced by flagged stand-ins; 0 when it has none."""
    web = sum(call.cost_usd or 0.0 for call in run.calls)
    return sum(call.cost_usd or 0.0 for call in run.calls if call.flagged) / web if web else 0.0


def qualities(run: HarnessRun) -> dict[str, float]:
    """Each answer's headline quality, by prompt, leaving out the answers that have none."""
    return {prompt_id: a.quality for prompt_id, a in run.answers.items() if a.quality is not None}


def paired_qualities(run: HarnessRun, unjudged_as_zero: bool) -> dict[str, float]:
    """``qualities``, or with ``unjudged_as_zero`` every answer's, an answer with no score counting 0."""
    if not unjudged_as_zero:
        return qualities(run)
    return {prompt_id: a.quality or 0.0 for prompt_id, a in run.answers.items()}
