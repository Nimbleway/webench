"""The command line. Every option on ``webench`` itself can also be set as a WEBENCH_* environment variable."""

from datetime import date
from pathlib import Path
from typing import Any, Literal, get_args
from urllib.parse import unquote

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    CliPositionalArg,
    CliSettingsSource,
    CliSubCommand,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from webench.models import Server
from webench.questions.register import Use
from webench.scoring.checks import closed_book, pairwise, planted_errors
from webench.scoring.policy import EvidencePolicy
from webench.validation.stages import Replay, Stage

RunTool = Literal["search", "research"]  # the tools `webench run` benchmarks; models.Tool names all four


class Datasets(BaseModel):
    """List the suites in data_sets/suites/: tools, prompts per split, and whether every file's sha256 still matches."""


class Run(BaseModel):
    """Answer a suite on every vendor config; each needs its key. Re-running the same folder resumes."""

    tool: CliPositionalArg[RunTool]
    suite: str | None = Field(
        default=None, description="A suite in data_sets/suites/, or a dataset folder or s3:// location. Not to resume."
    )
    vendor_configs: list[str] | None = Field(
        default=None,
        description="Only these vendor configs, e.g. exa.search@high; every one if unset. Each needs its key.",
    )
    split: Literal["pick", "test"] = Field(default="test", description="Which split of the suite to run.")
    retry_failed: bool = Field(default=False, description="Also re-run vendor calls that ended in vendor_error.")
    name: str | None = Field(default=None, description="Run folder name under runs/v3/; the suite and a hash if unset.")
    run: Path | None = Field(default=None, description="An existing run folder to resume instead (overrides --name).")
    limit: int = Field(default=0, description="Only the first N prompts (0: all), after --labels and --ids.")
    labels: list[str] | None = Field(
        default=None, description="Only prompts with any of these labels (the suite's labels.toml), e.g. finance,gtm."
    )
    ids: Path | None = Field(
        default=None,
        description="Only the prompt ids in this CSV (an id column; a tool column, when present, must match).",
    )
    tier_hint: bool = Field(
        default=False,
        description="Ask each prompt only of the vendor configs of its tier_hint (the suite's [tier_hint] table).",
    )
    max_usd: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Stop starting vendor calls once this run has spent this much (USD, above 0, vendor and answer "
        "writer); no cap if unset. A resume asks the rest.",
    )
    dry_run: bool = Field(
        default=False, description="Show what the run would do and cost, and check keys and the judge, without a call."
    )


class EvidenceFlags(BaseModel):
    """Who may fact-check an answer; one policy for every command that judges (see ``scoring.policy``)."""

    exclude_evidence: list[str] | None = Field(
        default=None,
        description="Evidence vendors that never check an answer, e.g. exa when its key doesn't work. Verdicts made "
        "this way go to a file of their own, not comparable with the full set's.",
    )
    own_evidence: bool = Field(
        default=False,
        description="When no other evidence vendor is left, let an answer be checked by a vendor it was written "
        "from. Not independent: for a run that can't use the others. Its verdicts are named for it.",
    )

    def policy(self) -> EvidencePolicy:
        return EvidencePolicy.of(self.exclude_evidence, allow_own=self.own_evidence)


class Judge(EvidenceFlags):
    """Score every ok response in a run that isn't scored yet, with web-evals."""

    run: Path
    workers: int = 16
    repeat_sample: int | None = Field(
        default=None,
        gt=0,
        description="Instead, judge this many already-scored answers again (seeded, spread over vendor configs) into "
        "a repeat pass the board never counts; board then reports the judge's per-answer noise. Resumes the same "
        "sample.",
    )
    seed: int = Field(default=0, description="With --repeat-sample: the seed that picks the sample.")
    max_usd: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Stop starting answers once this much known judge spend is reached (USD, above 0); no cap if "
        "unset.",
    )
    dry_run: bool = Field(
        default=False, description="Show how many answers would be judged and the estimated cost, without a call."
    )


class Board(BaseModel):
    """Write a run's board.json and summary.md from its responses and verdicts."""

    run: Path
    scorer_version: str | None = Field(
        default=None, description="Which verdict file to use; needed only when the run has several."
    )
    labels: list[str] | None = Field(
        default=None,
        description="Also write board-<label>.json and summary-<label>.md for each, over only that label's prompts.",
    )


class Summary(BaseModel):
    """Rewrite a run's board.json and summary.md."""

    run: Path


class Check(BaseModel):
    """Check a run: health gates (exit 1 when one fails), whether effort pays, and whether its questions separate
    vendors. Writes check.json and CHECK.md; reads only, so a run in progress can be checked. With --rules, checks
    harness runs against a rule set in harness_rules.toml instead, and prints the paired report."""

    run: list[Path] = Field(
        min_length=1, description="The run folder; with --rules, the first harness run, then each later one."
    )
    rules: str | None = Field(
        default=None, description="A rule set in harness_rules.toml, over the harness runs given by --run."
    )
    scorer_version: str | None = Field(
        default=None, description="Which verdict file to use; needed only when the run has several."
    )
    stage: str | None = Field(default=None, description="Use release.toml's [check.stages.<name>] thresholds.")
    min_answered_share: float | None = Field(
        default=None, ge=0, le=1, description="Gate: each config's ok answers over its settled calls."
    )
    min_judged_share: float | None = Field(
        default=None, ge=0, le=1, description="Gate: each config's scored answers over its ok answers."
    )
    min_effort_pairs: int | None = Field(
        default=None, ge=1, description="Pairs a higher tier needs against the lowest before it gets a verdict."
    )
    effort_alpha: float | None = Field(default=None, gt=0, lt=1, description="The sign test's p a higher tier needs.")
    repeat_verdicts: Path | None = Field(
        default=None, description="A repeat judging pass's verdicts (JSONL), for the judge-noise baseline."
    )
    split: Literal["pick", "test"] | None = Field(default=None, description="Only this split; every prompt if unset.")
    release: Path | None = Field(
        default=None, description="Read thresholds from this file (default: repo release.toml if present)."
    )

    @model_validator(mode="after")
    def one_run_without_rules(self) -> "Check":
        if self.rules is None and len(self.run) != 1:
            raise ValueError("--run takes one folder unless --rules is given")
        return self

    @model_validator(mode="after")
    def plain_check_flags_without_rules(self) -> "Check":
        """A rule set has its own thresholds: with --rules these flags would be ignored."""
        if self.rules is not None and (given := sorted(self.model_fields_set & PLAIN_CHECK_FLAGS)):
            flags = ", ".join(f"--{name.replace('_', '-')}" for name in given)
            raise ValueError(f"{flags} only work without --rules; drop them or drop --rules")
        return self


PLAIN_CHECK_FLAGS = frozenset(
    {
        "stage",
        "min_answered_share",
        "min_judged_share",
        "min_effort_pairs",
        "effort_alpha",
        "repeat_verdicts",
        "split",
        "release",
    }
)
"""The ``check`` flags only a plain check (no ``--rules``) reads."""


class CostsReconcile(BaseModel):
    """Replace a run's estimated or unknown costs with measured ones where the vendor reports them later (Tavily
    research credits; Firecrawl agent jobs from run-attributed credits). Others are listed and left alone."""

    run: Path
    firecrawl_credits_used: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="Firecrawl credits used by this entire run, including earlier stages. A team balance delta is "
        "usable only when all usage in the interval belongs to the run. Omit when unrelated usage cannot be separated.",
    )


class Costs(BaseModel):
    """A run's costs: measure what the run could only estimate."""

    reconcile: CliSubCommand[CostsReconcile] = Field(description=CostsReconcile.__doc__)


class DatasetBuild(BaseModel):
    """Build a router artifact from a pinned dataset."""

    datasets: str = Field(
        description="A dataset folder or s3://<bucket>/<prefix>; its manifest.toml pins release.toml's inputs."
    )
    datasets_manifest_sha256: str | None = Field(
        default=None, description="The sha256 the dataset's manifest.toml must have; unchecked if unset."
    )
    out: Path = Field(description="The candidate folder to write; created when missing.")
    results: str | None = Field(
        default=None,
        description="A folder or s3:// location (not inside --out) to upload candidate.json and its files to; "
        "with no index.json when the build failed.",
    )
    trained_at: date | None = Field(
        default=None, description="The training date recorded for the artifact, YYYY-MM-DD; today if unset."
    )
    release: Path = Field(default=Path("release.toml"), description="The release settings.")
    cache: Path = Field(default=Path(".cache/datasets"), description="Where an s3:// dataset is downloaded to.")


class PlanTools(DatasetBuild):
    """Which tool a request needs (search, extract, research, browse): builds tool_table.json."""


class PlanDepth(DatasetBuild):
    """One quick search or multi-step research: fits stage2.json (requires the train extra)."""


class PlanProviders(BaseModel):
    """Which provider and tier runs each tool: builds method_table.json."""

    boards: list[str] = Field(min_length=1, description="Judged board JSON files or run folders, local or s3://.")
    previous: Path | None = Field(
        default=None, description="Previous method table; defaults to WebRouter's installed table."
    )
    out: Path = Field(description="The candidate folder to write.")
    release: Path = Field(default=Path("release.toml"), description="The release settings.")
    results: str | None = Field(default=None, description="Local or s3:// destination for the completed candidate.")


class RouterBuild(BaseModel):
    """Build a file of WebRouter's data-driven router into a candidate folder. No keys; network only for s3://."""

    plan_providers: CliSubCommand[PlanProviders] = Field(description=PlanProviders.__doc__)
    plan_tools: CliSubCommand[PlanTools] = Field(description=PlanTools.__doc__)
    plan_depth: CliSubCommand[PlanDepth] = Field(description=PlanDepth.__doc__)


class RouterEval(BaseModel):
    """Score a candidate's tool table (and depth model) on labelled sets; writes router_eval.json into it. No keys."""

    candidate: Path = Field(description="A candidate folder `webench router build` wrote.")
    datasets: str = Field(
        description="A dataset folder or s3://<bucket>/<prefix>; its manifest.toml pins every file read."
    )
    datasets_manifest_sha256: str | None = Field(
        default=None, description="The sha256 the dataset's manifest.toml must have; unchecked if unset."
    )
    sets: list[str] | None = Field(
        default=None, description="More labelled files in the dataset, each scored as a set of its own."
    )
    release: Path = Field(default=Path("release.toml"), description="The release settings.")
    tool_table_release: Path | None = Field(
        default=None, description="Original build release for the tool table. Defaults to --release."
    )
    stage2_release: Path | None = Field(
        default=None, description="Original build release for the depth model. Defaults to --release."
    )
    eval_release: Path | None = Field(
        default=None, description="Read [router_eval] from this file. Defaults to --release."
    )
    cache: Path = Field(default=Path(".cache/datasets"), description="Where an s3:// dataset is downloaded to.")


class RouterE2E(BaseModel):
    """Score routing policies on a run's judged Search and Research answers: always-search, the candidate's routers,
    always-research, best per question, and a random split at each router's research share. No call is made."""

    run: Path = Field(description="A run folder with a Search and a Research config of one vendor, judged.")
    candidate: Path = Field(description="A candidate folder `webench router build` wrote.")
    release: Path = Field(default=Path("release.toml"), description="The release settings.")
    scorer_version: str | None = Field(default=None, description="Whose verdicts count, when the run has several.")
    search_config: str | None = Field(default=None, description="The pair's Search config, when the run has several.")
    research_config: str | None = Field(
        default=None, description="The pair's Research config, when the run has several."
    )
    threshold_sweep: list[float] | None = Field(
        default=None,
        description="Research thresholds to score for Router 1 offline, for example --threshold-sweep 0.5 0.6 0.7.",
    )
    out: Path | None = Field(default=None, description="Where router_e2e.json goes; the run folder when unset.")

    @model_validator(mode="after")
    def threshold_sweep_values_are_probabilities(self) -> "RouterE2E":
        """Thresholds are probabilities, not percentage points."""
        bad = [threshold for threshold in self.threshold_sweep or [] if not 0 < threshold < 1]
        if bad:
            listed = ", ".join(f"{threshold:g}" for threshold in bad)
            raise ValueError(f"--threshold-sweep values must be between 0 and 1, not {listed}")
        return self


class RouterToolChoice(BaseModel):
    """Compare Router 1's primitive choice with an assistant's own tool choice on frozen labels. No call is made."""

    candidate: Path = Field(description="A candidate folder `webench router build` wrote.")
    labels: Path = Field(
        description="JSONL rows with id, query/question, truth tool label, and optionally assistant tool."
    )
    assistant_choices: Path | None = Field(
        default=None, description="Optional JSONL rows keyed by id with the assistant's chosen tool."
    )
    release: Path = Field(default=Path("release.toml"), description="The release settings.")
    out: Path | None = Field(
        default=None, description="Where router_tool_choice.json goes; the candidate folder when unset."
    )
    seed: int = Field(default=0, description="Bootstrap seed.")
    resamples: int = Field(default=1000, ge=1, description="Bootstrap resamples.")


class RouterFreezeLabels(BaseModel):
    """Freeze search/research truth labels from a judged paired run. No call is made."""

    run: Path = Field(description="A run folder with paired Search and Research answers, judged.")
    out: Path = Field(description="JSONL rows with frozen label_validation blocks.")
    report: Path | None = Field(default=None, description="Private-safe report JSON; defaults beside --out.")
    scorer_version: str | None = Field(default=None, description="Whose verdicts count, when the run has several.")
    search_config: str | None = Field(default=None, description="The Search config, when the run has several.")
    research_config: str | None = Field(default=None, description="The Research config, when the run has several.")
    min_margin: float = Field(default=0.02, ge=0, description="Minimum quality gap on the 0-1 scale.")
    seed: int = Field(default=0, description="Recorded answer-order seed for the frozen-label audit.")


class RouterAssistantChoices(BaseModel):
    """Extract the assistant's own primitive choices from an agent/MCP run. No call is made."""

    run: Path = Field(description="An agent or harness run folder with web_call steps.")
    out: Path = Field(description="JSONL rows keyed by id with assistant_tool.")
    report: Path | None = Field(default=None, description="Private-safe report JSON; defaults beside --out.")
    config: str | None = Field(default=None, description="One agent config name, when the run has several.")


class Router(BaseModel):
    """WebRouter's data-driven router: build the files a release candidate is made of, and score them."""

    build: CliSubCommand[RouterBuild] = Field(description=RouterBuild.__doc__)
    eval: CliSubCommand[RouterEval] = Field(description=RouterEval.__doc__)
    e2e: CliSubCommand[RouterE2E] = Field(description=RouterE2E.__doc__)
    tool_choice: CliSubCommand[RouterToolChoice] = Field(description=RouterToolChoice.__doc__)
    freeze_labels: CliSubCommand[RouterFreezeLabels] = Field(description=RouterFreezeLabels.__doc__)
    assistant_choices: CliSubCommand[RouterAssistantChoices] = Field(description=RouterAssistantChoices.__doc__)


class Validate(EvidenceFlags):
    """Validate a router release: agents answer a suite on the released router, on the candidate and alone with no
    web tool; then judge, report and gate. The same command again resumes, and a later stage keeps an earlier one's
    answers."""

    stage: CliPositionalArg[Stage | Replay]
    suite: str | None = Field(
        default=None,
        description="A suite in data_sets/suites/, or a dataset folder or s3:// location with a manifest.toml: fresh "
        "test questions for every tool. Every stage but replay needs it.",
    )
    calls: str | None = Field(
        default=None,
        description="replay only: a validation folder (a folder or s3://) whose answers' web calls both builds plan "
        "again, offline. No web call, no judge, no key.",
    )
    min_tool_agreement: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="replay only: exit 1 when the share of logged calls both builds give the same tool is below "
        "this (0-1); a call either build failed to plan counts against it. Unset, replay never fails a release.",
    )
    candidate: str | None = Field(
        default=None,
        description="A candidate folder `webench router build` wrote (a folder or s3://): its files are built over "
        "the baseline. Or give --candidate-checkout.",
    )
    candidate_checkout: Path | None = Field(
        default=None, description="Or a WebRouter checkout at the candidate's commit, nothing uncommitted."
    )
    candidate_release: str | None = Field(
        default=None, description="With --candidate-checkout: the router release it logs, e.g. 0.2.0."
    )
    baseline: str | None = Field(
        default=None, description="The released WebRouter compared against, e.g. 0.18.0; the latest on PyPI if unset."
    )
    allow_identical: bool = Field(
        default=False, description="Run a candidate whose files are the baseline's own, as an A/A check."
    )
    results: str | None = Field(
        default=None, description="A folder or s3:// location to upload the run folder to (worker logs aside)."
    )
    cache: Path = Field(default=Path(".cache"), description="Where the baseline, candidate and datasets are kept.")
    models: list[str] | None = Field(
        default=None, description="Only these models of agent_configs.toml; all of them if unset."
    )
    name: str | None = Field(default=None, description="replay only: a label on the replay folder's name.")
    out: str | None = Field(
        default=None,
        description="Every stage but replay: the validation folder; runs/validation/<suite>-<hash> if unset. The "
        "same --out again resumes it.",
    )
    release: Path | None = Field(
        default=None,
        description="The release file for the stage's spend cap and gate thresholds; the repo's release.toml if unset.",
    )
    max_usd: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Stop asking new questions once this much is spent (USD, above 0), when it is below the "
        "stage's cap in the release file; that cap if unset.",
    )
    answers_only: bool = Field(default=False, description="Don't judge yet; the same command later judges.")
    dry_run: bool = Field(
        default=False,
        description="Build the candidate and show what the stage would ask and its cost bound; no paid call.",
    )


class ReleaseRun(BaseModel):
    """Build a router candidate, score it, and run the validate pilot and gate, all in one folder. The same command
    again resumes it. A candidate that is the baseline but for its training date stops free, as unchanged."""

    datasets: str = Field(
        description="The training dataset: a folder or s3://<bucket>/<prefix>; its manifest.toml pins every file read."
    )
    datasets_manifest_sha256: str | None = Field(
        default=None, description="The sha256 the dataset's manifest.toml must have; unchecked if unset."
    )
    suite: str = Field(
        description="The pilot's questions: a suite in data_sets/suites/, or a dataset folder or s3:// location."
    )
    out: str = Field(description="The run's local folder; the same --out again resumes it.")
    depth: bool = Field(default=False, description="Build the depth model too (requires the train extra).")
    boards: list[str] | None = Field(
        default=None,
        description="Judged board JSON files or run folders, local or s3://: build the provider table too.",
    )
    benchmark: str | None = Field(
        default=None,
        description="A finished `release benchmark` folder: build the provider table from its boards (not with "
        "--boards).",
    )
    baseline: str | None = Field(
        default=None, description="The released WebRouter compared against, e.g. 0.18.0; the latest on PyPI if unset."
    )
    models: list[str] | None = Field(
        default=None, description="Only these models of agent_configs.toml; all of them if unset."
    )
    release: Path | None = Field(default=None, description="The release settings; the repo's release.toml if unset.")
    max_usd: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Stop asking new questions once the pilot's own questions cost this much, answers and judging "
        "over every attempt (USD, above 0), when it is below the pilot's cap in the release file; that cap if "
        "unset.",
    )
    results: str | None = Field(
        default=None, description="A folder or s3:// location to upload the run's folder to (worker logs aside)."
    )
    cache: Path = Field(default=Path(".cache"), description="Where the baseline, candidate and datasets are kept.")
    dry_run: bool = Field(
        default=False, description="Build and score the candidate, and show what the pilot would ask; no paid call."
    )


class ReleaseReport(BaseModel):
    """Write release_result.json and run_report.json again over every validation stage in a release run's folder:
    passed only when every stage through full passed. Asks and spends nothing."""

    out: str = Field(description="The release run's local folder, as given to webench release run --out.")
    results: str | None = Field(
        default=None, description="A folder or s3:// location to upload the run's folder to (worker logs aside)."
    )


class ReleaseBenchmark(BaseModel):
    """Ask, judge and board each tool's suite ([benchmark] in the release file) on every vendor config, in one folder:
    the boards the provider table trains on. The same command again resumes it and pays for no answer twice."""

    out: str = Field(description="The benchmark's local folder; the same --out again resumes it.")
    max_usd: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Most to spend on answers and judging together (USD, above 0); a run whose estimate doesn't fit "
        "is refused before any call.",
    )
    reserve_usd: float = Field(
        default=0,
        ge=0,
        allow_inf_nan=False,
        description="Keep this much of --max-usd unspent, for what runs after the benchmark (USD).",
    )
    release: Path | None = Field(default=None, description="The release settings; the repo's release.toml if unset.")
    results: str | None = Field(
        default=None, description="A folder or s3:// location to upload the folder to (logs and locks aside)."
    )
    limit: int = Field(
        default=0,
        ge=0,
        description="Only the first N questions of each suite (0: all): a sample whose boards never train the "
        "provider table. A folder keeps the limit it started with.",
    )
    workers: int = Field(default=16, gt=0, description="Answers judged at once.")
    check_keys: bool = Field(
        default=False,
        description="Search once on each vendor first (a fraction of a cent each): a key the vendor refuses is NO, "
        "and a paid run stops before any answer.",
    )
    skip_vendors: list[str] | None = Field(
        default=None,
        description="Leave these vendors' configs out of every suite, e.g. linkup,brave: a sample can then run while "
        "a vendor's key is refused. Only with --limit.",
    )
    datasets: str | None = Field(
        default=None,
        description="A dataset location (a folder or s3:// prefix) with a folder per suite of release.toml, e.g. "
        "<location>/v2-search; the suites are read from there.",
    )
    dry_run: bool = Field(
        default=False,
        description="Show what is still to ask and judge, its estimate and the checks; no paid call but --check-keys'.",
    )


class ReleaseGroup(BaseModel):
    """A router release, from training data to a gate."""

    run: CliSubCommand[ReleaseRun] = Field(description=ReleaseRun.__doc__)
    report: CliSubCommand[ReleaseReport] = Field(description=ReleaseReport.__doc__)
    benchmark: CliSubCommand[ReleaseBenchmark] = Field(description=ReleaseBenchmark.__doc__)


class SiteExport(BaseModel):
    """Write a site's webbench.json from a run's judged boards: values only. Each board replaces its tool's rows;
    every other tool and the page's text are copied from --base. Rows come from vendor_configs.toml's site entries."""

    board: list[str] = Field(
        min_length=1,
        description="tool=path, once per tool: a board.json, or a judged run folder to board over --ids and the "
        "configs the site shows (search=runs/v3/x).",
    )
    ids: Path | None = Field(
        default=None,
        description="The site's prompt ids (a CSV with an id column; a tool column, when present, picks each "
        "tool's). Needed for a run folder.",
    )
    base: Path = Field(description="The site's current webbench.json.")
    out: Path = Field(description="Where to write the new webbench.json; may be --base itself.")
    run_date: date = Field(description="The day the run ran, YYYY-MM-DD: the site's frozen_at.")


class Site(BaseModel):
    """Site data from a run's results."""

    export: CliSubCommand[SiteExport] = Field(description=SiteExport.__doc__)


class CheckFlags(BaseModel):
    """What every judge check takes: a spend cap, a dry run and how many calls at once."""

    max_usd: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Stop starting calls once this much known spend is reached (USD, above 0); no cap if unset.",
    )
    dry_run: bool = Field(
        default=False, description="Show the calls the check would make and their cost, and make none."
    )
    workers: int = Field(default=8, ge=1, description="Calls at once.")


class Pairwise(CheckFlags):
    """For each prompt with a vendor's low and high answer both scored, a model of a family that wrote neither picks
    the better side by side; its picks set against the judge's scores, with a sign test."""

    run: Path
    model: str = Field(default=pairwise.DEFAULT_MODEL, description="The comparer, as vendor/model (litellm).")
    seed: int = Field(default=0, description="The seed that sets each pair's A/B order.")
    both_orders: bool = Field(
        default=False, description="Also ask each pair the other way round; only picks both orders agree on count."
    )
    scorer_version: str | None = Field(default=None, description="Whose scores; needed only when the run has several.")


class ClosedBook(EvidenceFlags, CheckFlags):
    """A strong model answers a suite with no web access, and the judge scores it: the share answered well per
    source is the memorisation rate. The answers are a run folder of their own."""

    suite: str = Field(
        description="A suite in data_sets/suites/, a path to one, or a dataset folder or s3:// location."
    )
    model: str = Field(default=closed_book.DEFAULT_MODEL, description="The model, as vendor/model (litellm).")
    split: Literal["pick", "test"] = Field(default="test", description="Which split of the suite.")
    limit: int = Field(default=0, ge=0, description="Only the first N prompts (0: all).")
    name: str | None = Field(default=None, description="A label on the folder name, for a second run of one suite.")


class PlantedErrors(EvidenceFlags, CheckFlags):
    """Plant known errors in good answers (a changed number, date or name; links removed; half cut) and judge the
    copies apart: the judge's score must drop. The kind ``control`` is an unchanged copy: the drop to read the others
    against."""

    run: Path
    size: int = Field(default=planted_errors.DEFAULT_SIZE, gt=0, description="How many good answers to copy.")
    seed: int = Field(default=0, description="The seed that picks them and draws each error.")
    kinds: list[planted_errors.Kind] | None = Field(
        default=None, description="Which errors to plant; number, date and name if unset."
    )


class JudgeCheck(BaseModel):
    """Check the judge: side by side, closed-book, planted errors. Each writes
    <run>/checks/<check>.json and .md, and resumes when run again."""

    pairwise: CliSubCommand[Pairwise] = Field(description=Pairwise.__doc__)
    closed_book: CliSubCommand[ClosedBook] = Field(description=ClosedBook.__doc__)
    planted_errors: CliSubCommand[PlantedErrors] = Field(description=PlantedErrors.__doc__)


class WebenchCliSource(CliSettingsSource[Any]):
    def prepare_field_value(self, field_name: str, field: FieldInfo, value: Any, value_is_complex: bool) -> Any:
        parsed = super().prepare_field_value(field_name, field, value, value_is_complex)
        if field_name == "check" and isinstance(parsed, dict):
            # The CLI source marks its null token with a str subclass before turning it into None.
            # Check options take literal tokens. Let each field validate the original text.
            return {key: str(token) if isinstance(token, str) else token for key, token in parsed.items()}
        return parsed


class AgentRun(BaseModel):
    """Run one model on one arm over a suite's test questions and judge the answers unless --answers-only. The same
    command again resumes that folder."""

    model: str = Field(description="A model in agent_configs.toml.")
    arm: str = Field(
        description="alone, native or webrouter; with --harness: nimble-mcp, webrouter-mcp or webrouter-nimble-only."
    )
    suite: str = Field(
        description="A suite in data_sets/suites/, or a dataset folder or s3:// location with a manifest.toml."
    )
    webrouter: str | None = Field(default=None, description="The webrouter arm's build, e.g. webrouter[all]==0.18.0.")
    release: str | None = Field(default=None, description="The router release that build logs. With --webrouter.")
    limit: int = Field(default=0, ge=0, description="Only the first N test questions (0: all).")
    dry_run: bool = Field(
        default=False,
        description="Show the one config and how many questions, and check the judge keys unless --answers-only "
        "(exit 1 if any is missing); no paid call.",
    )
    answers_only: bool = Field(default=False, description="Ask only; run again without it to judge.")
    harness: Literal["claude-code", "codex"] | None = Field(
        default=None,
        description="Answer with a coding-agent CLI instead of the agent loop: claude-code (claude -p) or codex "
        "(codex exec), each in a clean config home, with the --arm MCP server as its only web access. Then --arm is "
        "nimble-mcp, webrouter-mcp or webrouter-nimble-only, and --webrouter/--release name the WebRouter build that "
        "runs the server and prices every call.",
    )
    cost_budget: Literal["none", "enforced", "told"] = Field(
        default="none",
        description="With --harness: a web budget per question. enforced: a call that doesn't fit is refused. told: "
        "enforced, and the prompt states it. Needs --budgets-from on a new run.",
    )
    time_budget: Literal["none", "told"] = Field(
        default="none",
        description="With --harness: a time budget per question, stated in the prompt; a run is stopped at "
        "time_cap_x times it (set in harness_configs.toml) and counts as no answer. Needs --budgets-from on a new run.",
    )
    budgets_from: Path | None = Field(
        default=None,
        description="With a budget: the reference run folder whose no-budget nimble-mcp answers set the typical web "
        "spend (mean) and time (median). The draw is kept in the run's budgets.json; a resume reads it back.",
    )
    time_budgets_from: Path | None = Field(
        default=None,
        description="With a budget: the reference run folder whose cost-told nimble-mcp answers (else its no-budget "
        "ones), whatever their status, set the typical time (median). Default: --budgets-from.",
    )
    budgets_ids: list[str] | None = Field(
        default=None,
        description="With a budget: only these prompt ids (comma-separated) of --budgets-from set the typical web "
        "spend; the typical time counts every answer.",
    )
    cost_budgets_file: Path | None = Field(
        default=None,
        description="With a budget: a cost budget file (typical_usd, seed, budgets by question id) used as it is "
        "instead of a draw from --budgets-from.",
    )
    time_budgets_file: Path | None = Field(
        default=None,
        description="With a budget: a time budget file (typical_s, seed, budgets by question id) used as it is "
        "instead of a draw from a reference run.",
    )
    codex_auth: Path | None = Field(
        default=None,
        description="With --harness codex: a Codex login file (auth.json), copied into each clean home and never into "
        "the run folder. Its answers' model cost is unknown; --max-usd then counts their web spend only.",
    )
    max_usd: float | None = Field(
        default=None,
        gt=0,
        description="With --harness: stop asking new questions once this much (model + web) is spent.",
    )
    concurrency: int = Field(default=4, ge=1, description="With --harness: questions answered at once.")
    retry_failed: bool = Field(
        default=False,
        description="With --harness: also ask again questions whose run failed. A run stopped at its time limit or "
        "that reached past its MCP server is never asked again.",
    )
    ids: list[str] | None = Field(default=None, description="Only these prompt ids (comma-separated), before --limit.")
    name: str | None = Field(default=None, description="With --harness: a name appended to the run folder.")
    skip_provider_check: bool = Field(
        default=False,
        description="With --harness on a WebRouter arm: ask without first making one small call to each backend "
        "the build's router can pick (it bills research and browse job submissions).",
    )

    @model_validator(mode="after")
    def harness_flags_need_harness(self) -> "AgentRun":
        """The agent loop would ignore these flags: ``--ids`` would still ask, and pay for, the whole split."""
        if self.harness is None and (given := sorted(self.model_fields_set & HARNESS_ONLY_FLAGS)):
            flags = ", ".join(f"--{name.replace('_', '-')}" for name in given)
            raise ValueError(f"{flags} only work with --harness; drop them or pass --harness")
        return self

    @model_validator(mode="after")
    def harness_arm_is_a_server(self) -> "AgentRun":
        if self.harness is not None and self.arm not in get_args(Server):
            servers = ", ".join(get_args(Server))
            raise ValueError(f"--arm {self.arm} isn't a harness arm: with --harness it is one of {servers}")
        return self


HARNESS_ONLY_FLAGS = frozenset(
    {
        "ids",
        "name",
        "max_usd",
        "concurrency",
        "retry_failed",
        "cost_budget",
        "time_budget",
        "budgets_from",
        "time_budgets_from",
        "budgets_ids",
        "cost_budgets_file",
        "time_budgets_file",
        "codex_auth",
        "skip_provider_check",
    }
)
"""The ``agent`` flags only ``--harness`` reads."""


def _decoded(given: list[str] | None) -> list[str] | None:
    """Each name as it was typed: the command line percent-encodes them (``join_lists``)."""
    return given and [unquote(name).strip() for name in given]


def _names_something(given: list[str] | None) -> list[str] | None:
    """``--tests ","`` must not count as left out: it would check less."""
    if given is not None and not any(part.strip(" ,") for part in given):
        raise ValueError("it names nothing")
    return given


class QuestionSource(BaseModel):
    """Which questions a command is about."""

    questions: list[str] | None = Field(
        default=None,
        description="A run folder (the questions it answered), a .jsonl question file, or a suite, dataset folder or "
        "s3:// location; several count as one list.",
    )
    split: str | None = Field(default=None, description="Only the questions of this split.")
    ids: list[Path] | None = Field(default=None, description="Only the question ids in these CSVs (an id column).")

    decoded = field_validator("subject", "tests", check_fields=False)(_decoded)
    names_something = field_validator("questions", "subject", "tests", check_fields=False)(_names_something)


class QuestionsRecord(QuestionSource):
    """Add one use of a list of questions to a register: ids and hashes, never a question's text."""

    # By its alias here and below: ``register`` itself is a method of every pydantic model's class.
    register_file: str = Field(alias="register", description="The register, a JSONL file; its first use starts it.")
    use: Use = Field(
        description="built: they chose, fitted or tuned the subject. tested: they measured it. read: their results "
        "were looked at. closed: nobody may ask, count or tune on them."
    )
    subject: list[str] = Field(description="What they built, tested or were read for; for a closed set, its name.")
    on: date | None = Field(default=None, description="The day of the use, YYYY-MM-DD; today if unset.")
    none_because: str | None = Field(
        default=None, min_length=1, description="With --use built, instead of --questions: why no question built it."
    )
    note: str | None = Field(default=None, description="Anything a reader should know, e.g. used by mistake.")

    @model_validator(mode="after")
    def questions_or_the_reason_for_none(self) -> "QuestionsRecord":
        if bool(self.questions) == bool(self.none_because) or (self.none_because and self.use != "built"):
            raise ValueError("give --questions, or with --use built --none-because <why no question built it>")
        return self


class QuestionsCheck(QuestionSource):
    """Compare questions with every use in a register, by id, wording and source page. Exits 1 when one is invalid:
    it built what is tested, or is closed."""

    questions: list[str] = Field(description=QuestionSource.model_fields["questions"].description)
    register_file: str = Field(alias="register", description="The register, a JSONL file.")
    tests: list[str] | None = Field(
        default=None,
        description="The subjects these questions are about to test, as the register names them. Without it only "
        "closed questions are refused: for questions that train, or whose results are counted.",
    )
    out: str | None = Field(default=None, description="Also write every match to this JSON file.")


class QuestionsReady(BaseModel):
    """Whether a finished set may be used: no repeats, checked by a second pair of eyes, answers that still hold, hard
    enough, and mixed like real use (AGENTS.md, 'Is a question set ready?'). Shows ids only. Exits 1 when it isn't."""

    questions: Path = Field(description="The finished set, a .jsonl file.")
    register_file: str = Field(alias="register", description="The register, a JSONL file.")
    limits: Path = Field(description="What the set has to meet, a TOML file.")
    use_on: date = Field(description="The day the questions will be asked, YYYY-MM-DD.")
    tests: list[str] | None = Field(
        default=None, description="The subjects the set is about to test, as the register names them."
    )
    out: str | None = Field(default=None, description="Also write the result to this JSON file.")

    decoded = field_validator("tests")(_decoded)
    names_something = field_validator("tests")(_names_something)


class QuestionsUses(BaseModel):
    """List a register's uses, one line each."""

    register_file: str = Field(alias="register", description="The register, a JSONL file.")


class Questions(BaseModel):
    """Which questions were used for what, and whether a planned use overlaps an earlier one."""

    record: CliSubCommand[QuestionsRecord] = Field(description=QuestionsRecord.__doc__)
    check: CliSubCommand[QuestionsCheck] = Field(description=QuestionsCheck.__doc__)
    ready: CliSubCommand[QuestionsReady] = Field(description=QuestionsReady.__doc__)
    uses: CliSubCommand[QuestionsUses] = Field(description=QuestionsUses.__doc__)


class Webench(BaseSettings):
    """webench: run and judge the WebBench benchmark."""

    model_config = SettingsConfigDict(
        cli_parse_args=True,
        cli_prog_name="webench",
        cli_kebab_case=True,
        cli_implicit_flags=True,
        cli_hide_none_type=True,
        env_prefix="WEBENCH_",
        env_ignore_empty=True,
        extra="ignore",
    )

    datasets: CliSubCommand[Datasets] = Field(description=Datasets.__doc__)
    questions: CliSubCommand[Questions] = Field(description=Questions.__doc__)
    run: CliSubCommand[Run] = Field(description=Run.__doc__)
    judge: CliSubCommand[Judge] = Field(description=Judge.__doc__)
    board: CliSubCommand[Board] = Field(description=Board.__doc__)
    summary: CliSubCommand[Summary] = Field(description=Summary.__doc__)
    check: CliSubCommand[Check] = Field(description=Check.__doc__)
    costs: CliSubCommand[Costs] = Field(description=Costs.__doc__)
    router: CliSubCommand[Router] = Field(description=Router.__doc__)
    judge_check: CliSubCommand[JudgeCheck] = Field(description=JudgeCheck.__doc__)
    # Named by its alias: ``validate`` itself is a method of every pydantic model.
    validation: CliSubCommand[Validate] = Field(alias="validate", description=Validate.__doc__)
    agent: CliSubCommand[AgentRun] = Field(description=AgentRun.__doc__)
    release: CliSubCommand[ReleaseGroup] = Field(description=ReleaseGroup.__doc__)
    site: CliSubCommand[Site] = Field(description=Site.__doc__)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            WebenchCliSource(settings_cls, case_sensitive=False),
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
        )
