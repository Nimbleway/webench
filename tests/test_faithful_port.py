"""The public use-case benchmark as the old one ran it: each vendor's own request, the job's tier, and the prices of
tiers WebRouter doesn't price."""

from collections.abc import Collection
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.fixtures import T0, WRITER, FakeClock, FakeSleeper, FakeWriter, config, manifest, prompt, prompts, response
from tests.judge_fakes import FakeJudge, vendor_of, write_run
from tests.judge_fakes import scorer as judge_scorer
from tests.runner_fakes import (
    FakeHistory,
    FakeKeys,
    FakePrices,
    FakeTool,
    FakeVendor,
    MemoryRawIndex,
    MemorySink,
    out_of_credit,
    plan_for,
    run_paths,
    run_plan,
)
from tests.vendor_fakes import FakeRouter, ctx, research_response
from webench import api, datasets
from webench import config as config_module
from webench.api.models import RunRequest
from webench.api.setup import run_setup
from webench.compare import default_pairs
from webench.config import VendorConfig
from webench.dry_run.report import dry_run
from webench.errors import InvalidTierHint, NoTierHint, TierHintMismatch, VendorKeysMissing
from webench.hashing import file_sha256, vendor_config_hash
from webench.report.summary import render_summary
from webench.runner.limits import Limits
from webench.runner.plan import PlannedCalls, Selection, VendorCall, planned_calls
from webench.runner.run import run_calls
from webench.scoring.protocol import ScoreItem
from webench.scoring.run import score_run
from webench.scoring.web_evals import to_judge_input
from webench.store import RunFolder, read_manifest
from webench.store.folder import manifest_entries, open_run
from webench.tools.research import ResearchTool
from webench.vendors.prices import price_for
from webench.vendors.research_request import research_request, strict_schema
from webench.vendors.webrouter import research_output

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = {
    "type": "object",
    "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}}}}},
}


ULTRA2X = VendorConfig(
    vendor="parallel",
    tool="research",
    tier="high",
    variant="ultra2x",
    params={"provider_options": {"processor": "ultra2x"}},
)


class Recording(FakeWriter):
    """An answer writer that keeps the prompt text of every answer it writes in ``written``."""

    def __init__(self, written: list[str]) -> None:
        super().__init__()
        self.written = written

    async def write(self, prompt: Any, results_text: str) -> Any:
        self.written.append(prompt.text)
        return await super().write(prompt, results_text)


def _job(prompt_id: str = "uc:j:1", *, use_case: str = "research", tier_hint: str | None = None) -> Any:
    return prompt(
        prompt_id,
        text="INSTRUCTIONS\n\nTask: TASK\n\nReturn only JSON matching this output schema:\n{...}",
        instructions="INSTRUCTIONS",
        task="TASK",
        output_schema=SCHEMA,
        use_case=use_case,
        tier_hint=tier_hint,
        reference_date="2026-11-03",
    )


def test_nimble_gets_the_task_with_the_instructions_as_its_skill_and_the_schema() -> None:
    query, params = research_request(config("nimble.research@high", effort="high"), _job())
    assert query == "TASK"  # no date line: the instructions carry the date
    assert params == {"effort": "high", "output_schema": SCHEMA, "provider_options": {"skill": "INSTRUCTIONS"}}


def test_nimble_runs_another_use_case_on_an_agent_of_its_own() -> None:
    _, params = research_request(config("nimble.research@high"), _job(use_case="dataset_building"))
    assert params["provider_options"] == {
        "skill": "INSTRUCTIONS",
        "use_case": "dataset_building",
        "agent_name": "webench-dataset_building",
    }


def test_parallel_gets_instructions_and_task_with_a_strict_schema() -> None:
    query, params = research_request(ULTRA2X, _job())
    assert query == "INSTRUCTIONS\n\nTask: TASK\n\nReturn JSON matching the output schema."
    assert params == {"provider_options": {"processor": "ultra2x"}, "output_schema": strict_schema(SCHEMA)}


def test_strict_schema_requires_every_property_and_refuses_others() -> None:
    strict = strict_schema(SCHEMA)
    row = strict["properties"]["rows"]["items"]
    assert (strict["required"], strict["additionalProperties"]) == (["rows"], False)
    assert (row["required"], row["additionalProperties"]) == (["name"], False)
    assert "required" not in SCHEMA  # the job's schema itself is untouched


@pytest.mark.parametrize(
    ("vendor_config", "asked"),
    [
        ("you.research@high", _job()),  # a vendor the old benchmark didn't call
        ("nimble.research@high", prompt("r1", text="Compare A and B.", reference_date="2026-11-03")),  # not a job
    ],
)
def test_everything_else_is_asked_as_before(vendor_config: str, asked: Any) -> None:
    query, params = research_request(config(vendor_config, effort="high"), asked)
    assert (query, params) == (asked.asked_text(), {"effort": "high"})


async def test_the_research_tool_submits_the_vendors_own_request() -> None:
    router = FakeRouter(research_returns=research_response())
    await ResearchTool(ctx(router=router)).call(config("nimble.research@medium", effort="medium"), _job())
    _, query, sent = router.calls[0]
    assert query == "TASK"
    assert sent["output_schema"] == SCHEMA and sent["provider_options"] == {"skill": "INSTRUCTIONS"}


def test_a_config_variant_is_part_of_its_name() -> None:
    assert config("parallel.research@high").name == "parallel.research@high"
    variant = VendorConfig(vendor="parallel", tool="research", tier="high", variant="ultra2x")
    assert variant.name == "parallel.research@high.ultra2x"
    with pytest.raises(ValueError):
        VendorConfig(vendor="parallel", tool="research", tier="high", variant="ultra.2x")


def test_a_config_price_wins_over_webrouters_table_and_its_estimate() -> None:
    priced = VendorConfig(vendor="parallel", tool="research", tier="high", variant="ultra2x", price_usd=0.6)
    response = SimpleNamespace(
        answer="x", structured=None, citations=[], raw=None, cost_usd=0.025, cost_source="estimated", request_id="r"
    )
    output = research_output(priced, response, started=0.0, sent=priced.params)
    assert (output.cost_usd, output.cost_source) == (0.6, "estimated")
    reported = research_output(
        priced, SimpleNamespace(**{**vars(response), "cost_source": "reported"}), 0.0, sent=priced.params
    )
    assert (reported.cost_usd, reported.cost_source) == (0.025, "reported")  # a cost the vendor reported stands


def test_tier_hint_asks_each_prompt_only_of_its_tiers_configs(tmp_path: Path) -> None:
    medium, high = config("nimble.research@medium"), config("nimble.research@high")
    asked = [_job("uc:a:1", tier_hint="medium"), _job("uc:b:1", tier_hint="high"), *prompts(1, "research")]
    sink, paths = MemorySink(), run_paths(tmp_path)

    def plan(tier_hint: dict[str, frozenset[str]]) -> list[tuple[str, str]]:
        planned = planned_calls(
            paths,
            asked,
            finals=sink.finals(),
            selection=Selection(tool="research", tier_hint=tier_hint),
            configs=[medium, high],
            raw_index=MemoryRawIndex(sink),
            answer_writer=WRITER,
        )
        assert {key[0] for key in planned.asked} == {call.prompt.id for call in planned.calls}
        return [(call.prompt.id, call.config.name) for call in planned.calls]

    tiers = {"medium": frozenset({medium.name}), "high": frozenset({high.name})}
    assert plan(tiers) == [
        ("uc:a:1", medium.name),
        ("uc:b:1", high.name),
        ("r1", medium.name),  # no tier_hint: every config
        ("r1", high.name),
    ]
    assert len(plan({})) == 6


def test_the_public_suite_tiers_are_the_old_benchmarks_price_matched_configs() -> None:
    suite = datasets.load_suite("public-use-cases")
    configs = config_module.load_vendor_configs(ROOT / "vendor_configs.toml")
    pro, ultra2x = configs.by_name("parallel.research@high"), configs.by_name("parallel.research@high.ultra2x")
    assert suite.tier_hint == {
        "medium": {"nimble.research@medium", pro.name},
        "high": {"nimble.research@high", ultra2x.name},
    }
    assert ultra2x.params == {"provider_options": {"processor": "ultra2x"}} and ultra2x.price_usd == 0.6
    prompt_tiers = {p.category: p.tier_hint for p in datasets.load_prompts(suite)}
    assert prompt_tiers["fin_grounded_answer"] == "medium" and prompt_tiers["fin_due_diligence"] == "high"


HIGH_PROMPT = '{"id": "a", "tool": "research", "query": "Q", "split": "test", "tier_hint": "high"}\n'
UNTIERED_PROMPT = '{"id": "b", "tool": "research", "query": "Q", "split": "test"}\n'


def _suite_with_tiers(tmp_path: Path, table: str, prompts: str = HIGH_PROMPT) -> Path:
    data_sets = tmp_path / "data_sets"
    (data_sets / "suites").mkdir(parents=True)
    (data_sets / "q").mkdir()
    questions = data_sets / "q" / "q.jsonl"
    questions.write_text(prompts)
    (data_sets / "q" / "q.toml").write_text(
        f'source = "q.jsonl"\nsha256 = "{file_sha256(questions)}"\ntools = ["research"]\n'
    )
    (data_sets / "suites" / "s.toml").write_text(f'name = "s"\nmanifests = ["q/q.toml"]\n{table}')
    return data_sets


def test_a_tier_hint_table_names_tiers_and_config_lists(tmp_path: Path) -> None:
    with pytest.raises(InvalidTierHint, match="huge isn't a tier"):
        datasets.load_suite("s", data_sets=_suite_with_tiers(tmp_path / "a", '[tier_hint]\nhuge = ["x"]\n'))
    with pytest.raises(InvalidTierHint, match="list of vendor config names"):
        datasets.load_suite("s", data_sets=_suite_with_tiers(tmp_path / "b", '[tier_hint]\nhigh = "x"\n'))


def _request(**fields: Any) -> RunRequest:
    return RunRequest(tool="research", suite="s", vendor_configs=["nimble.research@high"], tier_hint=True, **fields)


def _files(tmp_path: Path, table: str, prompts: str = HIGH_PROMPT) -> None:
    _suite_with_tiers(tmp_path, table, prompts)
    (tmp_path / "vendor_configs.toml").write_text((ROOT / "vendor_configs.toml").read_text())
    (tmp_path / "runs").mkdir()


def _setup(tmp_path: Path, table: str) -> Any:
    _files(tmp_path, table)
    return run_setup(tmp_path, _request(), env=None)


def test_tier_hint_needs_the_suites_table_and_known_configs(tmp_path: Path) -> None:
    with pytest.raises(NoTierHint):
        _setup(tmp_path / "none", "")
    with pytest.raises(InvalidTierHint, match=r"parallel\.research@ultra isn't a research vendor config"):
        _setup(tmp_path / "bad", '[tier_hint]\nhigh = ["parallel.research@ultra"]\n')
    with pytest.raises(InvalidTierHint, match=r"nimble\.search@high isn't a research vendor config"):
        _setup(tmp_path / "tool", '[tier_hint]\nhigh = ["nimble.search@high"]\n')
    with pytest.raises(InvalidTierHint, match="has no high: its prompts would never run"):
        _setup(tmp_path / "no-tier", '[tier_hint]\nmedium = ["nimble.research@medium"]\n')
    # only the prompts the run asks count: the high prompt is in the test split, not pick
    _files(tmp_path / "unasked", '[tier_hint]\nmedium = ["nimble.research@medium"]\n')
    assert run_setup(tmp_path / "unasked", _request(split="pick"), env=None).selection.tier_hint
    table = '[tier_hint]\nhigh = ["nimble.research@high"]\n'
    assert _setup(tmp_path / "ok", table).selection.tier_hint == {"high": {"nimble.research@high"}}


def test_a_resume_keeps_tier_hint(tmp_path: Path) -> None:
    """run.json records the table --tier-hint asked by, so `run --run <folder>` without the flag still asks each
    prompt at its tier, by that table even when the suite's has changed since."""
    table = '[tier_hint]\nhigh = ["nimble.research@high"]\n'
    setup = _setup(tmp_path, table)
    writer = setup.configs.answer_writer
    args: dict[str, Any] = {"prompts": setup.prompts, "answer_writer": writer, "versions": {}, "clock": FakeClock()}
    asked_by = {"high": frozenset({"nimble.research@high"})}
    open_run(setup.run_dir, setup.suite, configs=setup.selected, tier_hint=asked_by, **args)
    more = [*setup.selected, setup.configs.by_name("parallel.research@high")]
    open_run(setup.run_dir, setup.suite, configs=more, **args)  # a later run without it, adding a config, keeps it
    recorded = read_manifest(RunFolder(setup.run_dir))
    assert recorded.tier_hint_asked() == asked_by  # the table it asked by, for its boards
    suite_toml = tmp_path / "data_sets" / "suites" / "s.toml"
    suite_toml.write_text(suite_toml.read_text().replace("nimble.research@high", "parallel.research@high"))
    resumed = run_setup(tmp_path, RunRequest(tool="research", run=setup.run_dir), env=None)
    assert resumed.selection.tier_hint == asked_by
    again = run_setup(tmp_path, RunRequest(tool="research", suite="s", tier_hint=True), env=None)  # by its suite
    assert again.run_dir == setup.run_dir and again.selection.tier_hint == asked_by


def test_a_tier_hint_run_and_an_every_config_run_never_share_a_folder(tmp_path: Path) -> None:
    """Both have the suite's run hash; a plain run of the suite (even under a new --name) isn't routed into the
    --tier-hint folder and planned by its table, and a folder named for a run of the other kind is refused, so
    neither changes how the other is planned."""
    setup = _setup(tmp_path, '[tier_hint]\nhigh = ["nimble.research@high"]\n')
    args: dict[str, Any] = {"answer_writer": setup.configs.answer_writer, "versions": {}, "clock": FakeClock()}
    open_run(
        setup.run_dir,
        setup.suite,
        prompts=setup.prompts,
        configs=setup.selected,
        tier_hint=setup.selection.tier_hint,
        **args,
    )
    assert setup.run_dir.name.endswith("-tier-hint")

    def plain(**fields: Any) -> Any:
        return run_setup(tmp_path, RunRequest(tool="research", suite="s", **fields), env=None)

    for every in (plain(), plain(name="all")):
        assert every.run_dir != setup.run_dir and every.selection.tier_hint == {}
    every = plain(name="all")
    open_run(every.run_dir, every.suite, prompts=every.prompts, configs=every.selected, **args)
    assert plain().run_dir == every.run_dir  # an unnamed plain run finds the plain folder, not the tier-hint one
    assert run_setup(tmp_path, _request(), env=None).run_dir == setup.run_dir
    assert read_manifest(RunFolder(every.run_dir)).tier_hint_table == {}
    with pytest.raises(TierHintMismatch, match="ran with --tier-hint"):  # naming the tier-hint folder, without it
        plain(name=setup.run_dir.name.split("-", 2)[-1])
    with pytest.raises(TierHintMismatch, match="is a run of every config"):  # --tier-hint into the plain folder
        run_setup(tmp_path, _request(name="all"), env=None)
    assert read_manifest(RunFolder(every.run_dir)).tier_hint_table == {}
    # --run resumes the tier-hint folder as it ran, flag or not
    resumed = run_setup(tmp_path, RunRequest(tool="research", run=setup.run_dir), env=None)
    assert resumed.selection.tier_hint == setup.selection.tier_hint
    with pytest.raises(TierHintMismatch, match="is a run of every config"):  # and never turns a plain one into one
        run_setup(tmp_path, RunRequest(tool="research", run=every.run_dir, tier_hint=True), env=None)


def test_two_configs_of_one_tier_are_not_compared_as_lower_and_higher() -> None:
    pro = config("parallel.research@high")
    low = config("parallel.research@low")
    run = manifest().model_copy(update={"vendor_configs": manifest_entries([pro, ULTRA2X, low], WRITER)})
    h = {c.name: vendor_config_hash(c, WRITER) for c in (pro, ULTRA2X, low)}
    assert sorted(default_pairs(run)) == sorted([(h[low.name], h[pro.name]), (h[low.name], h[ULTRA2X.name])])


def test_a_job_sent_with_provider_options_still_gets_its_tiers_list_price() -> None:
    """WebRouter won't estimate a call carrying provider_options; Nimble's skill doesn't change the bill, so the
    config's list price is the estimate. A config that sets provider_options itself isn't guessed at."""
    response = SimpleNamespace(**{**vars(research_response()), "cost_usd": None, "cost_source": None})
    nimble = config("nimble.research@high", effort="high")
    _, sent = research_request(nimble, prompt("uc:j:1", text="Q", instructions="I", task="T", output_schema=SCHEMA))
    output = research_output(nimble, response, started=0.0, sent=sent)
    assert (output.cost_usd, output.cost_source) == (price_for(nimble), "estimated") and output.cost_usd
    own = VendorConfig(vendor="parallel", tool="research", tier="high", params={"provider_options": {"processor": "x"}})
    assert research_output(own, response, started=0.0, sent=own.params).cost_usd is None


def test_a_research_call_sent_without_added_options_keeps_webrouters_missing_cost() -> None:
    """Only a job request's added provider_options earn the list-price stopgap: any other research call WebRouter
    returns without a cost (an Exa or You.com run on another suite) stays unpriced, as before."""
    response = SimpleNamespace(**{**vars(research_response()), "cost_usd": None, "cost_source": None})
    plain = config("nimble.research@high", effort="high")
    assert price_for(plain)  # it has a list price, which a job request would get
    assert research_output(plain, response, started=0.0, sent=plain.params).cost_usd is None


def test_a_jobs_today_is_the_day_it_is_asked() -> None:
    job = prompt("uc:j:1", text="Today is {today}. TASK", instructions="Today is {today}.", task="TASK")
    on = job.as_of(date(2026, 12, 3))
    assert (on.text, on.instructions, on.task) == ("Today is 2026-12-03. TASK", "Today is 2026-12-03.", "TASK")
    plain = prompt("r1", text="Compare A and B.")
    assert plain.as_of(date(2026, 12, 3)) is plain
    only_in_task = prompt("uc:j:2", text="TASK", instructions="Be brief.", task="As of {today}: TASK")
    assert only_in_task.as_of(date(2026, 12, 3)).task == "As of 2026-12-03: TASK"


async def test_the_runner_asks_a_job_as_of_the_day_of_its_call(tmp_path: Path) -> None:
    exa = config("exa.research@high")
    sink = MemorySink()
    job = prompt("uc:j:1", text="Today is {today}.", instructions="Today is {today}.", task="T", output_schema=SCHEMA)
    tool = FakeTool("research", {exa.name: FakeVendor([])})
    await run_plan(plan_for(run_paths(tmp_path), [job], [exa], sink), {"research": tool}, sink)
    [asked] = tool.asked
    assert asked.instructions == f"Today is {T0.date().isoformat()}."  # FakeClock's now


def test_the_judge_reads_a_job_as_of_the_day_its_response_was_asked(tmp_path: Path) -> None:
    job = prompt("uc:j:1", text="Today is {today}.")
    asked = response("uc:j:1", "nimble.research@high").model_copy(
        update={"text": "answer", "started_at": datetime(2026, 12, 3, 23, 59, tzinfo=UTC)}
    )
    folder = write_run(tmp_path, [job], [asked])
    judge = FakeJudge()
    score_run(folder, judge_scorer(judge), vendor_of=vendor_of)
    assert judge.questions == ["Today is 2026-12-03."]


def test_answers_to_a_job_made_on_different_days_share_one_evidence_vendor() -> None:
    """web-evals picks the fact-check vendor from the question: the stored one, not the dated one, so a run that
    crosses midnight checks every answer to a job against the same search index. The judge still reads it dated."""
    picked: list[str] = []

    class RecordingJudge(FakeJudge):
        def evidence_provider_for(self, item: Any, exclude: str | Collection[str] | None = None) -> str:
            picked.append(item.question)
            return super().evidence_provider_for(item, exclude)

    job = prompt("uc:j:1", text="Today is {today}.")
    scorer = judge_scorer(RecordingJudge())
    for day in (2, 3):
        answered = response("uc:j:1", "nimble.research@high").model_copy(
            update={"started_at": datetime(2026, 12, day, 12, tzinfo=UTC)}
        )
        item = ScoreItem(prompt=job, response=answered, vendor="nimble")
        scorer.evidence_vendor(item)
        assert to_judge_input(item).question == f"Today is 2026-12-0{day}."
    assert picked == ["Today is {today}.", "Today is {today}."]


def test_a_dated_answer_scored_again_reuses_its_stored_evidence(tmp_path: Path) -> None:
    """Evidence is stored under the key it's looked up by, so re-scoring an answer to a {today} job (after an error
    verdict, a stop for credit) pays for no second fact check."""
    job = prompt("uc:j:1", text="Today is {today}.")
    answered = response("uc:j:1", "nimble.research@high").model_copy(
        update={"text": "answer", "started_at": datetime(2026, 12, 3, 12, tzinfo=UTC)}
    )
    folder = write_run(tmp_path, [job], [answered])
    judge = FakeJudge()
    score_run(folder, judge_scorer(judge), vendor_of=vendor_of)
    folder.verdicts(judge_scorer(judge).scorer_version).unlink()
    again = score_run(folder, judge_scorer(judge), vendor_of=vendor_of)
    assert (len(judge.gathered), again.reused_evidence) == (1, 1)


async def test_the_answer_writer_reads_a_search_job_as_of_the_day_of_its_call(tmp_path: Path) -> None:
    written: list[str] = []

    exa = config("exa.search@high")
    sink = MemorySink()
    tool = FakeTool("search", {exa.name: FakeVendor([])}, answer_writer=Recording(written))
    job = prompt("q1", "search", text="Today is {today}.")
    await run_plan(plan_for(run_paths(tmp_path), [job], [exa], sink), {"search": tool}, sink)
    assert written == [f"Today is {T0.date().isoformat()}."]


def test_dry_run_names_a_configs_own_price_as_its_source(tmp_path: Path) -> None:
    priced = VendorConfig(vendor="parallel", tool="research", tier="high", price_usd=0.6)
    calls = [VendorCall(p, priced, "h-p", "new") for p in prompts(2, "research")]
    plan = PlannedCalls(run=run_paths(tmp_path), calls=calls, already_final=0)
    report = dry_run(plan, history=FakeHistory(), prices=FakePrices(), key_checker=FakeKeys())
    assert (report.lines[0].est_cost_source, report.lines[0].est_cost_usd) == ("config price", 1.2)


async def test_a_search_resumed_from_saved_results_asks_as_of_its_vendor_calls_day(tmp_path: Path) -> None:
    """The answer writer failed; a resume two days later writes from the saved results, which were searched as of
    the first day, so the answer and its judging keep that day."""
    written: list[str] = []

    exa = config("exa.search@high")
    paths, sink, vendor = run_paths(tmp_path), MemorySink(), FakeVendor([])
    job = prompt("q1", "search", text="Today is {today}.")
    failing = FakeTool("search", {exa.name: vendor}, FakeWriter([out_of_credit()] * 3))
    await run_plan(plan_for(paths, [job], [exa], sink), {"search": failing}, sink, Limits(our_error_pause_after=7))
    resumed = plan_for(paths, [job], [exa], sink)
    tool = FakeTool("search", {exa.name: vendor}, Recording(written))
    later = FakeClock(T0 + timedelta(days=2))
    await run_calls(resumed, {"search": tool}, Limits(), sink, clock=later, sleeper=FakeSleeper(), redact=str)
    assert written == [f"Today is {T0.date().isoformat()}."]
    [final] = sink.finals().values()
    # the record starts when it was made; it was asked as of the day the results were searched
    assert final.status == "ok" and final.started_at.date() > T0.date() and final.asked_on().date() == T0.date()


def test_a_tier_hint_runs_label_summary_counts_only_each_configs_own_tier() -> None:
    low, high = "exa.research@low", "exa.research@high"
    asked = [prompt("q1", tier_hint="low"), prompt("q2", tier_hint="high"), prompt("q3")]  # q3: no tier, both
    answers = [response("q1", low), response("q1", high), response("q3", low)]  # high's q1: off its tier

    def not_run(table: dict[str, list[str]]) -> str:
        run = manifest(low, high).model_copy(update={"tier_hint_table": table})
        text = render_summary(run, asked, answers, None, redact=str, label="x")
        return next(line for line in text.splitlines() if line.startswith("- Not run for this label"))

    # high's own are q2 and q3 (untiered): both missing; its answer to q1, another tier's, doesn't stand in for one
    assert not_run({"low": [low], "high": [high]}).endswith(f": {high} (2 of 2)")
    assert not_run({}).endswith(f": {high} (2 of 3), {low} (1 of 3)")  # without the table, every prompt counts


def test_an_opt_in_config_runs_only_when_named_or_asked_by_the_tier_table(tmp_path: Path) -> None:
    """ultra2x is the public use-case benchmark's: a research run that names no configs, or resumes a folder,
    leaves it out unless the run asks by a [tier_hint] table listing it."""
    name = "parallel.research@high.ultra2x"
    _files(tmp_path, f'[tier_hint]\nhigh = ["{name}"]\n')

    def picked(**fields: Any) -> list[str]:
        return [chosen.name for chosen in run_setup(tmp_path, RunRequest(tool="research", **fields), env=None).selected]

    assert name not in picked(suite="s")  # by default
    assert picked(suite="s", tier_hint=True) == [name]  # asked by the suite's table, the only config it calls
    assert picked(suite="s", vendor_configs=[name]) == [name]  # named


def test_a_tier_hint_run_selects_only_the_configs_its_table_names_for_the_asked_tiers(tmp_path: Path) -> None:
    """Configs the table doesn't name would get no calls: they aren't selected, so a missing key for the ones it
    does name stops the run (VendorKeysMissing) instead of a run of 0 calls that exits 0. A tier that no selected
    config answers (left out of --vendor-configs) is refused."""
    _files(tmp_path, '[tier_hint]\nhigh = ["nimble.research@high", "parallel.research@high.ultra2x"]\n')
    tiered = RunRequest(tool="research", suite="s", tier_hint=True)
    every = run_setup(tmp_path, tiered, env=None)
    assert {one.name for one in every.selected} == {"nimble.research@high", "parallel.research@high.ultra2x"}
    with pytest.raises(VendorKeysMissing, match=r"NIMBLE_API_KEY for nimble\.research@high") as refused:
        run_setup(tmp_path, tiered, env={"LINKUP_API_KEY": "set", "PARALLEL_API_KEY": "set"})
    assert "parallel" not in str(refused.value).lower() and "linkup" not in str(refused.value).lower()
    with pytest.raises(InvalidTierHint, match="no selected vendor config answers high"):
        run_setup(tmp_path, tiered.model_copy(update={"vendor_configs": ["nimble.research@medium"]}), env=None)


def test_a_tier_hint_run_with_an_untiered_prompt_selects_every_config_for_it(tmp_path: Path) -> None:
    """A prompt with no tier_hint is asked of every config, so those are selected (and need their keys) only when the
    run asks such a prompt; --ids or --limit that leave it out leave them out too."""
    _files(tmp_path, '[tier_hint]\nhigh = ["nimble.research@high"]\n', HIGH_PROMPT + UNTIERED_PROMPT)
    tiered = RunRequest(tool="research", suite="s", tier_hint=True)
    both = [one.name for one in run_setup(tmp_path, tiered, env=None).selected]
    assert "nimble.research@high" in both and "linkup.research@low" in both
    assert "parallel.research@high.ultra2x" not in both  # opt-in, and the table doesn't name it
    with pytest.raises(VendorKeysMissing, match="LINKUP_API_KEY"):
        run_setup(tmp_path, tiered, env={"NIMBLE_API_KEY": "set"})
    only_high = run_setup(tmp_path, tiered.model_copy(update={"limit": 1}), env={"NIMBLE_API_KEY": "set"})
    assert [one.name for one in only_high.selected] == ["nimble.research@high"]


def test_a_tier_hint_run_stops_when_a_config_its_table_names_has_no_key(tmp_path: Path) -> None:
    """A --tier-hint run compares its table's configs head to head: with one vendor's key missing it would quietly
    answer by the other alone and exit 0. Every selected config needs its key: it's refused, and the dry run says NO."""
    _files(tmp_path, '[tier_hint]\nhigh = ["nimble.research@high", "parallel.research@high.ultra2x"]\n')
    tiered = RunRequest(tool="research", suite="s", tier_hint=True)
    only_nimble = {"NIMBLE_API_KEY": "set"}
    with pytest.raises(VendorKeysMissing, match="PARALLEL_API_KEY"):
        run_setup(tmp_path, tiered, env=only_nimble)
    (keys,) = [check for check in api.checks(tmp_path, tiered, only_nimble) if check.name == "vendor keys"]
    assert not keys.ok and "parallel.research@high.ultra2x" in keys.detail


def test_the_key_check_lists_the_opt_in_configs_the_run_selects(tmp_path: Path) -> None:
    """With --tier-hint, the dry run's key check covers the opt-in configs of the tier table the run asks by, and no
    others."""
    name = "parallel.research@high.ultra2x"

    def checked(root: Path, table: str) -> str:
        _files(root, table)
        request = RunRequest(tool="research", suite="s", tier_hint=True)
        (keys,) = [check for check in api.checks(root, request, {}) if check.name == "vendor keys"]
        return keys.detail

    with_it = checked(tmp_path / "with", f'[tier_hint]\nhigh = ["{name}"]\n')
    assert name in with_it and "linkup" not in with_it  # a config the table doesn't name needs no key
    assert name not in checked(tmp_path / "without", '[tier_hint]\nhigh = ["parallel.research@high"]\n')
