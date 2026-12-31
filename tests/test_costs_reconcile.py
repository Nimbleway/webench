"""`webench costs reconcile`: measured costs in place of estimated ones, over fake vendor usage endpoints."""

from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.fixtures import SCORER, FakeClock, manifest, prompt, response, verdict
from tests.vendor_fakes import FakeHttpResponse, RoutedHttp
from webench.api import costs
from webench.api.costs import reconcile_costs
from webench.cli.__main__ import run as run_cli
from webench.cli.settings import CostsReconcile
from webench.dry_run.costs import RunsCostHistory
from webench.errors import MissingKeys
from webench.models import CostSource, Response, RunManifest, Step, Verdict
from webench.report.board import build_board
from webench.rules import counted_verdicts, final_responses
from webench.store import FileLock, RunFolder, append_jsonl, read_jsonl, read_manifest
from webench.vendors.reconcile import FIRECRAWL_CREDIT_USD, TAVILY_CREDIT_USD, reconciled

TAVILY = "tavily.research@high"
FIRECRAWL = "firecrawl.research@high"
FIRECRAWL_SEARCH = "firecrawl.search@base"
PARALLEL = "parallel.research@low"
ENV = {"TAVILY_API_KEY": "tvly-test-key-0000"}


def tavily_url(request_id: str) -> str:
    return f"https://api.tavily.com/research/{request_id}?include_usage=true"


def with_request_id(resp: Response, request_id: str) -> Response:
    steps = [step.model_copy(update={"request_id": request_id}) for step in resp.steps]
    return resp.model_copy(update={"steps": steps})


def estimated(prompt_id: str, config: str, cost: float | None = 0.88, request_id: str | None = None) -> Response:
    source: CostSource | None = "estimated" if cost is not None else None
    resp = response(prompt_id, config, cost=cost, cost_source=source)
    return with_request_id(resp, request_id) if request_id else resp


def run_folder(
    tmp_path: Path,
    configs: Sequence[str],
    responses: Sequence[Response],
    *,
    submissions: Sequence[Response] | None = None,
) -> RunFolder:
    folder = RunFolder(tmp_path)
    run = manifest(*configs)
    if submissions is not None:
        run = run.model_copy(update={"firecrawl_submissions_logged": True})
        starts = {row.response_id for row in submissions}
        history = []
        for row in responses:
            if row.response_id in starts:
                starts.remove(row.response_id)
                history.append(
                    response(row.prompt_id, row.vendor_config, status="pending", response_id=row.response_id)
                )
            history.append(row)
        responses = history
    folder.manifest.write_text(run.model_dump_json())
    prompt_ids = dict.fromkeys(resp.prompt_id for resp in responses)
    folder.prompts.write_text("".join(prompt(q).model_dump_json(by_alias=True) + "\n" for q in prompt_ids))
    folder.responses.write_text("".join(resp.model_dump_json() + "\n" for resp in responses))
    return folder


def finals(folder: RunFolder) -> dict[str, Response]:
    return {resp.response_id: resp for resp in final_responses(read_jsonl(folder.responses, Response)).values()}


def vendor_step(resp: Response) -> Step:
    return next(step for step in resp.steps if step.kind == "vendor")


def credits(n: object) -> FakeHttpResponse:
    return FakeHttpResponse(200, {"request_id": "x", "status": "completed", "usage": {"credits": n}})


def test_tavily_research_cost_becomes_its_credits_at_the_credit_price(tmp_path: Path) -> None:
    original = estimated("q1", TAVILY, request_id="req-1")
    folder = run_folder(tmp_path, [TAVILY], [original])
    http = RoutedHttp({tavily_url("req-1"): credits(42)})

    outcome = reconcile_costs(folder.root, ENV, http=http)

    step = vendor_step(finals(folder)[original.response_id])
    assert step.cost_usd == pytest.approx(42 * TAVILY_CREDIT_USD)
    assert step.cost_source == "reconciled"
    assert (step.replaced_cost_usd, step.replaced_cost_source) == (0.88, "estimated")
    assert http.requests == [(tavily_url("req-1"), {"Authorization": "Bearer tvly-test-key-0000"})]
    (row,) = outcome.rows
    assert (row.vendor_config, row.reconciled, row.unmeasured) == (TAVILY, 1, 0)


def test_the_original_record_stays_and_the_measured_one_is_appended(tmp_path: Path) -> None:
    original = estimated("q1", TAVILY, request_id="req-1")
    folder = run_folder(tmp_path, [TAVILY], [original])
    before = folder.responses.read_bytes()

    reconcile_costs(folder.root, ENV, http=RoutedHttp({tavily_url("req-1"): credits(10)}))

    after = folder.responses.read_bytes()
    assert after.startswith(before)
    first, second = read_jsonl(folder.responses, Response)
    assert first == original
    assert second.response_id == original.response_id


def test_tavily_without_credits_or_with_an_error_is_left_unmeasured(tmp_path: Path) -> None:
    no_usage = estimated("q1", TAVILY, request_id="req-1")
    failing = estimated("q2", TAVILY, request_id="req-2")
    no_id = estimated("q3", TAVILY)
    folder = run_folder(tmp_path, [TAVILY], [no_usage, failing, no_id])
    before = folder.responses.read_bytes()
    http = RoutedHttp({tavily_url("req-1"): FakeHttpResponse(200, {"status": "completed"})})

    outcome = reconcile_costs(folder.root, ENV, http=http)

    assert folder.responses.read_bytes() == before
    (row,) = outcome.rows
    assert (row.reconciled, row.unmeasured) == (0, 3)
    assert outcome.exit_code == 1


def test_a_tavily_transport_error_leaves_the_rest_measured(tmp_path: Path) -> None:
    class Broken(RoutedHttp):
        async def get(self, url: str, *, headers: Mapping[str, str] | None = None) -> FakeHttpResponse:
            if url == tavily_url("req-1"):
                raise ConnectionError("reset")
            return await super().get(url, headers=headers)

    first, second = estimated("q1", TAVILY, request_id="req-1"), estimated("q2", TAVILY, request_id="req-2")
    folder = run_folder(tmp_path, [TAVILY], [first, second])

    outcome = reconcile_costs(folder.root, ENV, http=Broken({tavily_url("req-2"): credits(5)}))

    assert vendor_step(finals(folder)[first.response_id]).cost_source == "estimated"
    assert vendor_step(finals(folder)[second.response_id]).cost_source == "reconciled"
    assert (outcome.rows[0].reconciled, outcome.rows[0].unmeasured, outcome.exit_code) == (1, 1, 1)


def test_firecrawl_agent_jobs_share_the_keys_unreported_credits(tmp_path: Path) -> None:
    jobs = [estimated(q, FIRECRAWL, cost=None) for q in ("q1", "q2")]
    searched = response("q1", FIRECRAWL_SEARCH, cost=2 * FIRECRAWL_CREDIT_USD, cost_source="reported")
    folder = run_folder(tmp_path, [FIRECRAWL, FIRECRAWL_SEARCH], [*jobs, searched])

    outcome = reconcile_costs(folder.root, ENV, http=RoutedHttp({}), firecrawl_credits_used=102)

    for job in jobs:
        step = vendor_step(finals(folder)[job.response_id])
        assert step.cost_usd == pytest.approx(50 * FIRECRAWL_CREDIT_USD)
        assert (step.cost_source, step.replaced_cost_usd, step.replaced_cost_source) == ("reconciled", None, None)
    assert vendor_step(finals(folder)[searched.response_id]).cost_source == "reported"
    (row,) = outcome.rows
    assert (row.vendor_config, row.reconciled) == (FIRECRAWL, 2)


def test_firecrawl_credits_are_split_over_the_jobs_of_every_tier(tmp_path: Path) -> None:
    low, high = "firecrawl.research@low", FIRECRAWL
    jobs = [estimated("q1", low, cost=None), estimated("q1", high, cost=None)]
    folder = run_folder(tmp_path, [low, high], jobs)

    outcome = reconcile_costs(folder.root, ENV, http=RoutedHttp({}), firecrawl_credits_used=30)

    assert [vendor_step(finals(folder)[job.response_id]).cost_usd for job in jobs] == [
        pytest.approx(15 * FIRECRAWL_CREDIT_USD)
    ] * 2
    assert [(row.vendor_config, row.reconciled) for row in outcome.rows] == [(high, 1), (low, 1)]


def test_firecrawl_total_below_known_cost_leaves_the_run_untouched(tmp_path: Path) -> None:
    job = estimated("q1", FIRECRAWL, cost=None)
    searched = response("q1", FIRECRAWL_SEARCH, cost=5 * FIRECRAWL_CREDIT_USD, cost_source="reported")
    folder = run_folder(tmp_path, [FIRECRAWL, FIRECRAWL_SEARCH], [job, searched])

    before = folder.responses.read_bytes()
    outcome = reconcile_costs(folder.root, ENV, http=RoutedHttp({}), firecrawl_credits_used=3)

    assert outcome.exit_code == 1
    assert "below" in (outcome.rows[0].note or "")
    assert folder.responses.read_bytes() == before


def test_firecrawl_without_the_keys_credit_use_is_left_unmeasured(tmp_path: Path) -> None:
    folder = run_folder(tmp_path, [FIRECRAWL], [estimated("q1", FIRECRAWL, cost=None)])
    before = folder.responses.read_bytes()

    outcome = reconcile_costs(folder.root, ENV, http=RoutedHttp({}))

    assert folder.responses.read_bytes() == before
    (row,) = outcome.rows
    assert row.unmeasured == 1 and "--firecrawl-credits-used" in (row.note or "")


def test_a_second_reconcile_makes_no_call_and_changes_nothing(tmp_path: Path) -> None:
    tavily = estimated("q1", TAVILY, request_id="req-1")
    job = estimated("q1", FIRECRAWL, cost=None)
    folder = run_folder(tmp_path, [TAVILY, FIRECRAWL], [tavily, job])
    first = RoutedHttp({tavily_url("req-1"): credits(42)})
    reconcile_costs(folder.root, ENV, http=first, firecrawl_credits_used=40)
    after_first = folder.responses.read_bytes()

    again = RoutedHttp({tavily_url("req-1"): credits(99)})
    outcome = reconcile_costs(folder.root, ENV, http=again, firecrawl_credits_used=40)

    assert again.requests == []
    assert folder.responses.read_bytes() == after_first
    assert all(row.reconciled == 0 for row in outcome.rows)
    assert outcome.exit_code == 0


def test_a_vendor_with_no_after_the_fact_source_is_untouched_and_listed(tmp_path: Path) -> None:
    parallel = estimated("q1", PARALLEL)
    reported = response("q2", PARALLEL, cost=0.3, cost_source="reported")
    folder = run_folder(tmp_path, [PARALLEL], [parallel, reported])
    before = folder.responses.read_bytes()

    outcome = reconcile_costs(folder.root, {}, http=RoutedHttp({}))

    assert folder.responses.read_bytes() == before
    assert outcome.rows == []
    assert outcome.no_rule == {PARALLEL: 1}
    assert outcome.exit_code == 0


def test_a_missing_tavily_key_stops_before_any_call(tmp_path: Path) -> None:
    folder = run_folder(tmp_path, [TAVILY], [estimated("q1", TAVILY, request_id="req-1")])
    before = folder.responses.read_bytes()
    http = RoutedHttp({tavily_url("req-1"): credits(42)})

    with pytest.raises(MissingKeys, match="TAVILY_API_KEY"):
        reconcile_costs(folder.root, {}, http=http)

    assert http.requests == []
    assert folder.responses.read_bytes() == before


def test_failed_and_reported_responses_are_not_reconciled(tmp_path: Path) -> None:
    failed = response("q1", TAVILY, status="vendor_error")
    reported = with_request_id(response("q2", TAVILY, cost=0.5, cost_source="reported"), "req-2")
    folder = run_folder(tmp_path, [TAVILY], [failed, reported])
    http = RoutedHttp({tavily_url("req-2"): credits(1)})

    outcome = reconcile_costs(folder.root, ENV, http=http)

    assert http.requests == []
    assert outcome.rows == [] and outcome.no_rule == {}


def test_the_verdict_still_counts_and_the_quality_is_unchanged(tmp_path: Path) -> None:
    original = estimated("q1", TAVILY, request_id="req-1")
    folder = run_folder(tmp_path, [TAVILY], [original])
    path = folder.verdicts(SCORER)
    path.parent.mkdir()
    path.write_text(verdict(original, coverage=7.0, accuracy=9.0).model_dump_json() + "\n")
    board_before = build_board(folder)

    reconcile_costs(folder.root, ENV, http=RoutedHttp({tavily_url("req-1"): credits(42)}))

    reconciled = finals(folder)[original.response_id]
    assert reconciled.model_dump(exclude={"steps"}) == original.model_dump(exclude={"steps"})
    final = final_responses(read_jsonl(folder.responses, Response))
    assert original.response_id in counted_verdicts(read_jsonl(path, Verdict), final, SCORER)
    (before,) = board_before.tools["research"]
    (after,) = build_board(folder).tools["research"]
    assert after.quality == before.quality and after.quality_scored == before.quality_scored
    assert after.cost_per_query_usd == pytest.approx(42 * TAVILY_CREDIT_USD)


def test_the_board_shows_the_measured_share_of_each_configs_cost(tmp_path: Path) -> None:
    measured = with_request_id(response("q1", TAVILY, cost=0.3, cost_source="reported"), "req-1")
    guessed = estimated("q2", TAVILY, cost=0.1, request_id="req-2")
    unknown = estimated("q1", PARALLEL, cost=None)
    folder = run_folder(tmp_path, [TAVILY, PARALLEL], [measured, guessed, unknown])

    shares = {row.vendor_config: row.measured_cost_share for row in build_board(folder).tools["research"]}
    assert shares == {TAVILY: pytest.approx(0.75), PARALLEL: None}

    reconcile_costs(folder.root, ENV, http=RoutedHttp({tavily_url("req-2"): credits(25)}))

    (tavily,) = [row for row in build_board(folder).tools["research"] if row.vendor_config == TAVILY]
    assert tavily.measured_cost_share == 1.0
    assert tavily.cost_source == "mixed"


def test_past_costs_count_a_reconciled_response_once(tmp_path: Path) -> None:
    original = estimated("q1", TAVILY, request_id="req-1")
    folder = run_folder(tmp_path, [TAVILY], [original])
    reconcile_costs(folder.root, ENV, http=RoutedHttp({tavily_url("req-1"): credits(50)}))

    history = RunsCostHistory.read([folder.root], answer_writer_model="none", results_as="page_starts")

    assert history.costs[original.vendor_config_hash] == [pytest.approx(50 * TAVILY_CREDIT_USD)]


@pytest.mark.parametrize("used", [float("inf"), float("nan"), -1.0])
def test_firecrawl_credit_use_that_is_no_count_measures_nothing(tmp_path: Path, used: float) -> None:
    folder = run_folder(tmp_path, [FIRECRAWL], [estimated("q1", FIRECRAWL, cost=None)])
    before = folder.responses.read_bytes()

    outcome = reconcile_costs(folder.root, ENV, http=RoutedHttp({}), firecrawl_credits_used=used)

    assert folder.responses.read_bytes() == before
    (row,) = outcome.rows
    assert (row.reconciled, row.unmeasured, outcome.exit_code) == (0, 1, 1)


def test_the_cli_refuses_infinite_firecrawl_credit_use() -> None:
    with pytest.raises(ValidationError):
        CostsReconcile(run=Path("runs/x"), firecrawl_credits_used=float("inf"))


@pytest.mark.parametrize("bad", [True, float("inf"), 10**400, "42", -1])
def test_tavily_credits_that_are_no_count_leave_only_that_job_unmeasured(tmp_path: Path, bad: object) -> None:
    odd, fine = estimated("q1", TAVILY, request_id="req-1"), estimated("q2", TAVILY, request_id="req-2")
    folder = run_folder(tmp_path, [TAVILY], [odd, fine])
    http = RoutedHttp({tavily_url("req-1"): credits(bad), tavily_url("req-2"): credits(5)})

    outcome = reconcile_costs(folder.root, ENV, http=http)

    assert vendor_step(finals(folder)[odd.response_id]).cost_source == "estimated"
    assert vendor_step(finals(folder)[fine.response_id]).cost_usd == pytest.approx(5 * TAVILY_CREDIT_USD)
    assert (outcome.rows[0].reconciled, outcome.rows[0].unmeasured) == (1, 1)


def test_each_configs_note_counts_its_own_unmeasured_jobs_by_reason(tmp_path: Path) -> None:
    low = "tavily.research@low"
    jobs = [
        estimated("q1", low, request_id="req-1"),
        estimated("q1", TAVILY, request_id="req-2"),
        estimated("q2", TAVILY, request_id="req-3"),
        estimated("q3", TAVILY),
    ]
    folder = run_folder(tmp_path, [low, TAVILY], jobs)

    outcome = reconcile_costs(folder.root, ENV, http=RoutedHttp({tavily_url("req-1"): credits(5)}))

    notes = {row.vendor_config: row.note for row in outcome.rows}
    assert notes == {low: None, TAVILY: "Tavily usage lookup returned HTTP 404: 2; no request id: 1"}


def test_the_vendor_configs_are_read_under_the_run_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = run_folder(tmp_path, [TAVILY], [estimated("q1", TAVILY, request_id="req-1")])
    lock = FileLock(folder.responses, owner="test", clock=FakeClock()).path
    held: list[bool] = []

    def read_under_lock(run: RunFolder) -> RunManifest:
        held.append(lock.exists())
        return read_manifest(run)

    monkeypatch.setattr(costs, "read_manifest", read_under_lock)

    reconcile_costs(folder.root, ENV, http=RoutedHttp({tavily_url("req-1"): credits(5)}))

    assert held == [True]


@pytest.mark.parametrize("status", [401, 403])
def test_tavily_auth_failure_names_status_without_exposing_credentials(tmp_path: Path, status: int) -> None:
    job = estimated("q1", TAVILY, request_id="req-1")
    folder = run_folder(tmp_path, [TAVILY], [job])
    http = RoutedHttp({tavily_url("req-1"): FakeHttpResponse(status, {"detail": ENV["TAVILY_API_KEY"]})})
    result = reconcile_costs(folder.root, ENV, http=http)
    note = result.rows[0].note or ""
    assert result.exit_code == 1
    assert str(status) in note and "TAVILY_API_KEY" in note
    assert ENV["TAVILY_API_KEY"] not in note
    assert vendor_step(finals(folder)[job.response_id]).cost_source == "estimated"


def test_resumed_firecrawl_run_redistributes_the_corrected_total_and_preserves_original_cost(tmp_path: Path) -> None:
    first = estimated("q1", FIRECRAWL, cost=0.17)
    folder = run_folder(tmp_path, [FIRECRAWL], [first])
    reconcile_costs(folder.root, ENV, http=RoutedHttp({}), firecrawl_credits_used=20)
    second = estimated("q2", FIRECRAWL, cost=None)
    append_jsonl(folder.responses, second)
    outcome = reconcile_costs(folder.root, ENV, http=RoutedHttp({}), firecrawl_credits_used=100)
    assert outcome.rows[0].reconciled == 2
    steps = [vendor_step(finals(folder)[job.response_id]) for job in (first, second)]
    assert [s.cost_usd for s in steps] == [50 * FIRECRAWL_CREDIT_USD] * 2
    assert [(s.replaced_cost_usd, s.replaced_cost_source) for s in steps] == [(0.17, "estimated"), (None, None)]

    corrected = reconcile_costs(folder.root, ENV, http=RoutedHttp({}), firecrawl_credits_used=40)
    assert corrected.rows[0].reconciled == 2
    assert all(vendor_step(row).cost_usd == 20 * FIRECRAWL_CREDIT_USD for row in finals(folder).values())
    before = folder.responses.read_bytes()
    again = reconcile_costs(folder.root, ENV, http=RoutedHttp({}), firecrawl_credits_used=40)
    assert again.exit_code == 0 and all(row.reconciled == 0 for row in again.rows)
    assert folder.responses.read_bytes() == before


def test_firecrawl_estimates_do_not_set_a_minimum_measured_total(tmp_path: Path) -> None:
    job = estimated("agent", FIRECRAWL, cost=None)
    search = estimated("search", FIRECRAWL_SEARCH, cost=10 * FIRECRAWL_CREDIT_USD)
    folder = run_folder(tmp_path, [FIRECRAWL, FIRECRAWL_SEARCH], [job, search])
    result = reconcile_costs(folder.root, ENV, http=RoutedHttp({}), firecrawl_credits_used=8)
    assert result.exit_code == 0
    assert vendor_step(finals(folder)[job.response_id]).cost_usd == 0


def test_rejected_correction_preserves_and_counts_the_prior_measurement(tmp_path: Path) -> None:
    job = estimated("agent", FIRECRAWL, cost=None)
    search = response("search", FIRECRAWL_SEARCH, cost=5 * FIRECRAWL_CREDIT_USD, cost_source="reported")
    folder = run_folder(tmp_path, [FIRECRAWL, FIRECRAWL_SEARCH], [job, search])
    reconcile_costs(folder.root, ENV, http=RoutedHttp({}), firecrawl_credits_used=20)
    before = folder.responses.read_bytes()
    result = reconcile_costs(folder.root, ENV, http=RoutedHttp({}), firecrawl_credits_used=3)
    assert folder.responses.read_bytes() == before
    assert (result.rows[0].reconciled, result.rows[0].unmeasured, result.exit_code) == (0, 0, 1)
    assert "below" in (result.rows[0].note or "")


def test_cli_explains_zero_allocation_after_subtracting_estimates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    jobs = [estimated("a", FIRECRAWL), estimated("b", FIRECRAWL)]
    search = estimated("search", FIRECRAWL_SEARCH, cost=10 * FIRECRAWL_CREDIT_USD)
    folder = run_folder(tmp_path, [FIRECRAWL, FIRECRAWL_SEARCH], [*jobs, search])
    reconcile_costs(folder.root, ENV, http=RoutedHttp({}), firecrawl_credits_used=100)
    args = ["costs", "reconcile", "--run", str(folder.root), "--firecrawl-credits-used", "8"]
    assert run_cli(args, root=tmp_path) == 0
    output = capsys.readouterr().out
    assert "8 credits" in output and "10 credits" in output and "estimates" in output
    assert "45 to 0 credits per job" in output


def test_cli_reports_changed_prior_allocations_on_resume(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = run_folder(tmp_path, [FIRECRAWL], [estimated("a", FIRECRAWL)])
    reconcile_costs(folder.root, ENV, http=RoutedHttp({}), firecrawl_credits_used=60)
    append_jsonl(folder.responses, estimated("b", FIRECRAWL))
    args = ["costs", "reconcile", "--run", str(folder.root), "--firecrawl-credits-used", "40"]
    assert run_cli(args, root=tmp_path) == 0
    assert "60 to 20 credits per job" in capsys.readouterr().out
    before = folder.responses.read_bytes()
    assert run_cli(args, root=tmp_path) == 0
    assert "already measured" in capsys.readouterr().out
    assert folder.responses.read_bytes() == before


def test_fractional_credit_changes_are_visible_in_cli_notices(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = run_folder(tmp_path, [FIRECRAWL, FIRECRAWL_SEARCH], [estimated("a", FIRECRAWL)])
    args = ["costs", "reconcile", "--run", str(folder.root), "--firecrawl-credits-used"]
    assert run_cli([*args, "12.34561"], root=tmp_path) == 0
    assert run_cli([*args, "12.34562"], root=tmp_path) == 0
    assert "12.34561 to 12.34562 credits per job" in capsys.readouterr().out

    append_jsonl(folder.responses, estimated("search", FIRECRAWL_SEARCH, cost=12.34562 * FIRECRAWL_CREDIT_USD))
    assert run_cli([*args, "12.34561"], root=tmp_path) == 0
    assert "12.34561 credits is below the 12.34562 credits" in capsys.readouterr().out


@pytest.mark.parametrize("agent_present", [False, True])
def test_cli_checks_run_credits_even_when_every_cost_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], agent_present: bool
) -> None:
    calls = [response("search", FIRECRAWL_SEARCH, cost=2 * FIRECRAWL_CREDIT_USD, cost_source="reported")]
    if agent_present:
        calls.append(response("job", FIRECRAWL, cost=5 * FIRECRAWL_CREDIT_USD, cost_source="reported"))
    folder = run_folder(tmp_path, [FIRECRAWL, FIRECRAWL_SEARCH], calls, submissions=calls)
    before = folder.responses.read_bytes()
    args = ["costs", "reconcile", "--run", str(folder.root), "--firecrawl-credits-used"]
    assert run_cli([*args, "3" if agent_present else "1"], root=tmp_path) == 1
    assert "below the recorded costs" in capsys.readouterr().out
    assert run_cli([*args, "8" if agent_present else "3"], root=tmp_path) == 1
    assert "above the recorded costs" in capsys.readouterr().out
    assert run_cli([*args, "7" if agent_present else "2"], root=tmp_path) == 0
    assert "already measured" in capsys.readouterr().out
    assert folder.responses.read_bytes() == before


@pytest.mark.parametrize("used", [-1.0, float("inf"), float("nan")])
def test_invalid_firecrawl_total_is_rejected_without_due_jobs(tmp_path: Path, used: float) -> None:
    job = response("job", FIRECRAWL, cost=0.0)
    folder = run_folder(tmp_path, [FIRECRAWL], [job])
    result = reconcile_costs(folder.root, {}, firecrawl_credits_used=used)
    assert result.exit_code == 1 and result.rejected_total
    assert result.rejected_total in result.notices
    assert read_jsonl(folder.responses, Response) == [job]
    folder.responses.write_text("")
    assert reconcile_costs(folder.root, {}, firecrawl_credits_used=used).exit_code == 1


@pytest.mark.parametrize("already_measured", [True, False])
def test_local_firecrawl_accounting_does_not_need_a_tls_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, already_measured: bool
) -> None:
    job = response("job", FIRECRAWL) if already_measured else estimated("job", FIRECRAWL)
    folder = run_folder(tmp_path, [FIRECRAWL], [job])
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing.pem"))
    assert reconcile_costs(folder.root, {}, firecrawl_credits_used=2).exit_code == 0


@pytest.mark.parametrize("history", ["estimate", "missing_cost", "failed", "vendor_retries", "superseded_failure"])
def test_excess_can_cover_unmeasured_firecrawl_charges(tmp_path: Path, history: str) -> None:
    job = response("job", FIRECRAWL, cost=2 * FIRECRAWL_CREDIT_USD)
    calls = [job]
    if history == "vendor_retries":
        calls = [job.model_copy(update={"attempts": 2})]
    elif history == "estimate":
        calls.append(estimated("search", FIRECRAWL_SEARCH))
    elif history == "missing_cost":
        calls.append(response("search", FIRECRAWL_SEARCH, cost=None, cost_source="reported"))
    else:
        prompt_id = "job" if history == "superseded_failure" else "failed"
        calls.insert(0, response(prompt_id, FIRECRAWL, status="vendor_error"))
    folder = run_folder(tmp_path, [FIRECRAWL, FIRECRAWL_SEARCH], calls, submissions=calls)
    excess = reconcile_costs(folder.root, {}, firecrawl_credits_used=3)
    assert excess.exit_code == 0 and excess.notices
    assert reconcile_costs(folder.root, {}, firecrawl_credits_used=1).exit_code == 1


def test_distinct_billed_calls_for_the_same_prompt_count_once_each(tmp_path: Path) -> None:
    first = response("job", FIRECRAWL, cost=2 * FIRECRAWL_CREDIT_USD)
    second = response("job", FIRECRAWL, cost=3 * FIRECRAWL_CREDIT_USD)
    folder = run_folder(tmp_path, [FIRECRAWL], [first, second, second], submissions=[first, second])
    assert reconcile_costs(folder.root, {}, firecrawl_credits_used=5).exit_code == 0
    assert reconcile_costs(folder.root, {}, firecrawl_credits_used=4).exit_code == 1
    assert reconcile_costs(folder.root, {}, firecrawl_credits_used=6).exit_code == 1
    third = estimated("other", FIRECRAWL, cost=None)
    append_jsonl(folder.responses, third)
    assert reconcile_costs(folder.root, {}, firecrawl_credits_used=6).exit_code == 0
    assert vendor_step(finals(folder)[third.response_id]).cost_usd == pytest.approx(FIRECRAWL_CREDIT_USD)


@pytest.mark.parametrize("stored_as", ["asked_at", "original_start", "request_id", "ambiguous"])
def test_reusing_a_saved_search_does_not_add_a_vendor_charge(tmp_path: Path, stored_as: str) -> None:
    search = response("search", FIRECRAWL_SEARCH, cost=2 * FIRECRAWL_CREDIT_USD)
    if stored_as == "request_id":
        search = with_request_id(search, "search-request-id")
    failed_writer = search.model_copy(
        update={"status": "our_error", "error": "timeout", "text": None, "failed_step": "answer_writer"}
    )
    reused = search.model_copy(
        update={
            "response_id": "reused",
            "asked_at": search.started_at if stored_as == "asked_at" else None,
            "started_at": search.started_at
            if stored_as == "original_start"
            else search.started_at + timedelta(hours=1),
        }
    )
    tavily = estimated("other", TAVILY, request_id="req-1")
    folder = run_folder(
        tmp_path, [FIRECRAWL_SEARCH, TAVILY], [failed_writer, reused, tavily], submissions=[failed_writer]
    )
    http = RoutedHttp({tavily_url("req-1"): credits(3)})
    result = reconcile_costs(folder.root, ENV, firecrawl_credits_used=2, http=http)
    assert result.exit_code == 0
    assert result.rows[0].reconciled == 1
    excess = reconcile_costs(folder.root, ENV, firecrawl_credits_used=3, http=http)
    assert excess.exit_code == (0 if stored_as == "ambiguous" else 1)


def test_independently_reconciled_search_cost_is_an_exact_charge(tmp_path: Path) -> None:
    search = response("search", FIRECRAWL_SEARCH, cost=2 * FIRECRAWL_CREDIT_USD, cost_source="reconciled")
    folder = run_folder(tmp_path, [FIRECRAWL_SEARCH], [search], submissions=[search])
    assert reconcile_costs(folder.root, {}, firecrawl_credits_used=2).exit_code == 0
    assert reconcile_costs(folder.root, {}, firecrawl_credits_used=3).exit_code == 1


def test_superseded_whole_run_allocation_is_not_an_independent_charge(tmp_path: Path) -> None:
    folder = run_folder(tmp_path, [FIRECRAWL], [estimated("job", FIRECRAWL, cost=None)])
    assert reconcile_costs(folder.root, {}, firecrawl_credits_used=20).exit_code == 0
    append_jsonl(folder.responses, response("job", FIRECRAWL, cost=2 * FIRECRAWL_CREDIT_USD))
    assert reconcile_costs(folder.root, {}, firecrawl_credits_used=3).exit_code == 0
    assert reconcile_costs(folder.root, {}, firecrawl_credits_used=1).exit_code == 1


@pytest.mark.parametrize("measured_first", [False, True])
def test_saved_search_uses_one_independent_measurement(tmp_path: Path, measured_first: bool) -> None:
    original = estimated("search", FIRECRAWL_SEARCH, 2 * FIRECRAWL_CREDIT_USD)
    failure = original.model_copy(
        update={"status": "our_error", "failed_step": "answer_writer", "error": "writer", "text": None}
    )
    replay = original.model_copy(
        update={
            "response_id": "replay",
            "asked_at": original.started_at,
            "started_at": original.started_at + timedelta(hours=1),
        }
    )
    job = estimated("job", FIRECRAWL, cost=None)
    revised = reconciled(failure if measured_first else replay, 3 * FIRECRAWL_CREDIT_USD)
    folder = run_folder(tmp_path, [FIRECRAWL_SEARCH, FIRECRAWL], [failure, replay, revised, job])
    assert reconcile_costs(folder.root, {}, firecrawl_credits_used=10).exit_code == 0
    assert vendor_step(finals(folder)[job.response_id]).cost_usd == pytest.approx(7 * FIRECRAWL_CREDIT_USD)


def test_legacy_run_cannot_prove_there_were_no_unrecorded_charges(tmp_path: Path) -> None:
    job = response("job", FIRECRAWL, cost=2 * FIRECRAWL_CREDIT_USD)
    folder = run_folder(tmp_path, [FIRECRAWL], [job])
    folder.manifest.write_text(manifest(FIRECRAWL).model_dump_json(exclude={"firecrawl_submissions_logged"}))
    before = folder.responses.read_bytes()
    outcome = reconcile_costs(folder.root, {}, firecrawl_credits_used=5)
    assert outcome.exit_code == 0 and outcome.rejected_total is None
    assert "3 credits unaccounted for" in " ".join(outcome.notices)
    assert folder.responses.read_bytes() == before


@pytest.mark.parametrize("tracked", [False, True])
def test_fresh_search_after_writer_failure_keeps_both_charges(tmp_path: Path, tracked: bool) -> None:
    first = response("q", FIRECRAWL_SEARCH, cost=2 * FIRECRAWL_CREDIT_USD)
    if not tracked:
        first = with_request_id(first, "first")
    failure = first.model_copy(
        update={"status": "our_error", "failed_step": "answer_writer", "error": "writer", "text": None}
    )
    retry = response("q", FIRECRAWL_SEARCH, cost=2 * FIRECRAWL_CREDIT_USD)
    if not tracked:
        retry = with_request_id(retry, "second")
    job = estimated("job", FIRECRAWL)
    folder = run_folder(
        tmp_path,
        [FIRECRAWL_SEARCH, FIRECRAWL],
        [failure, retry, job],
        submissions=[failure, retry, job] if tracked else None,
    )
    assert reconcile_costs(folder.root, {}, firecrawl_credits_used=10).exit_code == 0
    assert vendor_step(finals(folder)[job.response_id]).cost_usd == pytest.approx(6 * FIRECRAWL_CREDIT_USD)
