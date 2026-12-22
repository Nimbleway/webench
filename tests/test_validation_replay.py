"""``validate replay``: a run's logged web calls planned by the base and the candidate build with no web call, compared
call by call, and priced from the candidate's method table."""

import json
import os
import socket
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import web_router
from pydantic_settings import get_subcommand
from web_router.routing.contract import Budget, RouteDecision, RouteRequest

from tests.validation_fakes import TABLE_ROWS, FakePlanner, calls_folder, checkout, ports
from webench.agent.web import REQUEST_CHARS
from webench.cli.__main__ import run
from webench.cli.settings import Validate, Webench
from webench.errors import ReplayPlannerFailed, ReplayPlannerTimedOut
from webench.store import RunFolder
from webench.validation.config import SideBuild
from webench.validation.environments import CandidateInstall
from webench.validation.replay import BUDGET_RULE, LoggedCall, Pick, Price, logged_calls, price_table, replay, summary
from webench.validation.replay_command import ReplayRequest, ReplayRuntime, replay_stage
from webench.validation.replay_planner import ProcessPlanner, planner_env
from webench.validation.replay_worker import (
    PLACEHOLDER_KEY,
    WORKER_MODULE,
    _pick,
    assume_configured,
    measured_providers,
    measured_tables,
)

SRC = Path(__file__).parents[1]
EXA = Pick(tool="search", backend="search:exa")
PARALLEL = Pick(tool="search", backend="search:parallel:turbo")
NIMBLE_HIGH = Pick(tool="research", backend="research:nimble", effort="high")


def logged(*requests: str) -> list[LoggedCall]:
    return [
        LoggedCall(agent_config="claude@candidate", prompt_id=f"q{n}", n=0, request=request, budget_left_usd=0.36)
        for n, request in enumerate(requests)
    ]


def test_agreement_is_the_share_of_calls_both_builds_route_alike_and_each_changed_call_is_listed() -> None:
    same = {request: EXA for request in ("a", "b", "c", "d")}
    base = FakePlanner(same)
    candidate = FakePlanner({**same, "d": NIMBLE_HIGH}, version="0.18.1")
    report = replay(logged("a", "b", "c", "d"), base, candidate)
    assert report.tool_agreement == 0.75
    assert report.pick_agreement == 0.75
    assert [(call.prompt_id, call.base.label, call.candidate.label) for call in report.changed] == [
        ("q3", "search:exa", "research:nimble@high")
    ]


def test_a_call_on_the_same_tool_with_another_provider_agrees_on_the_tool_only() -> None:
    report = replay(logged("a", "b"), FakePlanner({}), FakePlanner({"b": PARALLEL}))
    assert (report.tool_agreement, report.pick_agreement) == (1.0, 0.5)
    assert [call.candidate.label for call in report.changed] == ["search:parallel:turbo"]


def test_the_budget_left_at_a_call_is_its_answers_budget_less_the_earlier_calls_fees(tmp_path: Path) -> None:
    answers: dict[str, list[tuple[str, float | None]]] = {
        "q1": [("who", 0.01), ("unknown fee", None), ("third", 0.02), ("fourth", 0.5)],
        "q2": [("read", 0.0)],
    }
    calls = logged_calls(RunFolder(calls_folder(tmp_path / "calls", answers, budget=0.1)))
    assert [(call.prompt_id, call.n, call.request) for call in calls] == [
        ("q1", 0, "who"), ("q1", 1, "unknown fee"), ("q1", 2, "third"), ("q1", 3, "fourth"), ("q2", 0, "read"),
    ]  # fmt: skip
    assert [call.budget_left_usd for call in calls] == pytest.approx([0.1, 0.09, 0.09, 0.07, 0.1])


def test_a_legacy_call_without_request_text_still_spends_its_fee(tmp_path: Path) -> None:
    folder = RunFolder(calls_folder(tmp_path, {"q": [("old", 0.02), ("saved", 0.01)]}, budget=0.10))
    response = json.loads(folder.responses.read_text())
    del response["steps"][1]["request"]
    folder.responses.write_text(json.dumps(response) + "\n")
    calls = logged_calls(folder)
    base, candidate = FakePlanner({}), FakePlanner({})
    report = replay(calls, base, candidate, min_tool_agreement=1)
    assert report.gated_agreement == 0.5
    assert not report.passed
    assert report.errors == {"base": 0, "candidate": 0}
    assert report.changed == []
    assert report.missing_requests == [calls[0]]
    assert "missing request text: 1" in summary(report)
    assert report.predicted["candidate"].measured == 1
    legacy, call = calls
    assert legacy.request is None and not legacy.clipped
    assert base.asked == candidate.asked == [("saved", call.budget_left_usd)]
    assert (call.n, call.request) == (1, "saved")
    assert call.budget_left_usd == pytest.approx(0.08)


def test_the_budget_left_is_never_below_zero(tmp_path: Path) -> None:
    calls = logged_calls(RunFolder(calls_folder(tmp_path / "calls", {"q1": [("a", 0.5), ("b", 0.1)]}, budget=0.1)))
    assert [call.budget_left_usd for call in calls] == [0.1, 0.0]


def test_only_the_final_answer_of_each_question_is_replayed(tmp_path: Path) -> None:
    folder = calls_folder(tmp_path / "calls", {"q1": [("first try", 0.01)]})
    calls_folder(folder, {"q1": [("second try", 0.01)]})
    assert [call.request for call in logged_calls(RunFolder(folder))] == ["second try"]


def test_a_pick_with_no_row_in_the_candidates_table_is_unmeasured_not_scored_zero() -> None:
    base = FakePlanner({}, table=[])  # prices come from the candidate's table, never the base's
    candidate = FakePlanner({"b": Pick(tool="search", backend="search:brave")})
    report = replay(logged("a", "b"), base, candidate)
    priced = {side: report.predicted[side].model_dump() for side in ("base", "candidate")}
    assert priced["base"] == {"measured": 2, "unmeasured": {}, "quality": 0.7, "cost_usd": 0.004}
    assert priced["candidate"] == {"measured": 1, "unmeasured": {"search:brave": 1}, "quality": 0.7, "cost_usd": 0.004}


def test_the_older_provider_table_prices_search_tiers_by_their_id() -> None:
    provider_table = {
        "_about": "measured tiers",
        "search": [{"id": "search:exa:exa-lite+fast", "quality": 64.8, "usd_per_1k": 4.0}],
        "left_out": 3,
    }
    assert price_table(None, provider_table) == (
        "provider_table.json",
        {"search:exa:exa-lite+fast": Price(quality=0.648, cost_usd=0.004)},
    )
    assert price_table([], None) == (None, {})


def test_provider_search_prices_apply_only_when_the_method_table_has_no_search_rows() -> None:
    providers = {"search": [{"id": "search:brave", "quality": 63.0, "usd_per_1k": 5.0}]}
    research = [row for row in TABLE_ROWS if row["method"] == "research"]
    assert price_table(research, providers) == (
        "method_table.json and provider_table.json",
        {"research:nimble@high": Price(quality=0.9, cost_usd=0.5), "search:brave": Price(quality=0.63, cost_usd=0.005)},
    )
    assert price_table(TABLE_ROWS, providers) == price_table(TABLE_ROWS, None)


def test_method_table_rows_are_keyed_as_picks_are_labelled() -> None:
    _, prices = price_table(TABLE_ROWS, None)
    assert sorted(prices) == ["research:nimble@high", "search:exa", "search:parallel:turbo"]


def test_the_worker_assumes_every_provider_its_tables_measured() -> None:
    method_rows = [{"provider": "exa"}, {"provider": "parallel"}]
    provider_table = {"search": [{"id": "search:you:fast"}, {"id": "search:brave"}], "left_out": 3}
    assert measured_providers(method_rows, provider_table) == ["brave", "exa", "parallel", "you"]
    assert measured_providers(None, None) == []


def test_a_failed_plan_is_counted_apart_and_left_out_of_agreement() -> None:
    report = replay(logged("a", "b", "c"), FakePlanner({}, fails=("c",)), FakePlanner({"b": PARALLEL}))
    assert report.errors == {"base": 1, "candidate": 0}
    assert (report.planned, report.tool_agreement, report.pick_agreement) == (2, 1.0, 0.5)


def test_predictions_include_each_sides_successful_picks_when_the_other_side_fails() -> None:
    calls = logged("base only", "candidate measured", "candidate unmeasured")
    base = FakePlanner({}, fails=("candidate measured", "candidate unmeasured"))
    candidate = FakePlanner(
        {"candidate measured": NIMBLE_HIGH, "candidate unmeasured": Pick(tool="search", backend="search:brave")},
        fails=("base only",),
    )
    report = replay(calls, base, candidate)
    assert report.planned == 0
    assert report.predicted["base"].model_dump() == {"measured": 1, "unmeasured": {}, "quality": 0.7, "cost_usd": 0.004}
    assert report.predicted["candidate"].model_dump() == {
        "measured": 1,
        "unmeasured": {"search:brave": 1},
        "quality": 0.9,
        "cost_usd": 0.5,
    }


@pytest.mark.usefixtures("no_network")
def test_two_plans_without_a_runnable_backend_fail_the_agreement_gate() -> None:
    with web_router.WebRouter(router="data-driven", use_environment=False) as router:
        pick = Pick.model_validate(_pick(router, partial(Budget, time_limit_s=0, strict=True), "find a supplier", 0))
    report = replay(logged("a"), FakePlanner({"a": pick}), FakePlanner({"a": pick}), min_tool_agreement=1)
    assert not report.passed
    assert report.errors == {"base": 1, "candidate": 1}
    assert report.gated_agreement == 0 and report.planned == 0
    assert [call.base.error for call in report.changed] == ["no runnable backend for search"]


@pytest.mark.usefixtures("no_network")
@pytest.mark.parametrize("reason", ["router_timeout", "router_error", "router_invalid", "router_empty"])
def test_the_workers_error_includes_webrouters_reason_for_using_the_static_order(reason: str) -> None:
    class Decider:
        timeout_s = 10

        def route(self, req: RouteRequest) -> Any:
            if reason == "router_error":
                raise ValueError("cannot route")
            if reason == "router_invalid":
                return None
            return RouteDecision()

    budget = partial(Budget, time_limit_s=0 if reason == "router_timeout" else None)
    with web_router.WebRouter(router=Decider(), use_environment=False) as router:
        pick = Pick.model_validate(_pick(router, budget, "find a supplier", 0.1))
    assert pick.error is not None and reason in pick.error
    assert pick.backend is None


def test_the_summary_names_both_builds_the_budget_rule_agreement_predictions_and_changes() -> None:
    same = {request: EXA for request in ("a", "b", "c", "d")}
    report = replay(
        logged("a", "b", "c", "d"), FakePlanner(same), FakePlanner({**same, "d": NIMBLE_HIGH}, version="0.18.1")
    )
    assert summary(report) == (
        "replay: 4 logged web calls; no web call, no judge, no key\n"
        "  base       webrouter 0.18.0  sha256 000000000000  webrouter[all]==0.18.0\n"
        "  candidate  webrouter 0.18.1  sha256 000000000000  webrouter[all]==0.18.1\n"
        f"  {BUDGET_RULE}\n"
        "tool agreement     75.0% (3 of 4)\n"
        "provider and tier  75.0% (3 of 4)\n"
        "plan errors        base 0, candidate 0\n"
        "predicted per call, from the candidate's method_table.json:\n"
        "  base       quality 0.700  $0.0040  (4 measured)\n"
        "  candidate  quality 0.750  $0.1280  (4 measured)\n"
        "changed or failed calls: 1\n"
        "  q3 #0 claude@candidate  search:exa -> research:nimble@high\n"
        "gate: none (replay gates only with --min-tool-agreement)\n"
    )


def test_unmeasured_picks_are_named_in_the_summary() -> None:
    report = replay(logged("a"), FakePlanner({}), FakePlanner({"a": Pick(tool="search", backend="search:brave")}))
    assert "  candidate  quality -  $-  (0 measured; unmeasured: search:brave 1)\n" in summary(report)


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: Any, **__: Any) -> None:
        raise OSError("this test has no network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


class Planners:
    """Hands out the base or the candidate ``FakePlanner`` by the build asked for, and remembers each request."""

    def __init__(self, base: FakePlanner, candidate: FakePlanner) -> None:
        self.base, self.candidate = base, candidate
        self.asked: list[tuple[str, CandidateInstall | None]] = []

    def __call__(self, side: SideBuild, install: CandidateInstall | None, env: Any, logs: Path) -> FakePlanner:
        self.asked.append((side.webrouter, install))
        return self.base if install is None else self.candidate


@pytest.fixture
def root(tmp_path: Path) -> Path:
    checkout(tmp_path / "webrouter")
    calls_folder(tmp_path / "calls", {"q1": [("a", 0.01), ("b", 0.01)], "q2": [("c", 0.01), ("d", None)]})
    return tmp_path


def stage(root: Path, planners: Planners, **over: Any) -> Any:
    fields: dict[str, Any] = {"calls": str(root / "calls"), "baseline": "0.18.0", "cache": root / ".cache"}
    fields |= {"candidate_checkout": root / "webrouter", "candidate_release": "0.2.1"}
    request = ReplayRequest.model_validate({**fields, **over})
    return replay_stage(root, request, {}, ReplayRuntime(builds=ports(), planner=planners))


@pytest.mark.usefixtures("no_network")
def test_the_stage_plans_every_logged_call_with_both_builds_and_writes_its_report(root: Path) -> None:
    same = {request: EXA for request in "abcd"}
    planners = Planners(FakePlanner(same), FakePlanner({**same, "d": PARALLEL}, version="0.18.1"))
    outcome = stage(root, planners)
    assert planners.asked[0] == ("webrouter[all]==0.18.0", None)
    assert planners.asked[1][1] == CandidateInstall(checkout=root / "webrouter")
    assert [request for request, _ in planners.base.asked] == ["a", "b", "c", "d"]
    assert [left for _, left in planners.base.asked] == pytest.approx([0.36, 0.35, 0.36, 0.35])
    assert planners.candidate.asked == planners.base.asked
    assert planners.base.closed and planners.candidate.closed
    written = json.loads(outcome.report_path.read_text())
    assert (written["tool_agreement"], written["pick_agreement"], written["budget_rule"]) == (1.0, 0.75, BUDGET_RULE)
    assert outcome.report_path.is_relative_to(root / "runs" / "validation")
    assert outcome.exit_code == 0


def test_the_stage_gates_only_when_a_minimum_tool_agreement_is_set(root: Path) -> None:
    def outcome(**over: Any) -> Any:
        planners = Planners(FakePlanner({}), FakePlanner({"d": NIMBLE_HIGH}))
        return stage(root, planners, **over)

    assert outcome().exit_code == 0
    assert outcome(min_tool_agreement=0.7).exit_code == 0
    missed = outcome(min_tool_agreement=0.9)
    assert missed.exit_code == 1
    assert "gate: the same tool on 75.0% (3 of 4) of the logged calls is below 90.0%: FAILED" in summary(missed.report)


def test_replay_is_a_validate_stage_that_takes_calls_and_no_suite() -> None:
    settings = Webench(
        _cli_parse_args=["validate", "replay", "--calls", "runs/validation/x", "--min-tool-agreement=0.9"]
    )
    command = get_subcommand(settings)
    assert isinstance(command, Validate)
    assert (command.stage, command.calls, command.suite, command.min_tool_agreement) == (
        "replay", "runs/validation/x", None, 0.9,
    )  # fmt: skip


def test_invalid_minimum_agreement_prints_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["validate", "replay", "--min-tool-agreement", "1.2"]) == 2
    assert capsys.readouterr().err == "webench: validate.min-tool-agreement: Input should be less than or equal to 1\n"


def test_the_planners_environment_holds_no_key() -> None:
    storage = {"AWS_ACCESS_KEY_ID": "an-access-key-id", "AWS_PROFILE": "work", "AWS_SHARED_CREDENTIALS_FILE": "/c"}
    keys = {"EXA_API_KEY": "real-exa-key-123", "MY_TOKEN": "real-token-456"}
    env = planner_env({**keys, **storage, "HOME": "/h"}, src=SRC)
    assert env == {"HOME": "/h", "PYTHONPATH": str(SRC)}


class Constants:
    ENV_BY_PROVIDER = {"exa": "EXA_API_KEY", "you-mcp": None, "brave": "BRAVE_SEARCH_API_KEY"}
    EXTRACT_ENV_BY_PROVIDER = {"oxylabs": ("OXYLABS_USERNAME", "OXYLABS_PASSWORD"), "jina": ()}


def test_the_worker_assumes_only_the_method_tables_providers_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("EXA_API_KEY", "OXYLABS_USERNAME", "OXYLABS_PASSWORD", "BRAVE_SEARCH_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    names = assume_configured({"exa", "oxylabs", "jina", "you-mcp"}, Constants)
    assert names == ["EXA_API_KEY", "OXYLABS_PASSWORD", "OXYLABS_USERNAME"]
    assert all(os.environ[name] == PLACEHOLDER_KEY for name in names)
    assert "BRAVE_SEARCH_API_KEY" not in os.environ


def test_the_worker_plans_with_its_webrouter_offline_and_names_the_build(tmp_path: Path) -> None:
    env = planner_env({"PATH": "/usr/bin:/bin"}, src=SRC)
    command = [sys.executable, "-m", WORKER_MODULE]
    with ProcessPlanner(command, env=env, webrouter="webrouter[all]==x", log=tmp_path / "base.log") as planner:
        pick = planner.plan("who is the chief executive of Acme Corp?", 0.05)
        refused = planner.plan("", 0.05)
    assert pick.error is None and pick.tool == "search" and (pick.backend or "").startswith("search:")
    assert refused.error is not None and refused.tool is None
    assert f"plan failed: {refused.error}" in (tmp_path / "base.log").read_text()
    assert planner.build.version == web_router.__version__
    assert len(planner.build.sha256) == 64 and planner.build.webrouter == "webrouter[all]==x"
    assert planner.build.prices_from is not None and planner.prices
    assert {"exa", "parallel", "nimble"} <= set(planner.build.assumed_configured)


def test_the_worker_refuses_every_connection() -> None:
    code = "from webench.validation.replay_worker import block_network; block_network(); "
    code += "import socket; socket.create_connection(('127.0.0.1', 9))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode != 0 and "no network in a replay" in done.stderr


def test_a_call_either_build_failed_to_plan_counts_against_the_gate() -> None:
    candidate = FakePlanner({}, fails=("b", "c", "d"))
    report = replay(logged("a", "b", "c", "d"), FakePlanner({}), candidate, min_tool_agreement=0.5)
    assert (report.planned, report.tool_agreement, report.same_tool) == (1, 1.0, 1)
    assert not report.passed
    assert "gate: the same tool on 25.0% (1 of 4) of the logged calls is below 50.0%: FAILED" in summary(report)


def test_a_reused_folder_replays_only_the_latest_build_of_each_agent_config(tmp_path: Path) -> None:
    folder = calls_folder(tmp_path / "calls", {"q1": [("earlier candidate", 0.01)]}, webrouter="built:0.18.0+ab")
    calls_folder(folder, {"q1": [("latest candidate", 0.01)]}, webrouter="built:0.18.0+cd")
    assert [call.request for call in logged_calls(RunFolder(folder))] == ["latest candidate"]


def test_a_request_as_long_as_a_run_records_is_counted_as_maybe_clipped(tmp_path: Path) -> None:
    answers: dict[str, list[tuple[str, float | None]]] = {"q1": [("x" * REQUEST_CHARS, 0.01), ("short", 0.01)]}
    calls = logged_calls(RunFolder(calls_folder(tmp_path / "calls", answers)))
    report = replay(calls, FakePlanner({}), FakePlanner({}))
    assert report.clipped == 1
    assert f"  1 request is {REQUEST_CHARS} characters long" in summary(report)
    assert "characters long" not in summary(replay(logged("a"), FakePlanner({}), FakePlanner({})))


def test_the_summary_shows_control_characters_of_a_logged_name_escaped() -> None:
    call = LoggedCall(agent_config="claude@candidate", prompt_id="q\x1b[2J", n=0, request="a", budget_left_usd=0.1)
    report = replay([call], FakePlanner({}), FakePlanner({"a": PARALLEL}))
    assert "  q\\x1b[2J #0 claude@candidate  search:exa -> search:parallel:turbo\n" in summary(report)


def test_replays_of_other_models_or_calls_get_their_own_folder(root: Path) -> None:
    def report_path(**over: Any) -> Path:
        path: Path = stage(root, Planners(FakePlanner({}), FakePlanner({})), **over).report_path
        return path

    calls_folder(root / "elsewhere" / "calls", {"q1": [("a", 0.01)]})
    paths = {report_path(), report_path(models=["claude"]), report_path(calls=str(root / "elsewhere" / "calls"))}
    assert len(paths) == 3


def silent_planner(tmp_path: Path, code: str, **timeouts: float) -> ProcessPlanner:
    env = planner_env({"PATH": "/usr/bin:/bin"}, src=SRC)
    return ProcessPlanner([sys.executable, "-c", code], env=env, webrouter="webrouter[all]==x", log=tmp_path / "x.log",
                          **timeouts)  # fmt: skip


def test_a_planner_that_never_says_hello_is_stopped_at_its_deadline(tmp_path: Path) -> None:
    planner = silent_planner(tmp_path, "import time; time.sleep(60)", start_timeout_s=0.5)
    with pytest.raises(ReplayPlannerTimedOut, match="said nothing for 0.5 s"):
        planner.start()
    assert planner.process is not None and planner.process.poll() is not None


HELLO_THEN = "import json, sys, time; print(json.dumps({'version': '1', 'sha256': 'x'}), flush=True); "


def test_a_planner_that_stops_answering_is_stopped_at_its_deadline(tmp_path: Path) -> None:
    planner = silent_planner(tmp_path, HELLO_THEN + "time.sleep(60)", plan_timeout_s=0.5).start()
    with pytest.raises(ReplayPlannerTimedOut):
        planner.plan("a", 0.1)
    assert planner.process is not None and planner.process.poll() is not None


def test_a_planner_that_ended_mid_replay_fails_with_its_logs_end(tmp_path: Path) -> None:
    planner = silent_planner(tmp_path, HELLO_THEN + "sys.exit('the build broke')").start()
    planner.process.wait()  # type: ignore[union-attr]
    with pytest.raises(ReplayPlannerFailed, match="the build broke"):
        planner.plan("a", 0.1)
    planner.close()


def test_a_planner_whose_hello_names_no_build_is_stopped(tmp_path: Path) -> None:
    planner = silent_planner(tmp_path, "print('{}', flush=True); import time; time.sleep(60)")
    with pytest.raises(KeyError):
        planner.start()
    assert planner.process is not None and planner.process.poll() is not None


def test_only_the_workers_replies_reach_its_stdout() -> None:
    code = "from webench.validation.replay_worker import reply_stream; out = reply_stream(); "
    code += 'print(\'{"a library": "printing"}\'); out.write(\'{"tool": "search"}\\n\'); out.flush()'
    env = planner_env({"PATH": "/usr/bin:/bin"}, src=SRC)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert done.stdout == '{"tool": "search"}\n' and "a library" in done.stderr


def test_the_worker_reads_the_tables_its_release_names(tmp_path: Path) -> None:
    data = tmp_path / "data" / "data_driven"
    data.mkdir(parents=True)
    manifest = {"method_table": {"file": "methods-2.json"}, "provider_table": {"file": "providers-2.json"}}
    (data / "manifest.json").write_text(json.dumps(manifest))
    (data / "methods-2.json").write_text(json.dumps({"rows": [{"provider": "exa"}]}))
    (data / "providers-2.json").write_text(json.dumps({"search": [{"id": "search:you:fast"}]}))
    (data / "provider_table.json").write_text(json.dumps({"search": [{"id": "search:stale"}]}))
    assert measured_tables(tmp_path / "data/data_driven") == (
        [{"provider": "exa"}],
        {"search": [{"id": "search:you:fast"}]},
    )


def test_a_release_with_no_manifest_entry_reads_the_tables_by_their_usual_names(tmp_path: Path) -> None:
    data = tmp_path / "data" / "data_driven"
    data.mkdir(parents=True)
    (data / "provider_table.json").write_text(json.dumps({"search": [{"id": "search:brave"}]}))
    assert measured_tables(tmp_path / "data/data_driven") == (None, {"search": [{"id": "search:brave"}]})


def test_a_call_both_builds_failed_to_plan_is_listed_with_both_reasons() -> None:
    report = replay(logged("a", "b"), FakePlanner({}, fails=("b",)), FakePlanner({}, fails=("b",)))
    assert [(call.prompt_id, call.base.error, call.candidate.error) for call in report.changed] == [
        ("q1", "ValueError: refused", "ValueError: refused")
    ]
    assert "changed or failed calls: 1\n  q1 #0 claude@candidate  error -> error\n" in summary(report)


def test_manifest_omission_disables_an_old_provider_file(tmp_path: Path) -> None:
    data = tmp_path / "data/data_driven"
    data.mkdir(parents=True)
    (data / "manifest.json").write_text("{}")
    (data / "provider_table.json").write_text('{"search": [{"id": "search:stale"}]}')
    assert measured_tables(tmp_path / "data/data_driven") == (None, None)


def test_gateway_is_not_inherited_by_replay() -> None:
    assert "AGENTCORE_GATEWAY_URL" not in planner_env({"AGENTCORE_GATEWAY_URL": "configured"}, src=SRC)


def test_failed_replay_retains_the_previous_reports_logs(root: Path) -> None:
    class Logging(Planners):
        fail = False

        def __call__(self, side: SideBuild, install: CandidateInstall | None, env: Any, logs: Path) -> FakePlanner:
            logs.parent.mkdir(parents=True, exist_ok=True)
            logs.write_text("new attempt" if self.fail else "completed attempt")
            if self.fail:
                raise RuntimeError("setup failed")
            return super().__call__(side, install, env, logs)

    planners = Logging(FakePlanner({}), FakePlanner({}))
    path = stage(root, planners).report_path
    report = path.read_bytes()
    [base] = path.parent.rglob("base.log")
    planners.fail = True
    with pytest.raises(RuntimeError, match="setup failed"):
        stage(root, planners)
    assert path.read_bytes() == report
    assert base.read_text() == "completed attempt"


def test_planner_error_escapes_control_characters(tmp_path: Path) -> None:
    planner = silent_planner(tmp_path, "pass")
    planner.log.write_text("hello\x1b[2J")
    assert "\x1b" not in str(planner._ended())


def test_worker_noise_does_not_reset_the_deadline(tmp_path: Path) -> None:
    code = "import time;\nfor _ in range(8):\n print('loading', flush=True); time.sleep(.1)\nprint('{}', flush=True)"
    planner = silent_planner(tmp_path, code, start_timeout_s=0.35)
    with pytest.raises(ReplayPlannerTimedOut):
        planner.start()


def test_request_write_shares_the_plan_deadline(tmp_path: Path) -> None:
    planner = silent_planner(tmp_path, HELLO_THEN + "time.sleep(1)", plan_timeout_s=0.2).start()
    try:
        with pytest.raises(ReplayPlannerTimedOut):
            planner.plan("a" * 2_000_000, 0.1)
    finally:
        planner.close()
