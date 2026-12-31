"""`webench release benchmark`: each tool's suite asked, judged and boarded in one folder, within one cap that keeps a
reserve back, with its estimate and spend written per vendor config; the same command again resumes it."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from web_router.types import SearchResponse, SearchResult

from tests.benchmark_fakes import ENV, benchmark_runtime, write_settings
from tests.v2_root import SUITES, install_v2, v2_rows
from tests.vendor_fakes import FakeProviderError, FakeRouter, research_response, search_response
from webench import api
from webench.api.release_benchmark import BenchmarkPlan
from webench.cli import __main__ as cli
from webench.errors import BenchmarkNotReady, BenchmarkOverCap, UnknownVendorConfig

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ("exa.search@low", "exa.search@high")
ROWS = 63
QUESTIONS = ROWS * len(SUITES["v2-search"])
RESEARCH_CONFIG = """
[[vendor_config]]
vendor = "parallel"
tool = "research"
tier = "low"
params = { effort = "low" }
"""
VENDOR_USD = search_response().cost_usd
WRITER_USD = 0.001


def _runtime(router: FakeRouter) -> api.Runtime:
    return benchmark_runtime(router, writer_usd=WRITER_USD)


def _repo(tmp_path: Path, vendors: tuple[str, ...]) -> Path:
    shutil.copytree(ROOT / "data_sets", tmp_path / "data_sets")
    install_v2(tmp_path / "data_sets", ROWS)

    def keep(block: str) -> bool:
        ours = any(f'vendor = "{vendor}"' in block for vendor in vendors)
        return ours and 'tool = "search"' in block and "opt_in" not in block

    write_settings(tmp_path, keep, 'suites = { search = "v2-search" }\njudge_estimate_usd = 0.03')
    return tmp_path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return _repo(tmp_path, ("exa",))


@pytest.fixture
def two_vendors(tmp_path: Path) -> Path:
    return _repo(tmp_path, ("exa", "tavily"))


def _request(
    max_usd: float,
    reserve_usd: float = 0,
    results: str | None = None,
    limit: int = 0,
    check_keys: bool = False,
    skip_vendors: tuple[str, ...] = (),
) -> api.BenchmarkRequest:
    return api.BenchmarkRequest(
        out=Path("bench"),
        max_usd=max_usd,
        reserve_usd=reserve_usd,
        release=Path("release.toml"),
        results=results,
        limit=limit,
        check_keys=check_keys,
        skip_vendors=skip_vendors,
    )


def _live_keys(plan: BenchmarkPlan) -> api.Check:
    return next(check for check in plan.checks if check.name == "live keys")


REFUSED = FakeProviderError("HTTP 401: invalid key exa-secret-value-123456", kind="auth", status_code=401)


def test_a_folder_started_with_another_answer_writer_is_refused_before_any_call(root: Path) -> None:
    """Its answers would go to a run folder of their own, and the judge would read the first one and miss them."""
    api.benchmark(root, _request(max_usd=50), ENV, _runtime(FakeRouter(search_returns=search_response())))
    configs = root / "vendor_configs.toml"
    configs.write_text(configs.read_text().replace("results_chars = 30000", "results_chars = 20000"))
    router = FakeRouter(search_returns=search_response())

    with pytest.raises(BenchmarkNotReady, match="run folder: .*another answer writer or suite"):
        api.benchmark(root, _request(max_usd=50), ENV, _runtime(router))

    assert router.calls == []


def test_a_benchmark_asks_judges_and_boards_every_vendor_config_and_writes_its_spend(root: Path) -> None:
    router = FakeRouter(search_returns=search_response())
    out = api.benchmark(root, _request(max_usd=50, reserve_usd=15), ENV, _runtime(router))

    assert (out.result.result, out.result.stopped, api.exit_code_for_benchmark(out)) == ("complete", None, 0)
    assert len(router.calls) == QUESTIONS * len(CONFIGS)
    board = json.loads((out.out / out.result.boards["search"]).read_text())
    assert sorted(row["vendor_config"] for row in board["tools"]["search"]) == sorted(CONFIGS)
    cost = json.loads((out.out / "cost.json").read_text())
    search = cost["tools"]["search"]
    assert {row["vendor_config"]: row["actual_usd"] for row in search["vendor_configs"]} == {
        name: pytest.approx(QUESTIONS * VENDOR_USD) for name in CONFIGS
    }
    assert search["answer_writer"]["actual_usd"] == pytest.approx(QUESTIONS * len(CONFIGS) * WRITER_USD)
    assert all(row["estimate_usd"] is not None for row in search["vendor_configs"])
    assert search["judge"]["estimate_usd"] == pytest.approx(QUESTIONS * len(CONFIGS) * 0.03)
    assert search["judge"]["unknown_cost_calls"] == QUESTIONS * len(CONFIGS)
    assert (out.out / "estimate.json").is_file()


def _found() -> SearchResponse:
    """Router fakes' ``search_response`` as WebRouter's own model, which its server needs to reply with."""
    return SearchResponse(
        provider="exa",
        query="Who won?",
        results=[SearchResult(url="https://e.com/1", title="T1", content="X won. " * 2000)],
        cost_usd=VENDOR_USD,
        cost_source="reported",
    )


def test_a_benchmark_can_have_its_answers_written_from_the_servers_reply(root: Path) -> None:
    before = api.plan_benchmark(root, _request(max_usd=50), ENV)
    configs = root / "vendor_configs.toml"
    configs.write_text(configs.read_text().replace('results_as = "page_starts"', 'results_as = "server_reply"'))
    out = api.benchmark(root, _request(max_usd=50), ENV, _runtime(FakeRouter(search_returns=_found())))
    assert out.result.result == "complete"
    run_dir = out.out / out.cost.tools["search"].run
    assert run_dir.name != Path(before.estimate.tools["search"].run).name
    recorded = json.loads((run_dir / "run.json").read_text())["answer_writer"]
    assert (recorded["results_as"], len(recorded["server_reply_sha256"])) == ("server_reply", 64)
    raw = [json.loads(line) for path in (run_dir / "raw").glob("*.jsonl") for line in path.read_text().splitlines()]
    assert len(raw) == QUESTIONS * len(CONFIGS)
    assert "reads results as server_reply" in (run_dir / "summary.md").read_text()


def test_a_folder_whose_server_replies_differently_now_is_refused_naming_that_cause(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs = root / "vendor_configs.toml"
    configs.write_text(configs.read_text().replace('results_as = "page_starts"', 'results_as = "server_reply"'))
    api.benchmark(root, _request(max_usd=50), ENV, _runtime(FakeRouter(search_returns=_found())))
    monkeypatch.setenv("WEB_ROUTER_MCP_MAX_CHARS", "4000")
    router = FakeRouter(search_returns=_found())

    with pytest.raises(BenchmarkNotReady, match="run folder: .*WebRouter version, WEB_ROUTER_"):
        api.benchmark(root, _request(max_usd=50), ENV, _runtime(router))

    assert router.calls == []


@pytest.fixture
def key_file(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The repo's .env, the only place that holds the keys and a Bright Data zone the server masks in every reply."""
    configs = root / "vendor_configs.toml"
    configs.write_text(configs.read_text().replace('results_as = "page_starts"', 'results_as = "server_reply"'))
    monkeypatch.setenv("HOME", str(root / "home"))
    for name in (*ENV, "BRIGHTDATA_ZONE"):
        monkeypatch.delenv(name, raising=False)
    path = root / ".env"
    path.write_text("".join(f"{name}={value}\n" for name, value in {**ENV, "BRIGHTDATA_ZONE": "search"}.items()))
    return path


def _command(root: Path, router: FakeRouter, monkeypatch: pytest.MonkeyPatch, *flags: str) -> int:
    monkeypatch.setattr("webench.api.release_benchmark.Runtime", lambda: _runtime(router))
    return cli.run(["release", "benchmark", "--out", str(root / "bench"), "--max-usd", "50", *flags], root=root)


@pytest.mark.parametrize("flags", [("--check-keys",), ()])
def test_a_credential_only_in_an_env_file_leaves_the_answers_where_judging_and_boards_read(
    root: Path, key_file: Path, monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...]
) -> None:
    router = FakeRouter(search_returns=_found())
    assert _command(root, router, monkeypatch, *flags) == 0
    (run_json,) = (root / "bench").glob("*/run.json")
    result = json.loads((root / "bench" / "benchmark_result.json").read_text())
    assert result["boards"] == {"search": f"{run_json.parent.name}/board.json"}
    assert '"***-0001"' in next(iter((run_json.parent / "raw").glob("*.jsonl"))).read_text().replace("\\", "")


def test_a_benchmark_resumes_when_its_credential_moves_from_the_env_file_to_the_shell(
    root: Path, key_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _command(root, FakeRouter(search_returns=_found()), monkeypatch) == 0
    monkeypatch.setenv("BRIGHTDATA_ZONE", "search")
    key_file.write_text("".join(f"{name}={value}\n" for name, value in ENV.items()))
    again = FakeRouter(search_returns=_found())
    assert _command(root, again, monkeypatch) == 0
    assert again.calls == []


def test_a_folder_resumes_when_the_benchmarks_suites_are_listed_in_another_order(root: Path) -> None:
    release = root / "release.toml"
    both = 'suites = { search = "v2-search", research = "v2-research" }'
    release.write_text(release.read_text().replace('suites = { search = "v2-search" }', both))
    configs = root / "vendor_configs.toml"
    configs.write_text(configs.read_text() + RESEARCH_CONFIG)
    request = _request(max_usd=500, limit=1)
    router = FakeRouter(search_returns=search_response(), research_returns=research_response())
    api.benchmark(root, request, ENV, _runtime(router))
    release.write_text(release.read_text().replace(both, 'suites = { research = "v2-research", search = "v2-search" }'))
    plan = api.plan_benchmark(root, request, ENV)
    assert [check for check in plan.checks if check.name == "run folder"] == []


def test_a_benchmark_whose_estimate_and_reserve_dont_fit_the_cap_asks_nothing(root: Path) -> None:
    router = FakeRouter(search_returns=search_response())
    with pytest.raises(BenchmarkOverCap, match="--max-usd \\$10.00 is below"):
        api.benchmark(root, _request(max_usd=10, reserve_usd=5), ENV, _runtime(router))
    assert router.calls == []
    assert not (root / "bench").exists()


def test_a_benchmark_without_a_vendor_key_asks_nothing(root: Path) -> None:
    router = FakeRouter(search_returns=search_response())
    env = {name: value for name, value in ENV.items() if name != "EXA_API_KEY"}
    with pytest.raises(BenchmarkNotReady, match="EXA_API_KEY"):
        api.benchmark(root, _request(max_usd=50), env, _runtime(router))
    assert router.calls == []


def test_a_benchmark_stopped_at_its_cap_resumes_without_paying_for_an_answer_twice(root: Path) -> None:
    plan = api.plan_benchmark(root, _request(max_usd=50), ENV)
    assert plan.remaining_usd is not None
    tight = plan.remaining_usd + 1
    dearer = search_response()
    dearer.cost_usd = 0.1
    first = FakeRouter(search_returns=dearer)
    stopped = api.benchmark(root, _request(max_usd=tight), ENV, _runtime(first))
    assert stopped.result.result == "incomplete" and stopped.result.stopped is not None
    assert api.exit_code_for_benchmark(stopped) == 1
    assert stopped.spent_usd <= tight
    asked_first = {(query, json.dumps(params, sort_keys=True)) for _, query, params in first.calls}

    second = FakeRouter(search_returns=search_response())
    done = api.benchmark(root, _request(max_usd=50), ENV, _runtime(second))
    asked_second = {(query, json.dumps(params, sort_keys=True)) for _, query, params in second.calls}
    assert done.result.result == "complete"
    assert not asked_first & asked_second
    assert len(first.calls) + len(second.calls) == QUESTIONS * len(CONFIGS)
    vendor = sum(row.actual_usd for row in done.cost.tools["search"].vendor_configs)
    assert vendor == pytest.approx(len(first.calls) * 0.1 + len(second.calls) * VENDOR_USD)


def test_a_benchmark_uploads_its_folder_without_logs_or_locks(root: Path, tmp_path: Path) -> None:
    results = tmp_path / "uploaded"
    out = api.benchmark(
        root, _request(max_usd=50, results=str(results)), ENV, _runtime(FakeRouter(search_returns=search_response()))
    )
    uploaded = {path.relative_to(results).as_posix() for path in results.rglob("*") if path.is_file()}
    assert {"cost.json", "estimate.json", "benchmark_result.json", "index.json"} <= uploaded
    assert out.result.boards["search"] in uploaded
    assert not [name for name in uploaded if {"logs", "locks"} & set(name.split("/"))]


def test_the_benchmark_dry_run_shows_each_vendor_configs_estimate_as_its_own_process(root: Path) -> None:
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "webench.cli",
            "release",
            "benchmark",
            "--out",
            "bench",
            "--max-usd",
            "1",
            "--release",
            "release.toml",
            "--dry-run",
        ],
        cwd=root,
        env={"PATH": "/usr/bin:/bin", "HOME": str(root), **ENV},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1, done.stderr
    assert all(name in done.stdout for name in CONFIGS)
    assert "judge" in done.stdout and "NO  max-usd" in done.stdout
    assert not (root / "bench").exists()


def test_a_tool_the_cap_leaves_unasked_is_neither_judged_nor_boarded_and_the_cost_is_still_written(root: Path) -> None:
    head, *blocks = (ROOT / "vendor_configs.toml").read_text().split("[[vendor_config]]")
    research = [block for block in blocks if 'vendor = "parallel"' in block and 'tier = "low"' in block]
    research = [block for block in research if 'tool = "research"' in block]
    with (root / "vendor_configs.toml").open("a") as file:
        file.write("[[vendor_config]]" + research[0])
    (root / "release.toml").write_text(
        '[benchmark]\nsuites = { search = "v2-search", research = "v2-research" }\njudge_estimate_usd = 0.03\n'
    )
    plan = api.plan_benchmark(root, _request(max_usd=500), ENV)
    assert plan.remaining_usd is not None
    dearer = search_response()
    dearer.cost_usd = 1.0
    router = FakeRouter(search_returns=dearer, research_returns=research_response())
    out = api.benchmark(root, _request(max_usd=plan.remaining_usd + 1), ENV, _runtime(router))

    assert out.result.result == "incomplete" and out.result.stopped is not None
    assert not (out.out / out.cost.tools["research"].run).exists()
    assert list(out.result.boards) == ["search"]
    assert (out.out / "cost.json").is_file()
    assert out.cost.tools["research"].judge.actual_usd == 0


def test_a_limited_benchmark_asks_only_the_first_questions_of_each_suite_and_says_it_is_a_sample(root: Path) -> None:
    full = api.plan_benchmark(root, _request(max_usd=50), ENV)
    sample = api.plan_benchmark(root, _request(max_usd=50, limit=3), ENV)
    assert full.remaining_usd is not None and sample.remaining_usd is not None
    assert sample.remaining_usd < full.remaining_usd
    router = FakeRouter(search_returns=search_response())
    out = api.benchmark(root, _request(max_usd=sample.remaining_usd + 0.01, limit=3), ENV, _runtime(router))

    assert out.result.result == "complete" and out.result.limit == 3
    assert len(router.calls) == 3 * len(CONFIGS)
    assert json.loads((out.out / "estimate.json").read_text())["limit"] == 3
    assert json.loads((out.out / "benchmark_result.json").read_text())["limit"] == 3


@pytest.mark.parametrize("again", [0, 5])
def test_a_folder_started_with_one_limit_is_refused_with_another_before_any_call(root: Path, again: int) -> None:
    api.benchmark(root, _request(max_usd=50, limit=3), ENV, _runtime(FakeRouter(search_returns=search_response())))
    router = FakeRouter(search_returns=search_response())
    with pytest.raises(BenchmarkNotReady, match="--limit 3"):
        api.benchmark(root, _request(max_usd=50, limit=again), ENV, _runtime(router))
    assert router.calls == []


def test_the_benchmark_takes_a_limit_from_the_command_line_as_its_own_process(root: Path) -> None:
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "webench.cli",
            "release",
            "benchmark",
            "--out",
            "bench",
            "--max-usd",
            "50",
            "--limit",
            "2",
            "--release",
            "release.toml",
            "--dry-run",
        ],
        cwd=root,
        env={"PATH": "/usr/bin:/bin", "HOME": str(root), **ENV},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "a sample: the first 2 questions of each suite" in done.stdout


def test_the_dry_run_calls_no_vendor_unless_asked_to_check_the_keys(root: Path) -> None:
    router = FakeRouter(search_returns=search_response())
    plan = api.plan_benchmark(root, _request(max_usd=50), ENV, _runtime(router))
    assert router.calls == []
    assert "live keys" not in {check.name for check in plan.checks}


def test_checking_the_keys_asks_each_vendor_once_and_passes_on_an_answer(root: Path) -> None:
    router = FakeRouter(search_returns=search_response())
    plan = api.plan_benchmark(root, _request(max_usd=50, check_keys=True), ENV, _runtime(router))
    assert [call[2]["provider"] for call in router.calls] == ["exa"]
    check = _live_keys(plan)
    assert check.ok
    assert "exa" in check.detail


def test_a_key_the_vendor_refuses_fails_the_check_by_vendor_without_its_value(root: Path) -> None:
    router = FakeRouter(raises=REFUSED)
    check = _live_keys(api.plan_benchmark(root, _request(max_usd=50, check_keys=True), ENV, _runtime(router)))
    assert not check.ok
    assert "exa" in check.detail
    assert "401" in check.detail
    assert ENV["EXA_API_KEY"] not in check.detail


@pytest.mark.parametrize("kind", ["timeout", "upstream", "rate_limit"])
def test_a_probe_that_fails_for_another_reason_is_not_a_refused_key(root: Path, kind: str) -> None:
    router = FakeRouter(raises=FakeProviderError("slow", kind=kind))
    check = _live_keys(api.plan_benchmark(root, _request(max_usd=50, check_keys=True), ENV, _runtime(router)))
    assert check.ok
    assert kind in check.detail


def test_a_benchmark_with_a_refused_key_spends_nothing_past_the_probe(root: Path) -> None:
    router = FakeRouter(raises=REFUSED)
    with pytest.raises(BenchmarkNotReady, match="live keys: .*exa"):
        api.benchmark(root, _request(max_usd=50, check_keys=True), ENV, _runtime(router))
    assert len(router.calls) == 1
    assert not (root / "bench").exists()


def test_a_vendor_without_its_key_is_not_probed(root: Path) -> None:
    router = FakeRouter(search_returns=search_response())
    env = {name: value for name, value in ENV.items() if name != "EXA_API_KEY"}
    plan = api.plan_benchmark(root, _request(max_usd=50, check_keys=True), env, _runtime(router))
    assert router.calls == []
    assert _live_keys(plan).ok


def test_the_benchmark_takes_check_keys_from_the_command_line_as_its_own_process(root: Path) -> None:
    command = ["release", "benchmark", "--out", "bench", "--max-usd", "50", "--release", "release.toml"]
    done = subprocess.run(
        [sys.executable, "-m", "webench.cli", *command, "--check-keys", "--dry-run"],
        cwd=root,
        env={"PATH": "/usr/bin:/bin", "HOME": str(root)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert "live keys" in done.stdout, done.stdout + done.stderr


def test_a_skipped_vendor_is_neither_asked_nor_probed_nor_needs_its_key(two_vendors: Path) -> None:
    router = FakeRouter(search_returns=search_response())
    request = _request(max_usd=50, limit=2, check_keys=True, skip_vendors=("tavily",))
    out = api.benchmark(two_vendors, request, ENV, _runtime(router))
    assert (out.result.result, out.result.stopped) == ("complete", None)
    assert {call[2]["provider"] for call in router.calls} == {"exa"}
    board = json.loads((out.out / out.result.boards["search"]).read_text())
    assert sorted(row["vendor_config"] for row in board["tools"]["search"]) == sorted(CONFIGS)


def test_without_skipping_the_other_vendor_its_missing_key_still_stops_the_benchmark(two_vendors: Path) -> None:
    router = FakeRouter(search_returns=search_response())
    with pytest.raises(BenchmarkNotReady, match="TAVILY_API_KEY"):
        api.benchmark(two_vendors, _request(max_usd=50, limit=2), ENV, _runtime(router))
    assert router.calls == []


def test_skipping_a_vendor_no_config_has_is_refused_before_any_call(root: Path) -> None:
    router = FakeRouter(search_returns=search_response())
    with pytest.raises(UnknownVendorConfig, match="linkupp"):
        api.benchmark(root, _request(max_usd=50, check_keys=True, skip_vendors=("linkupp",)), ENV, _runtime(router))
    assert router.calls == []
    assert not (root / "bench").exists()


def test_the_benchmark_takes_skip_vendors_from_the_command_line_as_its_own_process(two_vendors: Path) -> None:
    command = ["release", "benchmark", "--out", "bench", "--max-usd", "50", "--release", "release.toml", "--dry-run"]
    command += ["--limit", "2"]
    env = {"PATH": "/usr/bin:/bin", "HOME": str(two_vendors), **ENV}

    def dry_run(*extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "webench.cli", *command, *extra],
            cwd=two_vendors,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    assert "TAVILY_API_KEY" in dry_run().stdout
    skipped = dry_run("--skip-vendors", "tavily")
    assert "TAVILY_API_KEY" not in skipped.stdout, skipped.stdout + skipped.stderr
    assert "exa.search@low" in skipped.stdout, skipped.stdout + skipped.stderr


def test_skipping_a_vendor_without_a_limit_is_refused_before_any_call(two_vendors: Path) -> None:
    router = FakeRouter(search_returns=search_response())
    with pytest.raises(BenchmarkNotReady, match="--skip-vendors.*--limit"):
        api.benchmark(two_vendors, _request(max_usd=50, skip_vendors=("tavily",)), ENV, _runtime(router))
    assert router.calls == []
    assert not (two_vendors / "bench").exists()


def test_a_benchmark_reads_each_suite_from_its_folder_under_the_datasets_location(root: Path, tmp_path: Path) -> None:
    datasets = tmp_path / "datasets"
    (datasets / "v2-search").mkdir(parents=True)
    entries = []
    for run in SUITES["v2-search"]:
        name = f"{run}.questions.jsonl"
        rows = [row for row in v2_rows(run, ROWS) if row["split"] == "test"][:2]
        (datasets / "v2-search" / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
        sha = hashlib.sha256((datasets / "v2-search" / name).read_bytes()).hexdigest()
        entries.append(
            f'[[files]]\nname = "{name}"\nsha256 = "{sha}"\nsource = "fixture"\nlicense = "Apache-2.0"\n'
            'tools = ["search"]\n'
        )
    (datasets / "v2-search" / "manifest.toml").write_text("\n".join(entries))
    shutil.rmtree(root / "data_sets" / "webrouter-v2")
    router = FakeRouter(search_returns=search_response())

    out = api.benchmark(
        root, _request(max_usd=50).model_copy(update={"datasets": str(datasets)}), ENV, _runtime(router)
    )

    assert out.result.result == "complete"
    assert len(router.calls) == 2 * len(SUITES["v2-search"]) * len(CONFIGS)
