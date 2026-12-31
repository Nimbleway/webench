"""A ``[pair_tools]`` suite through the real CLI, dry run and run alike: which folder a run lands in once a paired
config changed or the suite gained or lost its pair, and that the dry run names the folder the run then writes.
Only the edges are fakes (WebRouter, the HTTP client, litellm's completion): no network, no keys.
"""

import json
import shutil
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from tests.fixtures import FakeClock, FakeSleeper
from tests.judge_fakes import FakeJudge, scorer
from tests.v2_root import V2_ROOT
from tests.vendor_fakes import (
    JINA_BODY,
    FakeCompletion,
    FakeHttp,
    FakeHttpResponse,
    FakeRouter,
    price_for,
    research_response,
    search_response,
)
from webench import api
from webench.answer_writer import AnswerWriter
from webench.cli import __main__ as cli
from webench.config import VendorConfigs
from webench.models import Response, RunManifest, Vertical
from webench.rules import final_responses
from webench.store import RunFolder, read_jsonl
from webench.tools import CallContext, ToolAdapter, build_tools

ROOT = V2_ROOT
SEARCH, RESEARCH, OTHER_RESEARCH = "nimble.search@base", "nimble.research@medium", "nimble.research@high"
PLAIN = 'name = "pairs"\nmanifests = ["webrouter-v2/scale_r21.toml", "webrouter-v2/scale_s21.toml"]\n'
PAIRED = PLAIN + '\n[pair_tools]\nsearch = "{search}"\nresearch = "{research}"\n'
LIMIT = 2

Webench = Callable[..., tuple[int, str]]


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data_sets = tmp_path / "data_sets"
    (data_sets / "suites").mkdir(parents=True)
    (data_sets / "webrouter-v2").symlink_to(ROOT / "data_sets" / "webrouter-v2")
    shutil.copy(ROOT / "vendor_configs.toml", tmp_path / "vendor_configs.toml")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NIMBLE_API_KEY", "nimble-secret-value-123456")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-secret-value-123456")
    for other in ("EXA_API_KEY", "PARALLEL_API_KEY", "TAVILY_API_KEY", "VALAR_API_KEY"):
        monkeypatch.setenv(other, "offline-test-key")
    return tmp_path


@pytest.fixture
def vendor(monkeypatch: pytest.MonkeyPatch) -> FakeRouter:
    router = FakeRouter(search_returns=search_response(), research_returns=research_response())

    @asynccontextmanager
    async def tools(env: Mapping[str, str], configs: VendorConfigs) -> AsyncIterator[Mapping[Vertical, ToolAdapter]]:
        api.export_env(env)
        writer = AnswerWriter(configs.answer_writer, completion=FakeCompletion(), cost=lambda _: 0.001)
        http = FakeHttp(FakeHttpResponse(200, JINA_BODY))
        yield build_tools(
            CallContext(
                router=router,
                http=http,
                answer_writer=writer,
                price_for=price_for,
                results_as=configs.answer_writer.results_as,
            )
        )

    def offline() -> api.Runtime:
        return api.Runtime(
            tools=tools,
            scorer=lambda env, policy: scorer(FakeJudge(), policy=policy),
            clock=FakeClock(),
            sleeper=FakeSleeper(),
            versions=lambda: {"webench": "test"},
        )

    monkeypatch.setattr("webench.api.commands.Runtime", offline)
    return router


@pytest.fixture
def webench(root: Path, vendor: FakeRouter, capsys: pytest.CaptureFixture[str]) -> Webench:
    def command(*argv: str) -> tuple[int, str]:
        code = cli.run([*argv, "--limit", str(LIMIT)], root=root)
        captured = capsys.readouterr()
        return code, captured.out + captured.err

    return command


def pair_the_suite(root: Path, search: str = SEARCH, research: str = RESEARCH) -> None:
    (root / "data_sets" / "suites" / "pairs.toml").write_text(PAIRED.format(search=search, research=research))


def unpair_the_suite(root: Path) -> None:
    (root / "data_sets" / "suites" / "pairs.toml").write_text(PLAIN)


def change_the_search_config(root: Path) -> None:
    toml = root / "vendor_configs.toml"
    base = 'vendor = "nimble"\ntool = "search"\ntier = "base"\nparams = { max_results = 10,'
    assert base in toml.read_text()
    toml.write_text(toml.read_text().replace(base, base.replace("max_results = 10", "max_results = 20")))


def folder_of(output: str) -> Path:
    return Path(output.splitlines()[0])


def recorded(folder: Path) -> RunManifest:
    return RunManifest.model_validate_json(RunFolder(folder).manifest.read_text())


def answered(folder: Path) -> dict[str, int]:
    finals = final_responses(read_jsonl(RunFolder(folder).responses, Response))
    counts: dict[str, int] = {}
    for response in finals.values():
        assert response.status == "ok"
        counts[response.vendor_config] = counts.get(response.vendor_config, 0) + 1
    return counts


def planned_then_run(webench: Webench, *argv: str) -> Path:
    planned_code, planned = webench(*argv, "--dry-run")
    assert planned_code == 0, planned
    code, ran = webench(*argv)
    assert code == 0, ran
    assert folder_of(ran) == folder_of(planned)
    return folder_of(ran)


def refused_alike(webench: Webench, *argv: str) -> str:
    planned_code, planned = webench(*argv, "--dry-run")
    code, ran = webench(*argv)
    assert (planned_code, code) == (2, 2), planned + ran
    reason = next(line for line in planned.splitlines() if line.startswith("webench: ")).removeprefix("webench: ")
    assert reason in ran
    return reason


def test_both_tools_of_a_pair_share_one_folder_named_or_not(root: Path, webench: Webench) -> None:
    pair_the_suite(root)
    named = planned_then_run(webench, "run", "search", "--suite", "pairs", "--name", "e2e")
    assert named.name.endswith("-e2e")
    assert planned_then_run(webench, "run", "research", "--suite", "pairs", "--name", "e2e") == named
    assert planned_then_run(webench, "run", "research", "--suite", "pairs") == named
    assert answered(named) == {SEARCH: LIMIT, RESEARCH: LIMIT}
    assert recorded(named).pair_tools == {"search": SEARCH, "research": RESEARCH}


def test_a_fresh_name_after_a_paired_config_changed_runs_in_a_folder_of_its_own(root: Path, webench: Webench) -> None:
    pair_the_suite(root)
    first = planned_then_run(webench, "run", "search", "--suite", "pairs")
    before = RunFolder(first).manifest.read_bytes()
    change_the_search_config(root)

    reason = refused_alike(webench, "run", "search", "--suite", "pairs")
    assert f"{SEARCH} changed" in reason and "--name" in reason

    fresh = planned_then_run(webench, "run", "search", "--suite", "pairs", "--name", "fresh")
    assert fresh != first and fresh.name.endswith("-fresh")
    assert planned_then_run(webench, "run", "research", "--suite", "pairs", "--name", "fresh") == fresh
    assert answered(fresh) == {SEARCH: LIMIT, RESEARCH: LIMIT}
    assert len(recorded(fresh).vendor_configs) == 2
    assert RunFolder(first).manifest.read_bytes() == before
    assert answered(first) == {SEARCH: LIMIT}


def test_a_fresh_name_after_the_suite_gains_a_pair_runs_the_pair_in_a_folder_of_its_own(
    root: Path, webench: Webench
) -> None:
    unpair_the_suite(root)
    ordinary = planned_then_run(webench, "run", "search", "--suite", "pairs", "--vendor-configs", SEARCH)
    before = RunFolder(ordinary).manifest.read_bytes()
    pair_the_suite(root)

    reason = refused_alike(webench, "run", "research", "--suite", "pairs")
    assert "made without [pair_tools]" in reason and "--name" in reason

    paired = planned_then_run(webench, "run", "research", "--suite", "pairs", "--name", "paired")
    assert paired != ordinary and paired.name.endswith("-paired")
    assert recorded(paired).pair_tools == {"search": SEARCH, "research": RESEARCH}
    assert answered(paired) == {RESEARCH: LIMIT}
    assert RunFolder(ordinary).manifest.read_bytes() == before


def test_a_fresh_name_after_the_suite_loses_its_pair_runs_an_ordinary_folder(root: Path, webench: Webench) -> None:
    pair_the_suite(root)
    paired = planned_then_run(webench, "run", "search", "--suite", "pairs")
    before = RunFolder(paired).manifest.read_bytes()
    unpair_the_suite(root)

    reason = refused_alike(webench, "run", "search", "--suite", "pairs", "--vendor-configs", SEARCH)
    assert "made with [pair_tools]" in reason and "--name" in reason

    ordinary = planned_then_run(
        webench, "run", "search", "--suite", "pairs", "--vendor-configs", SEARCH, "--name", "plain"
    )
    assert ordinary != paired and recorded(ordinary).pair_tools == {}
    assert RunFolder(paired).manifest.read_bytes() == before


def test_a_suite_that_pairs_other_configs_now_never_continues_the_old_pair_under_its_name(
    root: Path, webench: Webench
) -> None:
    pair_the_suite(root)
    first = planned_then_run(webench, "run", "search", "--suite", "pairs")
    pair_the_suite(root, research=OTHER_RESEARCH)

    reason = refused_alike(webench, "run", "research", "--suite", "pairs")
    assert RESEARCH in reason and OTHER_RESEARCH in reason and "--name" in reason

    other = planned_then_run(webench, "run", "research", "--suite", "pairs", "--name", "high")
    assert other != first and answered(other) == {OTHER_RESEARCH: LIMIT}


def test_run_continues_a_folder_as_it_was_made_whatever_the_suite_pairs_now(root: Path, webench: Webench) -> None:
    pair_the_suite(root)
    paired = planned_then_run(webench, "run", "search", "--suite", "pairs")
    pair_the_suite(root, research=OTHER_RESEARCH)
    assert planned_then_run(webench, "run", "research", "--run", str(paired)) == paired
    assert answered(paired) == {SEARCH: LIMIT, RESEARCH: LIMIT}

    code, refusal = webench("run", "research", "--run", str(paired), "--vendor-configs", OTHER_RESEARCH, "--dry-run")
    assert code == 2 and "run.json" in refusal and "suite pairs's [pair_tools]" not in refusal


def test_run_continues_a_folder_made_before_pairs_as_the_ordinary_run_it_is(root: Path, webench: Webench) -> None:
    unpair_the_suite(root)
    legacy = planned_then_run(webench, "run", "search", "--suite", "pairs", "--vendor-configs", SEARCH)
    manifest = json.loads(RunFolder(legacy).manifest.read_text())
    del manifest["pair_tools"]  # a run.json written before the field existed
    RunFolder(legacy).manifest.write_text(json.dumps(manifest))
    pair_the_suite(root)

    _, planned = webench("run", "search", "--run", str(legacy), "--vendor-configs", SEARCH, "--dry-run")
    assert "Total: 0 calls" in planned  # its two search questions are answered: nothing of the pair's is planned
    assert planned_then_run(webench, "run", "search", "--run", str(legacy), "--vendor-configs", SEARCH) == legacy
    assert answered(legacy) == {SEARCH: LIMIT}
    assert "pair_tools" not in json.loads(RunFolder(legacy).manifest.read_text()) or not recorded(legacy).pair_tools


def test_a_run_and_its_later_resume_agree_on_a_credential_only_the_env_file_holds(root: Path, webench: Webench) -> None:
    """The server masks the credential's value in its reply, whose digest is part of the run's hash."""
    toml = root / "vendor_configs.toml"
    toml.write_text(toml.read_text().replace('results_as = "page_starts"', 'results_as = "server_reply"'))
    (root / ".env").write_text("BRIGHTDATA_ZONE=search\n")
    unpair_the_suite(root)
    folder = planned_then_run(webench, "run", "research", "--suite", "pairs", "--vendor-configs", RESEARCH)
    code, resumed = webench("run", "research", "--run", str(folder), "--vendor-configs", RESEARCH)
    assert code == 0, resumed
    assert folder_of(resumed) == folder
