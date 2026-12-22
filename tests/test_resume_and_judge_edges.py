"""Resume and judge edge cases found by a bug hunt: each failed before its fix."""

import hashlib
import json
import shutil
from collections import defaultdict
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from tests.fixtures import FakeClock, FakeSleeper, response
from tests.judge_fakes import FakeJudge, scorer
from tests.runner_fakes import FakeTool, FakeVendor
from tests.test_api_commands import SECRETS, fake_runtime, root  # noqa: F401  (root is a fixture)
from webench import api
from webench.api import RunRequest, Runtime
from webench.errors import LockHeld, RunHashChanged, SuiteMismatch, WebenchError
from webench.models import Response, Vertical
from webench.scoring.policy import DEFAULT_POLICY
from webench.store import RunFolder, read_jsonl
from webench.store.locks import FileLock
from webench.store.records import FolderSink
from webench.tools import ToolAdapter

REQ = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"])
PARALLEL_LOW = 'vendor = "parallel"\ntool = "research"\ntier = "low"\nparams = { effort = "low" }'


def test_appends_after_a_crash_mid_line_keep_the_folder_readable(tmp_path: Path) -> None:
    folder = RunFolder(tmp_path)
    folder.responses.write_text(response("q1").model_dump_json() + "\n" + '{"schema_version": 1, "resp')
    sink = FolderSink(folder)
    sink.append_response(response("q2"))
    sink.append_response(response("q3"))
    assert [r.prompt_id for r in read_jsonl(folder.responses, Response)] == ["q1", "q2", "q3"]


def test_resuming_after_the_run_hash_changed_is_refused(root: Path) -> None:  # noqa: F811
    first = api.run(root, REQ, SECRETS, fake_runtime())
    toml = root / "vendor_configs.toml"
    toml.write_text(toml.read_text().replace('model = "claude-sonnet-5-5"', 'model = "claude-other"', 1))
    with pytest.raises(RunHashChanged, match="start a new run"):
        api.run(root, REQ.model_copy(update={"suite": None, "run": first.run_dir}), SECRETS, fake_runtime())
    assert sorted(p.name for p in first.run_dir.parent.iterdir()) == [first.run_dir.name]  # no new, paid folder


def test_changed_params_are_judged_and_on_the_board(root: Path) -> None:  # noqa: F811
    first = api.run(root, REQ, SECRETS, fake_runtime())
    toml = root / "vendor_configs.toml"
    edited = PARALLEL_LOW.replace('{ effort = "low" }', '{ effort = "low", include_domains = ["example.com"] }')
    toml.write_text(toml.read_text().replace(PARALLEL_LOW, edited, 1))
    api.run(root, REQ.model_copy(update={"suite": None, "run": first.run_dir}), SECRETS, fake_runtime())
    judged = api.judge(first.run_dir, SECRETS, workers=1, runtime=fake_runtime())
    assert judged.unscored == 0


def test_a_folder_without_run_json_is_a_webench_error(tmp_path: Path) -> None:
    with pytest.raises(WebenchError, match="isn't a run folder"):
        api.judge(tmp_path, SECRETS, workers=1, runtime=fake_runtime())
    with pytest.raises(WebenchError, match="isn't a run folder"):
        api.board(tmp_path)


def test_a_second_judge_on_the_same_folder_is_refused(root: Path) -> None:  # noqa: F811
    first = api.run(root, REQ, SECRETS, fake_runtime())
    rt = fake_runtime()
    verdict_file = RunFolder(first.run_dir).verdicts(rt.scorer(SECRETS, DEFAULT_POLICY).scorer_version)
    verdict_file.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(verdict_file, owner="another judge", clock=rt.clock), pytest.raises(LockHeld):
        api.judge(first.run_dir, SECRETS, workers=1, runtime=rt)


def test_a_run_refused_for_another_writer_leaves_run_json_alone(root: Path) -> None:  # noqa: F811
    first = api.run(root, REQ, SECRETS, fake_runtime())
    folder = RunFolder(first.run_dir)
    before = folder.manifest.read_text()
    high = REQ.model_copy(update={"vendor_configs": ["parallel.research@high"]})
    with FileLock(folder.responses, owner="another run", clock=fake_runtime().clock), pytest.raises(LockHeld):
        api.run(root, high, SECRETS, fake_runtime())
    assert folder.manifest.read_text() == before  # parallel.research@high never ran: run.json doesn't list it


def _mixed_suite_root(tmp_path: Path) -> Path:
    """A root whose one suite, ``mixed``, has a search prompt and a research prompt in one file."""
    shutil.copy(Path(__file__).resolve().parents[1] / "vendor_configs.toml", tmp_path / "vendor_configs.toml")
    data = tmp_path / "data_sets"
    (data / "mixed").mkdir(parents=True)
    (data / "suites").mkdir()
    rows = [
        {"id": "s1", "tool": "search", "query": "a search prompt", "split": "test"},
        {"id": "r1", "tool": "research", "query": "a research prompt", "split": "test"},
    ]
    body = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (data / "mixed" / "p.jsonl").write_bytes(body)
    sha = hashlib.sha256(body).hexdigest()
    (data / "mixed" / "p.toml").write_text(f'source = "p.jsonl"\nsha256 = "{sha}"\ntools = ["search", "research"]\n')
    (data / "suites" / "mixed.toml").write_text('name = "mixed"\nmanifests = ["mixed/p.toml"]\n')
    return tmp_path


def _both_tools_runtime() -> Runtime:
    @asynccontextmanager
    async def tools(env: Mapping[str, str], configs: object) -> AsyncIterator[Mapping[Vertical, ToolAdapter]]:
        yield {
            "search": FakeTool("search", defaultdict(FakeVendor)),
            "research": FakeTool("research", defaultdict(FakeVendor)),
        }

    return Runtime(
        tools=tools,
        scorer=lambda env, policy: scorer(FakeJudge(), policy=policy),
        clock=FakeClock(),
        sleeper=FakeSleeper(),
        versions=lambda: {"webench": "test"},
    )


def test_both_tools_of_a_mixed_suite_are_judged_and_on_the_board(tmp_path: Path) -> None:
    mixed = _mixed_suite_root(tmp_path)
    env = {**SECRETS, "PARALLEL_API_KEY": "-".join(("parallel", "test", "value"))}
    search = RunRequest(tool="search", suite="mixed", vendor_configs=["exa.search@high"])
    research = RunRequest(tool="research", suite="mixed", vendor_configs=["parallel.research@low"])
    first = api.run(mixed, search, env, _both_tools_runtime())
    second = api.run(mixed, research, env, _both_tools_runtime())
    assert first.run_dir == second.run_dir  # the run hash has no tool: one folder for the suite
    judged = api.judge(second.run_dir, env, workers=1, runtime=_both_tools_runtime())
    assert (judged.scored, judged.unscored) == (2, 0)
    board = json.loads(api.board(second.run_dir).board_json.read_text())
    assert {tool: [row["n_answered"] for row in rows] for tool, rows in board["tools"].items()} == {
        "search": [1],
        "research": [1],
    }


def test_a_run_of_a_suite_given_by_path_resumes_with_that_path(root: Path) -> None:  # noqa: F811
    """run.json holds the suite's name, never the path it was given by: the two are compared by name."""
    by_path = REQ.model_copy(update={"suite": str(root / "data_sets" / "suites" / "v2-research.toml")})
    first = api.run(root, by_path, SECRETS, fake_runtime())
    resumed = by_path.model_copy(update={"run": first.run_dir, "limit": 2})
    assert all(check.ok for check in api.checks(root, resumed, SECRETS) if check.name in ("run folder", "suite"))
    again = api.run(root, resumed, SECRETS, fake_runtime())
    assert (again.run_dir, again.counts.ok) == (first.run_dir, 2)


def test_a_run_of_a_suite_file_outside_suites_resumes_by_run_alone(root: Path) -> None:  # noqa: F811
    """`--run <folder>` with no --suite: the checks load the suite from run.json's suite_path, as the run does. Its
    name is neither its file's nor a suite in data_sets/suites/, so looking it up by name would refuse the resume."""
    suite = root / "mine.toml"
    suite.write_text('name = "my-suite"\nmanifests = ["webrouter-v2/scale_r21.toml"]\n')
    first = api.run(root, REQ.model_copy(update={"suite": str(suite)}), SECRETS, fake_runtime())
    resumed = REQ.model_copy(update={"suite": None, "run": first.run_dir, "limit": 2})
    found = {check.name: check for check in api.checks(root, resumed, SECRETS)}
    assert found["suite"].ok and found["run folder"].ok, (found["suite"].detail, found["run folder"].detail)
    assert found["suite"].detail.startswith("my-suite:") and found["vendor keys"].ok
    again = api.run(root, resumed, SECRETS, fake_runtime())
    assert (again.run_dir, again.counts.ok) == (first.run_dir, 2)


def test_resuming_with_another_suite_is_refused(root: Path) -> None:  # noqa: F811
    first = api.run(root, REQ, SECRETS, fake_runtime())
    other = REQ.model_copy(update={"suite": "v2-search", "run": first.run_dir})
    with pytest.raises(SuiteMismatch, match="ran suite v2-research, not v2-search"):
        api.run(root, other, SECRETS, fake_runtime())
    (folder_check,) = [check for check in api.checks(root, other, SECRETS) if check.name == "run folder"]
    assert not folder_check.ok and folder_check.detail.endswith("suite v2-research, not v2-search")
