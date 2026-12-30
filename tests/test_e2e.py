"""End to end through ``api``: run → kill → resume → judge → board, with the real config, tools, answer writer,
runner, scoring and board. Only the edges are fakes: WebRouter (``FakeRouter``), the HTTP client, litellm's
completion and web-evals' judge. No network, no keys.
"""

import json
import shutil
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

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
    search_response,
)
from webench import api
from webench.answer_writer import AnswerWriter
from webench.config import VendorConfigs
from webench.models import Response, Vertical
from webench.rules import final_responses
from webench.store import RunFolder, read_jsonl
from webench.tools import CallContext, ToolAdapter, build_tools

ROOT = V2_ROOT
CONFIGS = ["exa.search@low", "exa.search@high"]
PROMPTS = 3
ENV = {"EXA_API_KEY": "exa-secret-value-123456", "ANTHROPIC_API_KEY": "anthropic-secret-value-123456"}


class Killed(BaseException):
    """The process dying mid-run: not an ``Exception``, so no tool classifies it as a vendor failure."""


class KillableRouter(FakeRouter):
    """WebRouter's search, answering every call alike; the ``kill_at``-th call kills the process instead."""

    def __init__(self, kill_at: int | None = None) -> None:
        super().__init__(search_returns=search_response())
        self.kill_at = kill_at

    async def search(self, query: str, *, provider: str, **params: Any) -> Any:
        if self.kill_at is not None and len(self.calls) + 1 == self.kill_at:
            raise Killed(f"killed at vendor call {self.kill_at}")
        return await super().search(query, provider=provider, **params)

    def vendor_calls(self) -> list[tuple[str, str]]:
        """(query, params) of every vendor call that returned: which prompt went to which vendor config."""
        return [(query, json.dumps(params, sort_keys=True)) for _, query, params in self.calls]


def runtime(router: KillableRouter) -> api.Runtime:
    @asynccontextmanager
    async def tools(env: Mapping[str, str], configs: VendorConfigs) -> AsyncIterator[Mapping[Vertical, ToolAdapter]]:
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

    return api.Runtime(
        tools=tools,
        scorer=lambda env, policy: scorer(FakeJudge(), policy=policy),
        clock=FakeClock(),
        sleeper=FakeSleeper(),
        versions=lambda: {"webench": "test"},
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "data_sets").symlink_to(ROOT / "data_sets")
    shutil.copy(ROOT / "vendor_configs.toml", tmp_path / "vendor_configs.toml")
    return tmp_path


def finals(run_dir: Path) -> dict[tuple[str, str], Response]:
    return final_responses(read_jsonl(RunFolder(run_dir).responses, Response))


def test_run_kill_resume_judge_board(root: Path) -> None:
    req = api.RunRequest(tool="search", suite="v2-search", limit=PROMPTS, vendor_configs=CONFIGS)
    run_dir = api.plan(root, req).run_dir

    killed = KillableRouter(kill_at=4)  # one at a time, in plan order: q1 on both configs, q2 on low, then dies
    with pytest.raises(Killed):
        api.run(root, req, ENV, runtime(killed))
    first = killed.vendor_calls()
    assert len(first) == 3 and len(finals(run_dir)) == 3
    assert not (run_dir / "locks" / "responses.jsonl.lock").exists()  # the lock is released on the way out

    healthy = KillableRouter()
    resumed = api.run(root, req.model_copy(update={"suite": None, "run": run_dir}), ENV, runtime(healthy))
    second = healthy.vendor_calls()
    assert not set(first) & set(second)  # no vendor call with a final record is made again
    assert len(second) == len(set(second)) == PROMPTS * len(CONFIGS) - 3
    assert (resumed.run_dir, resumed.counts.ok, api.exit_code_for_run(resumed)) == (run_dir, 6, 0)

    raw = [line for path in (run_dir / "raw").glob("*.jsonl") for line in path.read_text().splitlines()]
    assert len(raw) == 6  # one saved vendor output per response, none from the killed call

    judged = api.judge(run_dir, ENV, workers=1, runtime=runtime(healthy))
    assert (judged.scored, judged.unscored, api.exit_code_for_judge(judged)) == (6, 0, 0)

    board = json.loads(api.board(run_dir).board_json.read_text())
    rows = {row["vendor_config"]: row for row in board["tools"]["search"]}
    assert sorted(rows) == sorted(CONFIGS)
    for row in rows.values():
        assert (row["n_asked"], row["n_answered"], row["n_unscored"]) == (PROMPTS, PROMPTS, 0)
        assert row["quality"] is not None
    assert [c["pairing"] for c in board["comparisons"]] == ["all_asked", "both_scored"]  # low against high
    assert ENV["EXA_API_KEY"] not in (run_dir / "summary.md").read_text()


def test_the_answer_writer_is_estimated_from_past_runs_that_read_results_the_same_way(root: Path) -> None:
    req = api.RunRequest(tool="search", suite="v2-search", limit=PROMPTS, vendor_configs=CONFIGS)
    api.run(root, req, ENV, runtime(KillableRouter()))
    longer = req.model_copy(update={"limit": PROMPTS + 1})
    assert api.plan(root, longer, ENV).answer_writer_estimated_cost_source == "past runs"

    configs = root / "vendor_configs.toml"
    configs.write_text(configs.read_text().replace('results_as = "page_starts"', 'results_as = "server_reply"'))
    assert api.plan(root, longer, ENV).answer_writer_estimated_cost_source != "past runs"
