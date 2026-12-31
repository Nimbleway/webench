"""``webench agent`` keeps its own rule: whatever an answer failed on is stored as the model's failure and asked again.
Only ``webench validate`` lets a failed answer stand."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from tests.harness_fakes import (
    KEYS,
    NIMBLE,
    FakeAgent,
    HarnessApi,
    harness_command,
    init_event,
    json_lines,
    plan_for,
    process_result,
    result_event,
)
from tests.harness_fakes import make_root as make_harness_root
from tests.judge_fakes import FakeJudge
from tests.test_harness_run import finals_of
from tests.test_one_arm import _agent_command
from tests.test_validation_final_failures import (
    CONNECTION_LOST,
    EMPTY_TWICE,
    RATE_LIMIT,
    TOO_LONG,
    Hours,
    LateWorker,
    Scripted,
    Tries,
    a_try,
    sent,
)
from tests.v2_root import V2_ROOT
from tests.validation_fakes import AgentApi, FakeWorker, Workers
from webench.api.one_arm import plan_one_arm
from webench.cli.commands import Commands
from webench.harness.answer import ProcessResult
from webench.models import AgentConfig, Response
from webench.rules import final_responses
from webench.store import RunFolder, read_jsonl

AGENT = "claude-sonnet-5-5.alone"
PLAN = plan_one_arm(V2_ROOT, model="claude-sonnet-5-5", arm="alone", suite="v2-search", limit=2)
FIRST, SECOND = (prompt.id for prompt in PLAN.prompts)


def ask(folder: Path, workers: Workers) -> None:
    """``webench agent`` on two questions, into ``folder``."""
    Commands(AgentApi(workers, FakeJudge(), folder), V2_ROOT, {}).agent(_agent_command("--limit", "2"))


def statuses(folder: Path) -> dict[str, str]:
    finals = final_responses(read_jsonl(RunFolder(folder).responses, Response))
    return {prompt_id: response.status for (prompt_id, _), response in finals.items()}


@pytest.mark.parametrize(
    "tries",
    [
        pytest.param(EMPTY_TWICE, id="empty twice"),
        pytest.param((a_try((3.0, 0.02), error=TOO_LONG),), id="too long"),
        pytest.param(CONNECTION_LOST, id="connection"),
        pytest.param(tuple(a_try((1.0, 0.01), error=RATE_LIMIT) for _ in range(3)), id="rate limit through every try"),
    ],
)
def test_a_failed_agent_answer_is_the_models_whatever_its_error_and_is_asked_again(
    tmp_path: Path, tries: Tries
) -> None:
    ask(tmp_path, Scripted({AGENT: {FIRST: tries}}))
    assert statuses(tmp_path) == {FIRST: "vendor_error", SECOND: "ok"}

    workers = Scripted()
    ask(tmp_path, workers)
    assert sent(workers) == [(AGENT, FIRST)]
    assert statuses(tmp_path) == {FIRST: "ok", SECOND: "ok"}


def test_an_agent_answer_that_never_came_in_time_is_lost_and_asked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Late(Workers):
        async def __call__(self, config: AgentConfig) -> FakeWorker:
            self.sessions[config.name] = LateWorker(hours, self.sessions, (FIRST,), questions=2, after_s=1810.0)
            return self.sessions[config.name]

    hours = Hours(monkeypatch)
    ask(tmp_path, Late())
    assert statuses(tmp_path) == {FIRST: "our_error", SECOND: "ok"}

    workers = Scripted()
    ask(tmp_path, workers)
    assert sent(workers) == [(AGENT, FIRST)]


class ConnectionLost(FakeAgent):
    """A FakeAgent whose CLI gives up on its API connection for the questions ``behaviour`` says ``connection``."""

    async def __call__(
        self, argv: Sequence[str], *, env: Mapping[str, str], stdin: str, cwd: Path, timeout_s: float
    ) -> ProcessResult:
        made = await super().__call__(argv, env=env, stdin=stdin, cwd=cwd, timeout_s=timeout_s)
        question = next(q for q in self.questions if q in stdin)
        if self.behaviour.get(question) != "connection":
            return made
        said = result_event(is_error=True, result="API Error: Connection error.")
        return process_result(json_lines(init_event(), said), exit_code=1)


def test_a_failed_harness_answer_is_the_clis_whatever_its_error_and_retry_failed_asks_it_again(tmp_path: Path) -> None:
    root = make_harness_root(tmp_path)
    plan = plan_for(root, NIMBLE, limit=2)
    texts = {prompt.id: prompt.text for prompt in plan.prompts}
    assert list(texts) == ["s1", "e1"]

    def ask_harness(*flags: str, **behaviour: str) -> list[str]:
        agent = ConnectionLost(list(texts.values()), behaviour={texts[key]: how for key, how in behaviour.items()})
        Commands(HarnessApi(agent), root, KEYS).agent(harness_command("--suite", "fresh", "--answers-only", *flags))
        return agent.asked()

    assert ask_harness(s1="connection") == sorted(texts.values())
    finals = finals_of(plan.folder, plan.config)
    assert {key: finals[key].status for key in texts} == {"s1": "vendor_error", "e1": "ok"}

    assert ask_harness() == []
    assert ask_harness("--retry-failed") == [texts["s1"]]
    assert finals_of(plan.folder, plan.config)["s1"].status == "ok"
