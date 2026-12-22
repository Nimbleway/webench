"""The validation runner, against fake workers."""

import math
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import FakeClock, agent_config, agent_response, prompt
from tests.validation_fakes import Workers
from webench.agent.wire import Job
from webench.hashing import agent_config_hash
from webench.models import AgentConfig, Prompt, Response, asked
from webench.rules import final_responses
from webench.spend import SpendMeter
from webench.store import RunFolder, append_jsonl, read_jsonl
from webench.validation.run import ValidationTally, run_validation

BASE, CANDIDATE = agent_config(side="base"), agent_config(side="candidate")
PROMPTS = [prompt(f"q{i}") for i in range(1, 7)]


async def run(
    tmp_path: Path, workers: Workers, *configs: AgentConfig, prompts: list[Prompt] = PROMPTS[:2], **kwargs: Any
) -> tuple[ValidationTally, dict[tuple[str, str], Response]]:
    folder = RunFolder(tmp_path)
    kwargs.setdefault("meter", SpendMeter(None))
    by_hash = {agent_config_hash(config): config for config in configs or (BASE, CANDIDATE)}
    tally = await run_validation(
        folder, prompts, by_hash, start=workers, clock=FakeClock(), redact=lambda text: text, **kwargs
    )
    return tally, final_responses(read_jsonl(folder.responses, Response))


async def test_every_question_is_asked_of_both_sides_as_a_job_and_stored(tmp_path: Path) -> None:
    dated = [prompt("q1", reference_date="2026-11-30"), PROMPTS[1]]
    workers = Workers()
    tally, finals = await run(tmp_path, workers, prompts=dated)
    assert (tally.answered, tally.failed, tally.lost, tally.not_asked, tally.stopped) == (4, 0, 0, 0, None)
    assert tally.spent_usd == pytest.approx(0.04)
    assert {r.status for r in finals.values()} == {"ok"} and len(finals) == 4
    assert workers.sessions[BASE.name].jobs[0] == Job(
        "q1", "prompt q1\n\n(Asked as of 2026-11-30.)", "claude-sonnet-5-5", 0.36, 2.0, 10.0, 10, 14
    )
    assert all(session.closed for session in workers.sessions.values())


async def test_only_questions_without_an_ok_answer_are_asked(tmp_path: Path) -> None:
    for earlier in (agent_response("q1", BASE), agent_response("q2", BASE, status="vendor_error")):
        append_jsonl(RunFolder(tmp_path).responses, earlier)
    workers = Workers()
    tally, _ = await run(tmp_path, workers, BASE, prompts=PROMPTS[:3])
    assert [job.prompt_id for job in workers.sessions[BASE.name].jobs] == ["q2", "q3"] and tally.answered == 2
    again = Workers()
    await run(tmp_path, again, BASE, prompts=PROMPTS[:3])
    assert again.sessions == {}  # nothing left to ask: no worker started


async def test_a_failed_answer_is_stored_and_counted(tmp_path: Path) -> None:
    tally, finals = await run(tmp_path, Workers(ok=False), BASE, prompts=PROMPTS[:1])
    (stored,) = finals.values()
    assert (tally.answered, tally.failed, stored.status, stored.error) == (
        0,
        1,
        "vendor_error",
        "RuntimeError: refused",
    )


async def test_at_most_a_window_of_questions_is_out_at_once(tmp_path: Path) -> None:
    workers = Workers(delay_s=0.01)
    await run(tmp_path, workers, BASE, prompts=PROMPTS, window=3)
    assert workers.sessions[BASE.name].peak == 3 and len(workers.sessions[BASE.name].jobs) == 6


async def test_the_spend_cap_stops_new_questions_and_keeps_the_answers_out(tmp_path: Path) -> None:
    workers = Workers(cost=0.4, delay_s=0.01)
    tally, finals = await run(tmp_path, workers, BASE, prompts=PROMPTS, meter=SpendMeter(1.0), window=2)
    assert tally.stopped is not None and "cap" in tally.stopped
    assert (tally.answered, tally.not_asked, len(finals)) == (4, 2, 4)  # the two out when the cap was hit are kept
    assert tally.spent_usd == pytest.approx(1.6)


async def test_infinite_cost_keeps_completed_answer_and_stops_at_cap(tmp_path: Path) -> None:
    tally, finals = await run(
        tmp_path, Workers(cost=math.inf), BASE, prompts=PROMPTS[:2], meter=SpendMeter(1.0), window=1
    )
    assert (tally.answered, tally.lost, tally.not_asked) == (1, 0, 1)
    assert tally.spent_usd == math.inf
    assert tally.stopped is not None and "cap" in tally.stopped
    assert [response.status for response in finals.values()] == ["ok"]


@pytest.mark.parametrize(
    ("how", "reason", "answer_timeout_s"),
    [
        ({"dies_after": 2, "delay_s": 0.01}, "worker ended", 30.0),
        ({"silent": True}, "no answer within", 0.05),
        ({"garbled": True}, "the run stopped", 30.0),
    ],
)
async def test_an_answer_that_never_comes_is_lost_as_our_error(
    tmp_path: Path, how: dict[str, Any], reason: str, answer_timeout_s: float
) -> None:
    workers = Workers(**how)
    tally, finals = await run(tmp_path, workers, BASE, prompts=PROMPTS[:5], window=3, answer_timeout_s=answer_timeout_s)
    lost = [r for r in finals.values() if r.status == "our_error"]
    assert lost and len(lost) == tally.lost and all(reason in (r.error or "") for r in lost)
    assert tally.answered + tally.lost + tally.not_asked == 5 and workers.sessions[BASE.name].closed


async def test_one_configs_trouble_doesnt_stop_the_other(tmp_path: Path) -> None:
    class CandidateCantStart(Workers):
        async def __call__(self, config: AgentConfig) -> Any:
            if config.side == "candidate":
                raise RuntimeError("the checkout moved")
            return await super().__call__(config)

    tally, _ = await run(tmp_path, CandidateCantStart())
    assert (tally.answered, tally.not_asked) == (2, 2)
    assert tally.stopped == "claude-sonnet-5-5@candidate: RuntimeError: the checkout moved"


async def test_a_worker_that_never_says_it_is_ready_is_asked_nothing(tmp_path: Path) -> None:
    tally, finals = await run(tmp_path, Workers(hello=None), BASE, prompts=PROMPTS[:1])
    assert (tally.answered, tally.not_asked, finals) == (0, 1, {}) and "never said it was ready" in (
        tally.stopped or ""
    )


async def test_a_dated_question_is_asked_with_the_day_it_is_sent_as_the_judge_reads_it(tmp_path: Path) -> None:
    workers = Workers()
    _, finals = await run(tmp_path, workers, BASE, prompts=[prompt("q1", text="Who won before {today}?")])
    (job,) = workers.sessions[BASE.name].jobs
    (stored,) = finals.values()
    assert (
        "{today}" not in job.text
        and job.text == asked(prompt("q1", text="Who won before {today}?"), stored.asked_on()).asked_text()
    )


async def test_a_question_whose_write_fails_is_lost_not_forgotten(tmp_path: Path) -> None:
    class BrokenPipe(Workers):
        async def __call__(self, config: AgentConfig) -> Any:
            worker = await super().__call__(config)

            async def send(job: Job) -> None:
                raise OSError("the pipe broke")

            worker.send = send  # type: ignore[method-assign]
            return worker

    tally, finals = await run(tmp_path, BrokenPipe(), BASE, prompts=PROMPTS[:3])
    assert (tally.lost, tally.not_asked, len(finals)) == (1, 2, 1)


async def test_a_retried_answer_stores_and_meters_every_attempt(tmp_path: Path) -> None:
    """The attempts tried before the answer were paid for: the folder and the spend cap count them too."""
    tally, finals = await run(tmp_path, Workers(retried=1, cost=0.25), BASE, prompts=PROMPTS[:1])
    stored = read_jsonl(RunFolder(tmp_path).responses, Response)
    assert [r.status for r in stored] == ["vendor_error", "ok"] and list(finals.values()) == [stored[-1]]
    assert tally.spent_usd == pytest.approx(0.5)


async def test_an_unrunnable_stored_config_is_refused_before_any_worker_starts(tmp_path: Path) -> None:
    workers = Workers()
    config = agent_config("gemma-3-27b")
    with pytest.raises(ValueError, match=r"gemma-3-27b.*webrouter"):
        await run(tmp_path, workers, BASE, config)
    assert workers.sessions == {}
