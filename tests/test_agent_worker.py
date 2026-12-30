"""The worker: a job line in, an answer line out, several at once."""

import asyncio
import contextlib
import json
import subprocess
import sys
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from tests.agent_fakes import FakeRouter, FakeSession, asks, says
from webench.agent.loop import ModelSession
from webench.agent.web import WebTool
from webench.agent.wire import Job
from webench.agent.worker import env_redactor, installed_web_router, job_sessions, serve

SRC = Path(__file__).resolve().parents[1]
JOB = Job("q1", "Who?", "claude-sonnet-5-5", 0.36, 2.0, 10.0, max_calls=10, max_turns=14)


def line(**over: Any) -> str:
    return replace(JOB, **over).to_line()


async def served(
    lines: Iterable[str] | AsyncIterator[str],
    sessions: Callable[[Job], ModelSession],
    router: FakeRouter | None = None,
    **kwargs: Any,
) -> dict[str | None, dict[str, Any]]:
    """Every answer line written, by prompt id; the lines ``complain`` got are under None."""
    written: list[str] = []
    logged: list[str] = []
    kwargs = {"concurrency": 6, "complain": logged.append, **kwargs}
    await serve(
        lines,
        written.append,
        new_session=lambda job, served: sessions(job),
        run=router or FakeRouter(),
        sleep=None,
        **kwargs,
    )
    answers = {answer["prompt_id"]: answer for answer in map(json.loads, written)}
    return {**answers, **({None: {"logged": logged}} if logged else {})}


async def test_each_job_is_answered_by_its_model_under_its_limits_with_one_router() -> None:
    asked: list[tuple[str, str]] = []

    def sessions(job: Job) -> ModelSession:
        asked.append((job.model, job.prompt()))
        return FakeSession(asks("a", "b", text="so far"))

    router = FakeRouter()
    answers = await served([line(), "", line(prompt_id="q2", max_calls=1, max_turns=2)], sessions, router)
    assert answers["q1"]["ok"] and len(answers["q1"]["calls"]) == 10  # its call limit, under 14 turns of two asks
    assert (len(answers["q2"]["turns"]), len(answers["q2"]["calls"]), answers["q2"]["text"]) == (2, 1, "so far")
    assert len(router.asked) == 11 and asked[0] == ("claude-sonnet-5-5", JOB.prompt())


async def test_a_bad_line_or_a_crash_is_that_jobs_failure_and_a_line_with_no_id_is_logged() -> None:
    def sessions(job: Job) -> ModelSession:
        if job.prompt_id == "q2":
            raise RuntimeError("no client for this model")
        return FakeSession(says("x"))

    no_budget = {key: value for key, value in asdict(JOB).items() if key != "budget_usd"} | {"prompt_id": "q9"}
    answers = await served(["not json", json.dumps(no_budget), line(), line(prompt_id="q2")], sessions)
    assert answers["q1"]["ok"] and "budget_usd" in answers["q9"]["error"]
    assert (answers["q2"]["ok"], answers["q2"]["error"]) == (False, "RuntimeError: no client for this model")
    (logged,) = answers[None]["logged"]
    assert "not a job" in logged


async def test_at_most_so_many_questions_at_once_each_answered_as_it_is_ready() -> None:
    """The caller sends a window of jobs and waits for answers before sending more: the worker can't wait for the end
    of its input."""
    running = peak = 0
    first_answered = asyncio.Event()

    class Slow:
        async def turn(self, results: Any) -> Any:
            nonlocal running, peak
            running, peak = running + 1, max(peak, running + 1)
            await asyncio.sleep(0.01)
            running -= 1
            return says("x")

    async def lines() -> AsyncIterator[str]:
        yield line()
        await asyncio.wait_for(first_answered.wait(), 1)  # the first answer comes while the input is still open
        for n in range(2, 9):
            yield line(prompt_id=f"q{n}")

    written: list[str] = []

    def write(text: str) -> None:
        written.append(text)
        first_answered.set()

    await serve(lines(), write, new_session=lambda job, served: Slow(), run=FakeRouter(), sleep=None, concurrency=3)
    assert len(written) == 8 and peak == 3


async def test_the_questions_answered_at_once_share_one_queue_for_web_calls() -> None:
    running = peak = 0

    class Slow(FakeRouter):
        async def __call__(self, request: str, left_usd: float) -> Any:
            nonlocal running, peak
            running, peak = running + 1, max(peak, running + 1)
            await asyncio.sleep(0.01)
            running -= 1
            return await super().__call__(request, left_usd)

    jobs = [line(prompt_id=f"q{n}") for n in range(4)]
    answers = await served(jobs, lambda job: FakeSession(asks("a"), says("x")), Slow(), web_slots=1)
    assert peak == 1 and len(answers) == 4
    assert sum(answers[f"q{n}"]["calls"][0]["wait_s"] > 0 for n in range(4)) >= 3


async def test_each_webrouter_question_gets_web_tools_of_its_own_closed_once_it_is_answered() -> None:
    opened: list[str] = []
    closed: list[str] = []

    @contextlib.asynccontextmanager
    async def open_web(job: Job) -> AsyncIterator[WebTool]:
        opened.append(job.prompt_id)
        if job.prompt_id == "q3":
            raise RuntimeError("the server didn't start")
        yield WebTool(FakeRouter(), max_calls=1)
        closed.append(job.prompt_id)

    jobs = [line(), line(prompt_id="q2"), line(prompt_id="q3"), line(prompt_id="q4", arm="alone")]
    router = FakeRouter()
    answers = await served(jobs, lambda job: FakeSession(asks("a"), says("x")), router, open_web=open_web)
    assert sorted(opened) == ["q1", "q2", "q3"] and sorted(closed) == ["q1", "q2"]
    assert [asked for asked, _ in router.asked] == ["a"]  # the alone question's: it opens no server
    assert answers["q1"]["ok"] and "the server didn't start" in answers["q3"]["error"]


async def test_a_job_on_an_arm_its_model_cant_answer_on_fails_naming_both() -> None:
    from webench.agent.models import new_session

    def sessions(job: Job) -> ModelSession:
        return new_session({}, job.model, job.arm, job.prompt())

    answers = await served([line(model="nova-pro", arm="native")], sessions)
    assert not answers["q1"]["ok"] and "nova-pro" in answers["q1"]["error"] and "native" in answers["q1"]["error"]


async def test_a_job_on_an_unknown_arm_fails_naming_the_arm_and_the_model() -> None:
    from webench.agent.models import new_session

    def sessions(job: Job) -> ModelSession:
        return new_session({}, job.model, job.arm, job.prompt())

    answers = await served([line(arm="search")], sessions)
    assert not answers["q1"]["ok"]
    assert "unknown arm 'search'" in answers["q1"]["error"] and "claude-sonnet-5-5" in answers["q1"]["error"]


async def test_a_webrouter_job_with_no_webrouter_installed_fails_before_its_model_is_asked() -> None:
    asked: list[str] = []

    class Counting(dict[str, Any]):
        def __missing__(self, vendor: str) -> Any:
            asked.append(vendor)
            raise AssertionError("no client should be opened")

    sessions = job_sessions(Counting(), web_router_installed=False)
    answers = await served([line()], sessions)
    assert not answers["q1"]["ok"] and "WebRouter isn't installed" in answers["q1"]["error"]
    assert asked == [] and answers["q1"]["turns"] == []


async def test_a_webrouter_job_for_a_model_that_cant_call_a_tool_fails_before_its_model_is_asked() -> None:
    class Unopened(dict[str, Any]):
        def __missing__(self, vendor: str) -> Any:
            raise AssertionError("no client should be opened")

    answers = await served([line(model="gemma-3-27b")], job_sessions(Unopened(), web_router_installed=True))
    assert not answers["q1"]["ok"] and answers["q1"]["turns"] == []
    assert "gemma-3-27b" in answers["q1"]["error"] and "webrouter" in answers["q1"]["error"]


def test_a_worker_with_no_webrouter_installed_finds_none() -> None:
    def no_web_router(name: str) -> Any:
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    assert installed_web_router(no_web_router) is None


def test_a_webrouter_that_cant_be_imported_is_the_workers_failure_not_a_missing_webrouter() -> None:
    def broken(name: str) -> Any:
        raise ModuleNotFoundError("No module named 'httpx'", name="httpx")

    with pytest.raises(ModuleNotFoundError, match="httpx"):
        installed_web_router(broken)


@pytest.mark.parametrize("flag", ["--web-retries=-1", "--web-slots=0", "--web-slots=-2"])
def test_a_wait_setting_that_makes_no_sense_is_refused_before_any_job(flag: str) -> None:
    worker = subprocess.run(
        [sys.executable, "-m", "webench.agent.worker", "--concurrency", "1", flag],
        env={"PYTHONPATH": str(SRC)},
        input="",
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert worker.returncode == 2 and flag.split("=")[0] in worker.stderr


def test_key_values_in_the_environment_are_what_the_worker_redacts() -> None:
    key, password, token = "sk-ant-" + "0" * 12, "hunter2" * 2, "tok-" + "9" * 10
    env = {
        "ANTHROPIC_API_KEY": key,
        "OXY_PASSWORD": password,
        "BD_API_TOKEN": token,
        "PATH": "/usr/bin",
        "SHORT_KEY": "abc",
    }
    redact = env_redactor(env)
    assert (
        redact(f"401 for {key} and {password} and {token} on /usr/bin abc")
        == "401 for *** and *** and *** on /usr/bin abc"
    )


def test_only_answers_reach_stdout_anything_else_printed_goes_to_stderr() -> None:
    """A library that prints, from Python or from C, can't garble an answer line: the parent reads stdout as answers."""
    code = (
        "import os, sys; from webench.agent.worker import answer_stream; out = answer_stream(); "
        "print('noise', flush=True); os.write(1, b'c noise\\n'); out.write('answer\\n'); out.flush()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONPATH": str(SRC)}, check=True
    )
    assert (done.stdout, done.stderr) == ("answer\n", "noise\nc noise\n")
