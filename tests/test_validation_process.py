"""A worker as a real process, and the command and environment it is started with."""

import asyncio
import os
import sys
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from tests.fixtures import agent_config
from tests.validation_fakes import HELLO, checkout, git
from webench.agent.wire import AnswerLine, Job
from webench.errors import CandidateBuildFailed, CandidateCheckoutMismatch
from webench.validation.environments import (
    WORKER_MODULE,
    CandidateInstall,
    check_candidate_checkout,
    worker_command,
    worker_env,
)
from webench.validation.process import ProcessSession

ECHO = (
    f"HELLO = {asdict(HELLO)!r}\n"
    + """
import json, os, sys
out = sys.stdout
print("a line that isn't an answer", flush=True)
out.write(json.dumps({"hello": HELLO}) + "\\n"); out.flush()
for line in sys.stdin:
    job = json.loads(line)
    if job["prompt_id"] == "exit":
        sys.exit(3)
    out.write("not json\\n")
    out.write(json.dumps({"prompt_id": job["prompt_id"], "ok": True, "text": "x"}) + "\\n"); out.flush()
"""
)
SPAWNS = """
import os, subprocess, sys, time
sys.stderr.write("Traceback: boom\\n")
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
out = sys.stdout
out.write('{"prompt_id": "%d", "ok": false}\\n' % child.pid); out.flush()  # the child's pid, as an answer
time.sleep(600)
"""
JOB = Job("q1", "Who?", "claude-sonnet-5-5", 0.36, 2.0, 10.0, 10, 14)


def python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


async def test_jobs_go_in_and_answers_come_back_on_their_own_pipe_until_the_worker_exits() -> None:
    session = await ProcessSession.start(python(ECHO))
    assert await session.receive() == HELLO
    await session.send(JOB)
    assert await session.receive() == AnswerLine("q1", True, "x")  # a line that isn't JSON is skipped
    await session.send(replace(JOB, prompt_id="exit"))
    assert await session.receive() is None
    await session.send(JOB)  # no error: the caller learns of the end from receive
    await session.close()
    assert session.process.returncode == 3


async def test_closing_a_hung_worker_kills_what_it_started_and_keeps_its_stderr(tmp_path: Path) -> None:
    """The worker runs under ``uv run``, which starts Python as its child: stopping the worker must stop that too,
    or it goes on calling models nobody is listening to."""
    log = tmp_path / "logs" / "worker.log"
    session = await ProcessSession.start(python(SPAWNS), stderr=log, close_timeout_s=0.2)
    line = await session.receive()
    assert isinstance(line, AnswerLine)
    await session.close()
    assert session.process.returncode not in (None, 0) and log.read_text() == "Traceback: boom\n"
    for _ in range(50):
        try:
            os.kill(int(line.prompt_id), 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.05)
    pytest.fail("the worker's child outlived the worker")


def test_the_command_installs_the_build_its_packages_and_runs_the_worker(tmp_path: Path) -> None:
    released = worker_command(agent_config(side="base"), requirements=["anthropic==2.18.0"], concurrency=6)
    assert released == [
        "uv", "run", "--no-project", "--isolated",
        "--with", "webrouter[all]==0.18.0",
        "--with", "anthropic==2.18.0",
        "python", "-m", WORKER_MODULE, "--router", "data-driven", "--concurrency", "6",
    ]  # fmt: skip
    served = agent_config(side="base", tool_source="mcp", server_settings=(("WEB_ROUTER_MCP_MAX_CHARS", "4000"),))
    assert worker_command(served, requirements=[], concurrency=6)[-4:] == [
        "--server", '{"WEB_ROUTER_MCP_MAX_CHARS": "4000"}', "--concurrency", "6",
    ]  # fmt: skip
    commit = checkout(tmp_path / "webrouter")
    config = agent_config(side="candidate", webrouter=f"git:{commit[:8]}")
    command = worker_command(
        config, requirements=[], concurrency=6, install=CandidateInstall(checkout=tmp_path / "webrouter")
    )
    assert command[4:6] == ["--with-editable", f"{tmp_path / 'webrouter'}[all]"]
    assert worker_env({"PYTHONPATH": "/else", "KEY": "k"}, src=tmp_path) == {"PYTHONPATH": str(tmp_path), "KEY": "k"}


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda repo: (repo / "pyproject.toml").write_text("changed"), "uncommitted"),
        (lambda repo: (repo / "router.py").write_text("NEW = True"), "uncommitted"),  # it would be installed too
        (lambda repo: git(repo, "commit", "-q", "--allow-empty", "-m", "two"), "is at"),
    ],
)
def test_a_candidate_checkout_not_clean_at_its_commit_is_refused(
    tmp_path: Path, change: Callable[[Path], object], match: str
) -> None:
    repo = tmp_path / "webrouter"
    config = agent_config(side="candidate", webrouter=f"git:{checkout(repo)}")
    check_candidate_checkout(config, repo)
    check_candidate_checkout(agent_config(side="base"), None)  # a released build needs no checkout
    change(repo)
    with pytest.raises(CandidateCheckoutMismatch, match=match):
        check_candidate_checkout(config, repo)
    with pytest.raises(CandidateCheckoutMismatch, match="checkout"):
        check_candidate_checkout(config, None)


def test_the_candidate_worker_installs_the_wheel_and_the_base_worker_the_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = tmp_path / "candidates" / "3fa9c1d2e4b7" / "webrouter-0.18.0-py3-none-any.whl"
    wheel.parent.mkdir(parents=True)
    wheel.write_bytes(b"wheel")
    built = agent_config(side="candidate", webrouter="built:0.18.0+3fa9c1d2e4b7")
    monkeypatch.chdir(tmp_path)
    command = worker_command(
        built, requirements=[], concurrency=6, install=CandidateInstall(wheel=wheel.relative_to(tmp_path))
    )
    assert command[4:6] == ["--with", f"webrouter[all] @ {wheel.as_uri()}"]
    base = worker_command(
        agent_config(side="base"), requirements=[], concurrency=6, install=CandidateInstall(wheel=wheel)
    )
    assert base[4:6] == ["--with", "webrouter[all]==0.18.0"]
    with pytest.raises(CandidateBuildFailed, match="wheel"):
        worker_command(built, requirements=[], concurrency=6, install=CandidateInstall(wheel=tmp_path / "gone.whl"))


def test_an_arm_with_no_web_tool_of_ours_gets_a_worker_with_no_webrouter_build() -> None:
    alone = agent_config(
        side=None, name="claude-sonnet-5-5.alone", arm="alone", webrouter=None, router=None, release=None
    )
    command = worker_command(alone, requirements=["anthropic==2.18.0"], concurrency=6)
    assert not any("webrouter" in part for part in command) and "--router" not in command
    assert command[-4:] == ["-m", "webench.agent.worker", "--concurrency", "6"]
