"""The worker session that answers each question with one run of a coding-agent CLI in a clean config home, and the
process runner under it."""

import asyncio
import json
import os
import sys
import time
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.harness_fakes import claude_stream, codex_stream
from webench.agent.loop import Call
from webench.agent.wire import AnswerLine, Hello, Job
from webench.errors import CorruptRecord
from webench.harness.answer import ProcessResult
from webench.harness.arms import HarnessArm, QuestionBudget
from webench.harness.calls import CallRecord
from webench.harness.launch import Programs, inherited_env
from webench.harness.session import HarnessPlan, HarnessSession, run_process
from webench.harness.settings import load_harness_settings
from webench.models import Harness

ROOT = Path(__file__).resolve().parents[1]
FAKE_UPSTREAM = Path(__file__).resolve().parent / "harness_fake_upstream.py"
PROGRAMS = Programs(
    proxy=("uv", "run", "--project", "/b", "python", "-m", "webench.harness.proxy"),
    webrouter_mcp=("uv", "run", "--project", "/b", "web-router-mcp"),
    nimble_only=("uv", "run", "--project", "/b", "python", "-m", "webench.harness.nimble_only"),
)
HELLO = Hello(webrouter="0.19.0", router="0.3.0")
WAIT_S = 10.0
PATH = "/opt/agent/bin:/usr/bin"
MODEL_KEYS = {"ANTHROPIC_API_KEY", "OPENAI_API_KEY"}


def job(prompt_id: str, text: str) -> Job:
    return Job(
        prompt_id=prompt_id,
        text=text,
        model="claude-opus-5-5",
        budget_usd=1.0,
        price_in_per_m=3.0,
        price_out_per_m=15.0,
        max_calls=20,
        max_turns=10,
    )


class Seen:
    """One call of the fake runner, as it saw it."""

    def __init__(
        self,
        argv: Sequence[str],
        env: Mapping[str, str],
        stdin: str,
        cwd: Path,
        timeout_s: float,
        files: dict[str, str],
    ) -> None:
        self.argv = tuple(argv)
        self.env = dict(env)
        self.stdin = stdin
        self.cwd = cwd
        self.timeout_s = timeout_s
        self.files = files  # every file in the home while the run ran, by path relative to it


class FakeRun:
    """Records each call and what its home held, writes the proxy's log into the home, and answers with a canned
    stream. ``together``: each run waits until that many are under way, so runs made one after another never end.
    ``raise_for``: a question text whose run raises ``error``."""

    def __init__(
        self, stream: Any, together: int = 1, raise_for: str | None = None, error: Exception | None = None
    ) -> None:
        self.stream = stream
        self.together = asyncio.Barrier(together)
        self.raise_for = raise_for
        self.error = error or OSError("the CLI could not start")
        self.seen: list[Seen] = []

    async def __call__(
        self, argv: Sequence[str], *, env: Mapping[str, str], stdin: str, cwd: Path, timeout_s: float
    ) -> ProcessResult:
        files = {
            str(path.relative_to(cwd)): path.read_text(errors="replace") for path in cwd.rglob("*") if path.is_file()
        }
        self.seen.append(Seen(argv, env, stdin, cwd, timeout_s, files))
        number = len(self.seen)
        async with asyncio.timeout(WAIT_S / 2):
            await self.together.wait()
        if self.raise_for is not None and self.raise_for in stdin:
            raise self.error
        record = CallRecord(
            tool="web_run",
            args={"task": f"look up {number}"},
            price_usd=0.01,
            how="cost_usd",
            provider="exa",
            method="search",
            seconds=2.0,
        )
        (cwd / "calls.jsonl").write_text(record.model_dump_json() + "\n")
        return ProcessResult(lines=self.stream(stdin), timed_out=False, exit_code=0, seconds=7.5)


async def receive_all(session: HarnessSession, count: int) -> list[Hello | AnswerLine | None]:
    async with asyncio.timeout(WAIT_S):
        return [await session.receive() for _ in range(count)]


def plan(
    arm: HarnessArm,
    budgets: dict[str, QuestionBudget],
    keys: dict[str, str],
    auth: Path | None,
    inherited: dict[str, str] | None = None,
    server_key_names: list[str] | None = None,
) -> HarnessPlan:
    """``server_key_names``: every key but the model's when unset."""
    return HarnessPlan(
        model="claude-opus-5-5" if arm.harness == "claude-code" else "gpt-5.6",
        arm=arm,
        settings=load_harness_settings(ROOT / "harness_configs.toml"),
        programs=PROGRAMS,
        budgets=budgets,
        keys=keys,
        server_key_names=sorted(set(keys) - MODEL_KEYS) if server_key_names is None else server_key_names,
        codex_auth=auth,
        hello=HELLO,
        inherited=inherited or {},
    )


def assert_clean_claude_run(seen: Seen, scratch: Path, real_home: Path) -> None:
    """A run of test_session_answers_each_question_with_one_clean_run: its own home under scratch, gone now, that held
    the MCP config and the login while it ran, and an environment of the keys, the CLI's own variable, PATH, HOME
    (that home), and UV_CACHE_DIR and UV_PYTHON_INSTALL_DIR (under the session's HOME)."""
    home = seen.cwd
    assert home.is_relative_to(scratch)
    assert home != scratch
    assert not home.exists()
    assert seen.argv[0] == "claude"
    assert seen.argv[seen.argv.index("--mcp-config") + 1] == str(home / "mcp.json")
    assert set(seen.files) >= {"mcp.json", "auth.json"}
    assert seen.files["auth.json"] == '{"login": "codex-session"}'
    server = json.loads(seen.files["mcp.json"])["mcpServers"]["webrouter"]
    assert server["args"][server["args"].index("--log") + 1] == str(home / "calls.jsonl")
    assert seen.env["ANTHROPIC_API_KEY"] == "sk-ant-aaa111"
    assert seen.env["NIMBLE_API_KEY"] == "nim-bbb222"
    assert seen.env["CLAUDE_CONFIG_DIR"] == str(home)
    assert seen.env["HOME"] == str(home)
    assert seen.env["UV_CACHE_DIR"] == str(real_home / ".cache" / "uv")
    assert seen.env["UV_PYTHON_INSTALL_DIR"] == str(real_home / ".local" / "share" / "uv" / "python")
    assert seen.env["PATH"] == PATH
    assert set(seen.env) == {
        "ANTHROPIC_API_KEY",
        "NIMBLE_API_KEY",
        "CLAUDE_CONFIG_DIR",
        "HOME",
        "PATH",
        "UV_CACHE_DIR",
        "UV_PYTHON_INSTALL_DIR",
    }


async def test_session_answers_each_question_with_one_clean_run(tmp_path: Path) -> None:
    inherited = inherited_env({"HOME": str(tmp_path / "real-home"), "PATH": PATH, "WEBENCH_UNRELATED": "not for it"})
    auth = tmp_path / "auth.json"
    auth.write_text('{"login": "codex-session"}')
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    keys = {"ANTHROPIC_API_KEY": "sk-ant-aaa111", "NIMBLE_API_KEY": "nim-bbb222"}
    arm = HarnessArm(harness="claude-code", server="webrouter-mcp", cost_budget="told", time_budget="told")
    budgets = {"q1": QuestionBudget(cost_usd=0.05, time_s=60.0), "q2": QuestionBudget(cost_usd=0.2, time_s=150.0)}
    answers = {"Who won the 2026 Tour?": "Pogacar won.", "What is the capital of Peru?": "Lima."}
    run = FakeRun(lambda stdin: claude_stream("webrouter", next(a for q, a in answers.items() if q in stdin)), 2)

    session = HarnessSession(plan(arm, budgets, keys, auth, inherited), run, scratch)
    await session.send(job("q1", "Who won the 2026 Tour?"))
    await session.send(job("q2", "What is the capital of Peru?"))
    received = await receive_all(session, 3)
    await session.close()
    after_close = await receive_all(session, 1)

    assert received[0] == HELLO
    assert after_close == [None]
    lines = {line.prompt_id: line for line in received[1:] if isinstance(line, AnswerLine)}
    assert set(lines) == {"q1", "q2"}
    assert lines["q1"].ok is True
    assert lines["q1"].text == "Pogacar won."
    assert lines["q2"].ok is True
    assert lines["q2"].text == "Lima."
    for line in lines.values():
        assert len(line.turns) == 1
        assert line.turns[0].cost_usd == 0.25
        assert line.turns[0].latency_s == 7.5
        assert line.latency_s == 7.5
    assert sorted((call for line in lines.values() for call in line.calls), key=lambda call: call.request) == [
        Call(
            request='{"tool": "web_run", "arguments": {"task": "look up 1"}}',
            latency_s=2.0,
            method="search",
            served_by="exa",
            fee_usd=0.01,
            fee_source="reported",
        ),
        Call(
            request='{"tool": "web_run", "arguments": {"task": "look up 2"}}',
            latency_s=2.0,
            method="search",
            served_by="exa",
            fee_usd=0.01,
            fee_source="reported",
        ),
    ]

    assert len(run.seen) == 2
    by_question = {("q1" if "2026 Tour" in seen.stdin else "q2"): seen for seen in run.seen}
    assert set(by_question) == {"q1", "q2"}
    assert "web budget of $0.050" in by_question["q1"].stdin
    assert "time budget of 60 seconds" in by_question["q1"].stdin
    assert "web budget of $0.200" in by_question["q2"].stdin
    assert "time budget of 150 seconds" in by_question["q2"].stdin
    assert by_question["q1"].timeout_s == 120.0
    assert by_question["q2"].timeout_s == 300.0
    assert by_question["q1"].cwd != by_question["q2"].cwd
    for seen in run.seen:
        assert_clean_claude_run(seen, scratch, tmp_path / "real-home")
    assert auth.read_text() == '{"login": "codex-session"}'


async def test_session_fails_a_question_whose_run_raises_and_answers_the_others(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    arm = HarnessArm(harness="claude-code", server="webrouter-mcp", cost_budget="enforced")
    budgets = {"q-ok": QuestionBudget(cost_usd=0.1), "q-raise": QuestionBudget(cost_usd=0.3)}
    run = FakeRun(lambda stdin: claude_stream("webrouter", "An answer."), raise_for="Which run raises?")

    session = HarnessSession(plan(arm, budgets, {"ANTHROPIC_API_KEY": "sk-1"}, None), run, scratch)
    await session.send(job("q-raise", "Which run raises?"))
    await session.send(job("q-ok", "Which run answers?"))
    received = await receive_all(session, 3)
    await session.close()

    assert received[0] == HELLO
    lines = {line.prompt_id: line for line in received[1:] if isinstance(line, AnswerLine)}
    assert set(lines) == {"q-raise", "q-ok"}

    raised = lines["q-raise"]
    assert raised.ok is False
    assert raised.error is not None
    assert "OSError" in raised.error
    assert raised.turns == []

    assert lines["q-ok"].ok is True
    assert lines["q-ok"].text == "An answer."

    assert len(run.seen) == 2
    assert sorted("Which run raises?" in seen.stdin for seen in run.seen) == [False, True]
    for seen in run.seen:
        assert "mcp.json" in seen.files
        assert not seen.cwd.exists()


async def test_session_never_writes_a_key_into_the_config_home(tmp_path: Path) -> None:
    keys = {
        "NIMBLE_API_KEY": "-".join(("nimble", "secret", "7f3a9c")),
        "ANTHROPIC_API_KEY": "-".join(("sk-ant", "secret", "41d2e8")),
        "OPENAI_API_KEY": "-".join(("sk-openai", "secret", "b6c05e")),
    }
    auth = tmp_path / "auth.json"
    auth.write_text('{"login": "codex-session"}')
    arms = [
        (HarnessArm(harness="claude-code", server="nimble-mcp", cost_budget="enforced"), "mcp.json", None),
        (HarnessArm(harness="codex", server="webrouter-mcp", time_budget="told"), "config.toml", auth),
    ]
    assert arms
    for arm, config_file, codex_auth in arms:
        scratch = tmp_path / f"scratch-{arm.harness}"
        scratch.mkdir()
        budget = QuestionBudget(cost_usd=0.08) if arm.cost_budget != "none" else QuestionBudget(time_s=45.0)
        stream = (
            (lambda _: codex_stream("Fine."))
            if arm.harness == "codex"
            else (lambda _: claude_stream("nimble", "Fine."))
        )
        run = FakeRun(stream)

        session = HarnessSession(plan(arm, {"q": budget}, keys, codex_auth), run, scratch)
        await session.send(job("q", "Is anything leaked?"))
        received = await receive_all(session, 2)
        await session.close()

        assert received[0] == HELLO
        assert len(run.seen) == 1
        seen = run.seen[0]
        assert config_file in seen.files
        assert seen.files
        for name, content in seen.files.items():
            for value in keys.values():
                assert value not in content, f"{value[:6]}... written into {name}"
        assert set(keys.values()) <= set(seen.env.values())
        assert not seen.cwd.exists()


def server_of(seen: Seen) -> tuple[list[str], set[str]]:
    """The MCP server's command and the variables its CLI hands it, from the config file the run's home held."""
    if "mcp.json" in seen.files:
        server = json.loads(seen.files["mcp.json"])["mcpServers"]["webrouter"]
        return [server["command"], *server["args"]], set(server["env"])
    server = tomllib.loads(seen.files["config.toml"])["mcp_servers"]["webrouter"]
    return [server["command"], *server["args"]], {*server["env_vars"], *server["env"]}


@pytest.mark.parametrize("harness", ["claude-code", "codex"])
async def test_the_model_key_reaches_the_cli_but_never_its_mcp_server(harness: Harness, tmp_path: Path) -> None:
    keys = {"ANTHROPIC_API_KEY": "sk-ant-aaa111", "OPENAI_API_KEY": "sk-openai-ccc333", "EXA_API_KEY": "exa-ddd444"}
    arm = HarnessArm(harness=harness, server="webrouter-mcp")
    stream = (
        (lambda _: codex_stream("Fine.")) if harness == "codex" else (lambda _: claude_stream("webrouter", "Fine."))
    )
    run = FakeRun(stream)

    session = HarnessSession(plan(arm, {}, keys, None, server_key_names=["EXA_API_KEY"]), run, tmp_path)
    await session.send(job("q", "Which keys does the server get?"))
    await receive_all(session, 2)
    await session.close()

    seen = run.seen[0]
    command, server_env = server_of(seen)
    passed = set(command[command.index("--pass-env") + 1].split(","))
    assert seen.env["ANTHROPIC_API_KEY"] == "sk-ant-aaa111"
    assert "EXA_API_KEY" in server_env
    assert "EXA_API_KEY" in passed
    assert not MODEL_KEYS & server_env
    assert not MODEL_KEYS & passed


async def test_run_process_collects_output_and_kills_at_the_time_limit(tmp_path: Path) -> None:
    script = (
        "import os, sys\n"
        "data = sys.stdin.read()\n"
        "print('got:' + data)\n"
        "print('env:' + os.environ.get('WB_PROBE', 'missing'))\n"
        "print('home:' + str('HOME' in os.environ))\n"
        "print(os.getcwd())\n"
        "sys.stdout.flush()\n"
        "sys.stdout.buffer.write(b'bad:\\xff\\n')\n"
        "sys.exit(3)\n"
    )
    finished = await run_process(
        [sys.executable, "-c", script], env={"WB_PROBE": "probe-42"}, stdin="the question", cwd=tmp_path, timeout_s=30.0
    )
    assert finished.lines == ("got:the question", "env:probe-42", "home:False", str(tmp_path.resolve()), "bad:�")
    assert finished.timed_out is False
    assert finished.seconds > 0

    sleeper = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "print('started', flush=True)\n"
        "time.sleep(30)\n"
    )
    began = time.monotonic()
    stopped = await run_process([sys.executable, "-c", sleeper], env={}, stdin="", cwd=tmp_path, timeout_s=1.0)
    elapsed = time.monotonic() - began
    assert stopped.timed_out is True
    assert stopped.lines == ("started",)
    assert elapsed < 6.0
    assert stopped.seconds >= 1.0


CLI_STAND_IN = """
import json, subprocess, sys, time
from pathlib import Path
log, pid_file, upstream, root = map(Path, sys.argv[1:])
command = [sys.executable, str(upstream), str(pid_file)]
subprocess.Popen(
    [sys.executable, "-m", "webench.harness.proxy", "--upstream-cmd", json.dumps(command), "--price", "webrouter",
     "--log", str(log)],
    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, cwd=root,
)
while not log.exists():
    time.sleep(0.05)
print("ready", flush=True)
time.sleep(60)
"""


async def test_a_run_stopped_at_its_time_limit_leaves_no_upstream_of_its_proxy_running(tmp_path: Path) -> None:
    """The proxy's stdio upstream runs in a session of its own, outside the CLI's process group: only the proxy can
    stop it, so the proxy must get to stop it before it is killed."""
    pid_file = tmp_path / "upstream.pid"
    argv = [
        sys.executable,
        "-c",
        CLI_STAND_IN,
        str(tmp_path / "calls.jsonl"),
        str(pid_file),
        str(FAKE_UPSTREAM),
        str(ROOT),
    ]

    stopped = await run_process(argv, env={}, stdin="", cwd=tmp_path, timeout_s=5.0)

    assert stopped.timed_out is True
    assert stopped.exit_code is None
    assert stopped.lines == ("ready",)
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


def test_inherited_env_takes_path_home_and_uv_folders_from_the_env_given() -> None:
    env = {"PATH": "/opt/bin:/usr/bin", "HOME": "/home/ann", "WEBENCH_UNRELATED": "1", "EXA_API_KEY": "exa-1"}

    assert inherited_env(env) == {
        "PATH": "/opt/bin:/usr/bin",
        "HOME": "/home/ann",
        "UV_CACHE_DIR": "/home/ann/.cache/uv",
        "UV_PYTHON_INSTALL_DIR": "/home/ann/.local/share/uv/python",
    }
    assert inherited_env({**env, "UV_CACHE_DIR": "/cache/uv"})["UV_CACHE_DIR"] == "/cache/uv"


async def test_a_programming_error_in_a_run_propagates_instead_of_failing_the_answer(tmp_path: Path) -> None:
    arm = HarnessArm(harness="claude-code", server="nimble-mcp")
    run = FakeRun(lambda _: claude_stream("nimble", "Lima."), raise_for="Which run raises?", error=TypeError("bug"))
    session = HarnessSession(plan(arm, {}, {"ANTHROPIC_API_KEY": "sk-1"}, None), run, tmp_path)

    await session.send(job("q", "Which run raises?"))
    with pytest.raises(TypeError, match="bug"):
        await receive_all(session, 2)
    await session.close()


def stream_of(harness: Harness, server: str, answer: str) -> tuple[str, ...]:
    return claude_stream(server, answer) if harness == "claude-code" else codex_stream(answer)


class AnsweringRun:
    """The agent process: answers with ``lines``, records the env it got, and leaves the proxy's log as told:
    ``log`` None writes no log file, "" an empty one."""

    def __init__(self, lines: tuple[str, ...], log: str | None) -> None:
        self.lines = lines
        self.log = log
        self.envs: list[dict[str, str]] = []

    async def __call__(
        self, argv: Sequence[str], *, env: Mapping[str, str], stdin: str, cwd: Path, timeout_s: float
    ) -> ProcessResult:
        self.envs.append(dict(env))
        if self.log is not None:
            (cwd / "calls.jsonl").write_text(self.log)
        return ProcessResult(lines=self.lines, timed_out=False, exit_code=0, seconds=7.5)


async def answer_of(
    arm: HarnessArm, run: AnsweringRun, scratch: Path, inherited: dict[str, str] | None = None
) -> AnswerLine:
    keys = {"ANTHROPIC_API_KEY": "sk-1"} if arm.harness == "claude-code" else {"OPENAI_API_KEY": "sk-2"}
    session = HarnessSession(plan(arm, {}, keys, None, inherited), run, scratch)
    await session.send(job("q1", "What is the capital of Peru?"))
    received = await receive_all(session, 2)
    await session.close()
    line = received[1]
    assert isinstance(line, AnswerLine)
    return line


@pytest.mark.parametrize("harness", ["claude-code", "codex"])
async def test_session_gives_uv_its_python_install_dir_outside_the_clean_home(harness: Harness, tmp_path: Path) -> None:
    real_home = tmp_path / "real-home"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    arm = HarnessArm(harness=harness, server="webrouter-mcp")

    run = AnsweringRun(stream_of(harness, "webrouter", "Lima."), log="")
    await answer_of(arm, run, scratch, inherited_env({"HOME": str(real_home)}))
    assert len(run.envs) == 1
    assert run.envs[0]["HOME"] != str(real_home)
    assert run.envs[0].get("UV_PYTHON_INSTALL_DIR") == str(real_home / ".local" / "share" / "uv" / "python")

    pythons = {"HOME": str(real_home), "UV_PYTHON_INSTALL_DIR": str(tmp_path / "uv-pythons")}
    again = AnsweringRun(stream_of(harness, "webrouter", "Lima."), log="")
    await answer_of(arm, again, scratch, inherited_env(pythons))
    assert len(again.envs) == 1
    assert again.envs[0].get("UV_PYTHON_INSTALL_DIR") == str(tmp_path / "uv-pythons")


@pytest.mark.parametrize(
    ("harness", "read", "key"), [("claude-code", "ANTHROPIC_API_KEY", "sk-1"), ("codex", "CODEX_API_KEY", "sk-2")]
)
async def test_the_cli_gets_its_model_key_only_under_the_name_it_reads(
    harness: Harness, read: str, key: str, tmp_path: Path
) -> None:
    run = AnsweringRun(stream_of(harness, "webrouter", "Lima."), log="")
    await answer_of(HarnessArm(harness=harness, server="webrouter-mcp"), run, tmp_path)
    assert [{name for name, value in env.items() if value == key} for env in run.envs] == [{read}]


@pytest.mark.parametrize("harness", ["claude-code", "codex"])
async def test_a_missing_log_is_a_server_that_never_started_and_an_empty_one_a_run_with_no_calls(
    harness: Harness, tmp_path: Path
) -> None:
    arm = HarnessArm(harness=harness, server="nimble-mcp")

    no_log = AnsweringRun(stream_of(harness, "nimble", "Lima is the capital."), log=None)
    line = await answer_of(arm, no_log, tmp_path)
    assert line.ok is False
    assert line.error is not None
    assert line.error.startswith("server failed:")
    assert "nimble" in line.error
    assert not line.error.startswith("isolation")
    assert line.text == ""

    empty_log = AnsweringRun(stream_of(harness, "nimble", "Lima is the capital."), log="")
    line = await answer_of(arm, empty_log, tmp_path)
    assert line.ok is True
    assert line.error is None
    assert line.text == "Lima is the capital."
    assert line.calls == []


async def test_session_runs_each_cli_with_its_clean_home_as_home_and_keeps_uv_cache(tmp_path: Path) -> None:
    real_home = tmp_path / "real-home"
    inherited = inherited_env({"HOME": str(real_home)})
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    claude = HarnessArm(harness="claude-code", server="webrouter-mcp")
    run = FakeRun(lambda _: claude_stream("webrouter", "Lima."))
    session = HarnessSession(plan(claude, {}, {"ANTHROPIC_API_KEY": "sk-1"}, None, inherited), run, scratch)
    await session.send(job("q1", "What is the capital of Peru?"))
    received = await receive_all(session, 2)
    await session.close()
    assert isinstance(received[1], AnswerLine) and received[1].ok is True
    assert len(run.seen) == 1
    seen = run.seen[0]
    assert seen.cwd.is_relative_to(scratch)
    assert seen.env["HOME"] == str(seen.cwd)
    assert seen.env["UV_CACHE_DIR"] == str(real_home / ".cache" / "uv")

    inherited = inherited_env({"HOME": str(real_home), "UV_CACHE_DIR": str(tmp_path / "uv-cache")})
    codex = HarnessArm(harness="codex", server="webrouter-mcp")
    codex_run = FakeRun(lambda _: codex_stream("Lima."))
    codex_session = HarnessSession(plan(codex, {}, {"OPENAI_API_KEY": "sk-2"}, None, inherited), codex_run, scratch)
    await codex_session.send(job("q2", "What is the capital of Peru?"))
    await receive_all(codex_session, 2)
    await codex_session.close()
    assert len(codex_run.seen) == 1
    codex_seen = codex_run.seen[0]
    assert codex_seen.env["HOME"] == str(codex_seen.cwd)
    assert codex_seen.env["HOME"] != str(real_home)
    assert codex_seen.env["UV_CACHE_DIR"] == str(tmp_path / "uv-cache")


def logged_call(number: int) -> str:
    record = CallRecord(tool="nimble_search", args={"query": f"q{number}"}, price_usd=0.004, how="search fast")
    return record.model_dump_json()


@pytest.mark.parametrize("harness", ["claude-code", "codex"])
async def test_a_log_line_cut_short_by_a_killed_proxy_is_skipped_and_the_answer_kept(
    harness: Harness, tmp_path: Path
) -> None:
    arm = HarnessArm(harness=harness, server="nimble-mcp")
    run = AnsweringRun(stream_of(harness, "nimble", "Lima."), log=logged_call(1) + "\n" + logged_call(2)[:40])

    line = await answer_of(arm, run, tmp_path)

    assert line.ok is True
    assert line.text == "Lima."
    assert len(line.calls) == 1


async def test_a_bad_log_line_before_the_last_is_a_corrupt_record(tmp_path: Path) -> None:
    arm = HarnessArm(harness="claude-code", server="nimble-mcp")
    log = "\n".join([logged_call(1)[:40], logged_call(2)]) + "\n"
    run = AnsweringRun(stream_of("claude-code", "nimble", "Lima."), log=log)

    with pytest.raises(CorruptRecord, match="line 1"):
        await answer_of(arm, run, tmp_path)


async def test_a_logged_call_whose_text_holds_a_line_separator_is_read_whole(tmp_path: Path) -> None:
    arm = HarnessArm(harness="claude-code", server="nimble-mcp")
    record = CallRecord(tool="nimble_search", args={"query": "a b"}, price_usd=0.004, how="search fast")
    log = json.dumps(record.model_dump(), ensure_ascii=False) + "\n"
    run = AnsweringRun(stream_of("claude-code", "nimble", "Lima."), log=log)

    line = await answer_of(arm, run, tmp_path)

    assert line.ok is True
    assert len(line.calls) == 1
