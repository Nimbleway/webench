"""The stand-in model: an assistant's program meets it over HTTP in place of the real one, shows it its tools, and ends.
What the programs send is shaped as Claude Code and Codex sent it when they were recorded."""

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from tests.harness_fakes import KEYS
from tests.trial_command_fakes import EXTRACT, FETCH_RAW, SEARCH, WEB_RUN, Program, Served, Start, answer_of
from webench.harness.answer import ProcessResult
from webench.harness.session import RunProcess
from webench.models import Harness
from webench.trial.stand_in import GivenTool, StandInModel

FETCH_PAGE = Served("fetch__page", "One page of a long result.", {"page": "Which page of it."})
NO_ARGUMENTS = Served("budget_status", "What is left to spend.")

CLAUDE_CODE = ("claude", "-p", "--bare", "--model", "claude-opus-5-5", "--tools", "", "--output-format", "stream-json")
CODEX = ("codex", "exec", "--json", "--ephemeral", "--sandbox", "read-only", "--model", "gpt-6.2-sol", "-C", "/h", "-")
COMMANDS: dict[Harness, tuple[str, ...]] = {"claude-code": CLAUDE_CODE, "codex": CODEX}
MODEL_KEYS: dict[Harness, str] = {"claude-code": "ANTHROPIC_API_KEY", "codex": "OPENAI_API_KEY"}


def start_of(harness: Harness, cwd: Path, *, timeout_s: float = 60.0) -> Start:
    """A start as a harness run makes it: with the model's real key, and a provider's for the server."""
    key = MODEL_KEYS[harness]
    env = {key: KEYS[key], "EXA_API_KEY": KEYS["EXA_API_KEY"], "PATH": "/opt/agent/bin:/usr/bin", "HOME": str(cwd)}
    return Start(COMMANDS[harness], env, f"Who won in {cwd.name}?", cwd, timeout_s)


async def begun(run: RunProcess, start: Start) -> ProcessResult:
    return await run(start.argv, env=start.env, stdin=start.stdin, cwd=start.cwd, timeout_s=start.timeout_s)


def assert_given(given: Sequence[GivenTool], *served: Served) -> None:
    """``given`` is ``served`` and nothing else, each with its description and its arguments in its text."""
    texts = {tool.name: tool.text for tool in given}
    assert len(given) == len(served)
    assert sorted(texts) == sorted(tool.name for tool in served)
    for tool in served:
        for part in (tool.description, *tool.arguments, *tool.arguments.values()):
            assert part in texts[tool.name]


async def test_claude_codes_tools_are_read_from_its_request_and_its_run_ends_with_done(tmp_path: Path) -> None:
    """Its request has its own tools beside our server's, one of them without a description."""
    program = Program([WEB_RUN, FETCH_PAGE, EXTRACT, NO_ARGUMENTS], server="nimble")
    with StandInModel(program) as model:
        result = await begun(model.run("claude-code", "today"), start_of("claude-code", tmp_path))
        assert_given(model.given("today"), WEB_RUN, FETCH_PAGE, EXTRACT, NO_ARGUMENTS)
    assert answer_of(result) == "done"

    address = urlsplit(program.starts[0].address() or "")
    with pytest.raises(OSError):
        await asyncio.open_connection(address.hostname, address.port)


async def test_codex_is_asked_for_its_tools_until_its_server_is_up_and_then_ends_with_done(tmp_path: Path) -> None:
    """Every request holds the empty lists that came before, and a list that comes later isn't asked for."""
    program = Program([], [], [SEARCH, EXTRACT, FETCH_PAGE], [SEARCH, EXTRACT, FETCH_PAGE, WEB_RUN])
    with StandInModel(program) as model:
        result = await begun(model.run("codex", "today"), start_of("codex", tmp_path))
        assert_given(model.given("today"), SEARCH, EXTRACT, FETCH_PAGE)
    assert answer_of(result) == "done"
    assert program.asks == [3]


async def test_programs_without_our_tools_end_too_and_programs_started_together_keep_theirs_apart(
    tmp_path: Path,
) -> None:
    together = asyncio.Barrier(5)
    programs: dict[str, tuple[Harness, Program]] = {
        "today": ("claude-code", Program([SEARCH, EXTRACT], together=together)),
        "faster": ("claude-code", Program([WEB_RUN], together=together)),
        "bare": ("claude-code", Program([], together=together)),
        "codex-today": ("codex", Program([], [FETCH_RAW, SEARCH], together=together)),
        "codex-bare": ("codex", Program([], together=together)),
    }

    async def one_of_them(
        argv: Sequence[str], *, env: Mapping[str, str], stdin: str, cwd: Path, timeout_s: float
    ) -> ProcessResult:
        return await programs[cwd.name][1](argv, env=env, stdin=stdin, cwd=cwd, timeout_s=timeout_s)

    with StandInModel(one_of_them) as model:
        runs = [
            begun(model.run(harness, name), start_of(harness, tmp_path / name))
            for name, (harness, _) in programs.items()
        ]
        results = await asyncio.gather(*runs)
        assert [answer_of(result) for result in results] == ["done"] * 5
        assert_given(model.given("today"), SEARCH, EXTRACT)
        assert_given(model.given("faster"), WEB_RUN)
        assert_given(model.given("codex-today"), FETCH_RAW, SEARCH)
        assert model.given("bare") == ()
        assert model.given("codex-bare") == ()
    (asks,) = programs["codex-bare"][1].asks
    assert 2 < asks <= 30


@pytest.mark.parametrize("timeout_s", [30.0, 120.0, 1800.0])
@pytest.mark.parametrize("harness", ["claude-code", "codex"])
async def test_a_program_is_started_as_given_but_for_its_model_its_key_and_a_shorter_time(
    tmp_path: Path, harness: Harness, timeout_s: float
) -> None:
    program = Program([SEARCH])
    given = start_of(harness, tmp_path, timeout_s=timeout_s)
    with StandInModel(program) as model:
        await begun(model.run(harness, "today"), given)

    (start,) = program.starts
    assert start.meets_a_stand_in()
    assert 0 < start.timeout_s <= 120
    assert (start.stdin, start.cwd) == (given.stdin, given.cwd)

    real = KEYS[MODEL_KEYS[harness]]
    assert start.model_key()
    assert not [text for text in (*start.argv, *start.env.values()) if real in text]

    if harness == "claude-code":
        assert start.argv == given.argv
        own = {"ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY"}
    else:
        options = start.argv[2 : -len(given.argv[2:])]
        assert start.argv == ("codex", "exec", *options, *given.argv[2:])
        assert set(options[::2]) == {"-c"}
        assert start.codex_options().keys() == {"model_provider", "model_providers"}
        (provider,) = start.codex_options()["model_providers"].values()
        assert (provider["base_url"][-3:], provider["wire_api"]) == ("/v1", "responses")
        own = {"OPENAI_API_KEY", provider["env_key"]}
    assert {name: value for name, value in start.env.items() if name not in own} == {
        name: value for name, value in given.env.items() if name not in own
    }
