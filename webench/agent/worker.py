"""The worker: answers the questions it is given, with the WebRouter build of the environment it runs in.

It runs as ``python -m webench.agent.worker`` inside an agent config's own environment, with this repo's ``src`` on
the path. It reads one job per line on stdin and writes one answer per line on stdout, the first saying what it
runs. Nothing else reaches stdout (``answer_stream``), so a library that prints can't break the lines.

Each job names its arm. An environment with no WebRouter installed can still answer the ``alone`` and ``native``
arms: its hello names no build, and a ``webrouter`` job there fails as that job's error.
"""

import argparse
import asyncio
import contextlib
import importlib
import importlib.metadata
import json
import os
import sys
import time
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Iterable, Mapping
from contextlib import AbstractAsyncContextManager
from typing import Any, TextIO

from webench.agent.loop import ModelSession, Web, answer, as_is, described
from webench.agent.models import Clients, new_session
from webench.agent.served import DIRECT, Served
from webench.agent.web import Run, WebTool
from webench.agent.wire import AnswerLine, Hello, Job, NotAJob

ERROR_CHARS = 300


SECRET_NAMES = ("KEY", "TOKEN", "SECRET", "PASSWORD")  # in the name of an environment variable holding a credential
SECRET_MIN_CHARS = 8  # a shorter value is no credential, and redacting it would eat ordinary words
MASK = "***"


def env_redactor(env: Mapping[str, str]) -> Callable[[str], str]:
    """Replaces every credential in ``env`` with ``***``, longest first. The worker holds the keys, so it redacts
    its own errors before they are cut and sent on; the caller redacts again with its own rule."""
    secrets = sorted(
        {
            value
            for name, value in env.items()
            if len(value) >= SECRET_MIN_CHARS and any(part in name.upper() for part in SECRET_NAMES)
        },
        key=len,
        reverse=True,
    )

    def redact(text: str) -> str:
        for secret in secrets:
            text = text.replace(secret, MASK)
        return text

    return redact


async def _each(lines: AsyncIterable[str] | Iterable[str]) -> AsyncIterator[str]:
    if isinstance(lines, AsyncIterable):
        async for line in lines:
            yield line
    else:
        for line in lines:
            yield line


async def _stdin_lines() -> AsyncIterator[str]:
    """stdin's lines as they arrive, read off the event loop so answers go on meanwhile."""
    while line := await asyncio.to_thread(sys.stdin.readline):
        yield line


OpenWeb = Callable[[Job], AbstractAsyncContextManager[Web]]
"""Opens one question's web tools, closed once it is answered."""


async def serve(
    lines: AsyncIterable[str] | Iterable[str],
    write: Callable[[str], None],
    *,
    complain: Callable[[str], None] = lambda text: print(text, file=sys.stderr, flush=True),
    new_session: Callable[[Job, Served], ModelSession],
    run: Run,
    open_web: OpenWeb | None = None,
    concurrency: int,
    sleep: Callable[[float], Awaitable[None]] | None = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
    redact: Callable[[str], str] = as_is,
    web_slots: int | None = None,
    web_retries: int = 0,
) -> None:
    """Answer every job line, ``concurrency`` at once, writing each answer line as it is ready. A job is started as
    soon as its line arrives, so the caller can send a few, wait for answers, and send more. A blank line is
    skipped. Never raises for one job: its failure is its own line. A line with no prompt id can't be answered (the
    caller couldn't match the answer to a job), so it goes to ``complain``: the worker's log.

    ``open_web`` replaces ``run`` for the webrouter arm: each question gets web tools of its own.

    ``web_slots`` caps the web calls in flight across all jobs (our own queue), and ``web_retries`` retries a
    rate-limited call after a backoff; each call records the time either kept it waiting (``Call.wait_s``)."""
    slots = asyncio.Semaphore(concurrency)
    web_queue = asyncio.Semaphore(web_slots) if web_slots else None

    def fail(prompt_id: str | None, error: str) -> None:
        if prompt_id is None:
            complain(error)
        else:
            write(AnswerLine.failed(prompt_id, error).to_line())

    def web_of(job: Job) -> AbstractAsyncContextManager[Web]:
        if open_web is not None and job.arm == "webrouter":
            return open_web(job)
        return contextlib.nullcontext(
            WebTool(
                run,
                max_calls=job.max_calls,
                clock=clock,
                redact=redact,
                slots=web_queue,
                rate_limit_retries=web_retries,
                sleep=sleep or _no_wait,
            )
        )

    async def one(line: str) -> None:
        try:
            job = Job.parse(line)
        except NotAJob as error:
            fail(error.prompt_id, str(error))
            return
        try:
            async with slots, web_of(job) as web:
                made = await answer(
                    lambda: new_session(job, web.served), web, job.limits(), sleep=sleep, clock=clock, redact=redact
                )
                write(AnswerLine.of(job.prompt_id, made).to_line())
        except Exception as error:  # this job's failure only: the others go on
            fail(job.prompt_id, described(error, redact, ERROR_CHARS))

    answering = [asyncio.create_task(one(line)) async for line in _each(lines) if line.strip()]
    await asyncio.gather(*answering)


async def _no_wait(seconds: float) -> None:
    """``sleep`` None: no waits, in tests."""


def answer_stream() -> TextIO:
    """Stdout, for answer lines only. Everything else written to stdout from here on, by Python or by a C library,
    goes to stderr: the process's stdout is moved there, after the answers keep a copy of where it went."""
    answers = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    return answers


class NoWebRouter(RuntimeError):
    """A webrouter job in an environment with no WebRouter installed."""


NO_WEB_ROUTER = "WebRouter isn't installed in this worker's environment: it answers the alone and native arms only"


async def _no_router(request: str, left_usd: float) -> Any:
    raise NoWebRouter(NO_WEB_ROUTER)


def installed_web_router(import_module: Callable[[str], Any] = importlib.import_module) -> tuple[Any, Any, str] | None:
    """WebRouter, its contract module and its version; None when WebRouter isn't installed. A WebRouter that is
    installed but can't be imported (a package of its own is missing) raises instead: the worker is unusable and its
    log says why, rather than every webrouter job failing as if there were no WebRouter."""
    try:
        web_router = import_module("web_router")
    except ModuleNotFoundError as error:
        if error.name != "web_router":
            raise
        return None
    return web_router, import_module("web_router.routing.contract"), importlib.metadata.version("webrouter")


def job_sessions(clients: Mapping[str, Any], *, web_router_installed: bool) -> Callable[..., ModelSession]:
    """What opens a job's conversation. NoWebRouter for a webrouter job when there is no WebRouter, before the model
    is asked anything: it would be paid to answer with a tool that can only fail."""

    def session(job: Job, served: Served = DIRECT) -> ModelSession:
        if job.arm == "webrouter" and not web_router_installed:
            raise NoWebRouter(NO_WEB_ROUTER)
        return new_session(clients, job.model, job.arm, job.prompt(), served)

    return session


def server_web(settings: Mapping[str, str], redact: Callable[[str], str]) -> OpenWeb:
    """Each question's web tools from the installed build's own MCP server. Imported here: ``server_web`` needs the
    MCP library, which a worker of another arm doesn't have."""
    module = importlib.import_module("webench.agent.server_web")

    def opened(job: Job) -> AbstractAsyncContextManager[Web]:
        web: AbstractAsyncContextManager[Web] = module.open_web(settings, max_calls=job.max_calls, redact=redact)
        return web

    return opened


async def _main(
    router_name: str, concurrency: int, web_slots: int | None, web_retries: int, server: Mapping[str, str] | None
) -> None:
    out = answer_stream()  # before the imports: a library may print as it loads
    found = installed_web_router()
    clients = Clients()
    redact = env_redactor(os.environ)
    open_web = server_web(server, redact) if server is not None and found is not None else None
    with out:

        def write(line: str) -> None:
            out.write(line + "\n")
            out.flush()

        write(Hello(found[2] if found else "", router_name).to_line())
        async with contextlib.AsyncExitStack() as routers:
            run: Run = _no_router
            if found is not None and open_web is None:
                web_router, contract, _ = found
                router = await routers.enter_async_context(web_router.AsyncWebRouter(router=router_name))

                async def run(request: str, left_usd: float) -> Any:
                    return await router.run(request, budget=contract.Budget(max_cost_usd=left_usd))

            await serve(
                _stdin_lines(),
                write,
                new_session=job_sessions(clients, web_router_installed=found is not None),
                run=run,
                open_web=open_web,
                concurrency=concurrency,
                redact=redact,
                web_slots=web_slots,
                web_retries=web_retries,
            )


def _at_least(least: int) -> Callable[[str], int]:
    """An argparse type: a whole number no smaller than ``least``."""

    def parsed(text: str) -> int:
        if (number := int(text)) < least:
            raise argparse.ArgumentTypeError(f"{text} is under {least}")
        return number

    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer the job lines on stdin; write answer lines to stdout.")
    parser.add_argument("--router", default="data-driven", help="the WebRouter router the web tool asks")
    parser.add_argument("--concurrency", type=int, required=True, help="questions at once: the parent's window")
    parser.add_argument(
        "--web-slots", type=_at_least(1), default=None, help="web calls in flight at once (default: no cap)"
    )
    parser.add_argument(
        "--web-retries",
        type=_at_least(0),
        default=0,
        help="retries of a rate-limited web call, after a backoff (default: 0)",
    )
    parser.add_argument(
        "--server",
        type=json.loads,
        default=None,
        help="serve each question the build's own MCP server, with these settings (a JSON object; {}: a default one)",
    )
    args = parser.parse_args()
    if args.server is not None and (args.web_slots is not None or args.web_retries):
        parser.error("--web-slots and --web-retries are for the library's web tool, not --server")
    asyncio.run(_main(args.router, args.concurrency, args.web_slots, args.web_retries, args.server))


if __name__ == "__main__":
    main()
