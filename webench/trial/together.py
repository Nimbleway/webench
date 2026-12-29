"""Sessions that get their questions at the same moment, however long each of them takes to start."""

import asyncio
from collections.abc import Mapping

from webench.agent.wire import AnswerLine, Hello, Job
from webench.models import AgentConfig
from webench.validation.run import StartWorker, WorkerSession


class _TogetherSession:
    """Passes the session's hello on when all of them have said theirs: nobody is asked anything before its hello."""

    def __init__(self, session: WorkerSession, all_ready: asyncio.Barrier) -> None:
        self._session = session
        self._all_ready = all_ready
        self._greeted = False

    async def send(self, job: Job) -> None:
        await self._session.send(job)

    async def receive(self) -> Hello | AnswerLine | None:
        if self._greeted:
            return await self._session.receive()
        self._greeted = True
        line = None
        try:
            line = await self._session.receive()
        finally:
            if not isinstance(line, Hello):
                await self._all_ready.abort()
        if isinstance(line, Hello):
            await self._all_ready.wait()
        return line

    async def close(self) -> None:
        await self._session.close()


def together(start: Mapping[str, StartWorker], sessions: int) -> StartWorker:
    """Starts the session of a config by its name in ``start``. When one of the ``sessions`` can't start, none of them
    is asked anything: the others' answers would have nothing to be compared with."""
    all_ready = asyncio.Barrier(sessions)

    async def start_one(config: AgentConfig) -> WorkerSession:
        try:
            session = await start[config.name](config)
        except Exception:
            await all_ready.abort()
            raise
        return _TogetherSession(session, all_ready)

    return start_one
