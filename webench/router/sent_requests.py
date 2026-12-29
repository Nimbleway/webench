"""Whether a user's call sends the request a run measures, once the method table names the config first.

``sent_requests_worker`` records the requests in a process of its own, on a connection that reaches no one."""

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import TypeAdapter

from webench.config import VendorConfig
from webench.errors import RequestCheckFailed
from webench.models import Record, Vertical

WORKER_MODULE = "webench.router.sent_requests_worker"
SOURCE = Path(__file__).resolve().parents[2]
TIMEOUT_S = 60.0
LOG_TAIL_CHARS = 600


class SentRequest(Record):
    """Whether a user's call sends the request the run measures, once the table names the config first."""

    vendor_config: str
    differs: tuple[str, ...] = ()  # the fields that differ on ``web_run``; empty when it is the measured request
    direct_differs: tuple[str, ...] = ()  # the same for the server's own tool with the router off


SENT_REQUESTS = TypeAdapter(tuple[SentRequest, ...])
"""The worker's one line on stdout."""


class RequestCheck(Record):
    """What the worker is asked, on its stdin: ``sent_requests``'s own arguments."""

    configs: tuple[VendorConfig, ...]
    table: Path | None
    tool: Vertical


def sent_requests(configs: Sequence[VendorConfig], table: Path | None, tool: Vertical) -> tuple[SentRequest, ...]:
    """One entry per config, in the order given, for ``table`` (None: the installed one) naming that config first.
    Nothing is sent and no key of the caller is used. RequestCheckFailed when the requests can't be recorded."""
    try:
        done = subprocess.run(
            [sys.executable, "-m", WORKER_MODULE],
            input=RequestCheck(configs=tuple(configs), table=table, tool=tool).model_dump_json().encode(),
            capture_output=True,
            env={"PYTHONPATH": str(SOURCE)},  # nothing of the caller's: a key or a WebRouter setting changes the calls
            timeout=TIMEOUT_S,
            check=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        log = (error.stderr or b"").decode(errors="replace").strip()[-LOG_TAIL_CHARS:]
        raise RequestCheckFailed(
            f"the $0 check of the request a user's call sends didn't finish: {error}\nThe end of its log:\n{log}"
        ) from error
    return SENT_REQUESTS.validate_json(done.stdout)
