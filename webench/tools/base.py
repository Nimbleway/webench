"""The tool protocol the runner drives, and what every tool shares.

A tool puts a prompt to a vendor config (``call``) and turns what came back into the text the scorers grade
(``response``). A tool that ``submits_job`` returns from ``call`` with a ``request_id`` and finishes in ``poll``, so the
runner can record a ``pending`` response in between; the others return the vendor's whole output from ``call``.
"""

from collections.abc import Awaitable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from webench.answer_writer import WrittenAnswer
from webench.config import VendorConfig
from webench.models import Prompt, Record, ResultsAs, Step, Vertical
from webench.vendors.errors import classify_failure
from webench.vendors.models import VendorOutput
from webench.vendors.ports import HttpClient, Router
from webench.vendors.prices import PriceFor


class WritesAnswers(Protocol):
    async def write(self, prompt: Prompt, results_text: str) -> WrittenAnswer: ...


@dataclass(frozen=True)
class CallContext:
    """What a tool calls through: WebRouter, the direct vendors' HTTP client, the answer writer and the key values
    to redact from errors."""

    router: Router
    http: HttpClient
    answer_writer: WritesAnswers
    price_for: PriceFor
    results_as: ResultsAs  # the answer writer's own setting; no default, so no factory can forget it
    secrets: Sequence[str] = field(default_factory=tuple)


class ResponseDraft(Record):
    """The text the scorers grade, its citations, and the paid steps behind it (vendor, then any answer writer)."""

    text: str
    citations: list[str]
    steps: list[Step]


class ToolAdapter(Protocol):
    """A tool as the runner drives it. Every failure it raises is a classified ``VendorFailure``."""

    name: Vertical
    submits_job: bool

    async def call(self, config: VendorConfig, prompt: Prompt) -> VendorOutput: ...

    async def poll(self, config: VendorConfig, submitted: VendorOutput) -> VendorOutput: ...

    async def response(self, output: VendorOutput, prompt: Prompt) -> ResponseDraft: ...


def vendor_step(output: VendorOutput) -> Step:
    """The vendor's step of a response: its latency, cost and request id."""
    return Step(
        kind="vendor",
        latency_s=output.latency_s,
        cost_usd=output.cost_usd,
        cost_source=output.cost_source,
        request_id=output.request_id,
    )


async def classified[T](step: Awaitable[T], secrets: Sequence[str]) -> T:
    """``await step``, raising any failure as a classified, redacted ``VendorFailure``."""
    try:
        return await step
    except Exception as error:
        # from None: the original exception's text can quote a key (a bearer header, a URL's key param), and as
        # __cause__ it would print unredacted in any traceback. The classified failure carries its redacted text.
        raise classify_failure(error, secrets) from None
