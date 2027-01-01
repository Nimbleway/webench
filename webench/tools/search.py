"""Search: the vendor's results, then the answer writer writes the text the scorers grade."""

import json

from webench.config import VendorConfig
from webench.models import Prompt, Vertical
from webench.tools.base import CallContext, ResponseDraft, classified, vendor_step
from webench.vendors.dispatch import search_vendor
from webench.vendors.errors import VendorOutputFailure
from webench.vendors.models import VendorOutput

RESULT_CHARS = 2500  # per result


def results_text(output: VendorOutput) -> str:
    """The results as the answer writer reads them: the server's reply when ``output`` holds one (``results_as``
    ``server_reply``), else ``[i] title\\nurl\\ncontent[:2500]``, joined by a blank line."""
    if output.server_reply is not None:
        return output.server_reply
    return "\n\n".join(
        f"[{i}] {result.title}\n{result.url}\n{result.content[:RESULT_CHARS]}"
        for i, result in enumerate(output.results, 1)
    )


def _read_urls(output: VendorOutput) -> list[str]:
    """The address of each result in ``results_text``: the server drops whole results from the end of a reply over
    budget. The reply says only how many it kept, since the server may mask part of an address in it."""
    kept = len(output.results) if output.server_reply is None else len(json.loads(output.server_reply)["results"])
    return [result.url for result in output.results[:kept] if result.url]


class SearchTool:
    name: Vertical = "search"
    submits_job = False

    def __init__(self, context: CallContext) -> None:
        self.context = context

    async def call(self, config: VendorConfig, prompt: Prompt) -> VendorOutput:
        """``search_vendor`` with the prompt's text as search's query param."""
        context = self.context
        searched = search_vendor(
            config,
            prompt.text,
            router=context.router,
            http=context.http,
            price_for=context.price_for,
            results_as=context.results_as,
        )
        return await classified(searched, context.secrets)

    async def poll(self, config: VendorConfig, submitted: VendorOutput) -> VendorOutput:
        """Search submits no job: its output is already whole."""
        return submitted

    async def response(self, output: VendorOutput, prompt: Prompt) -> ResponseDraft:
        """``results_text``, then the answer writer; zero results raise ``VendorOutputFailure("vendor", "empty")``
        before any answer-writer call: the vendor step's failure, so ``--retry-failed`` asks the vendor again rather
        than reusing the empty results."""
        return await written_from_results(self.context, output, prompt)


def own_answer(output: VendorOutput) -> ResponseDraft:
    """The vendor's own answer, its citations, one vendor step; a blank one raises ``VendorOutputFailure("vendor",
    "empty")``."""
    if not (output.response and output.response.strip()):
        raise VendorOutputFailure("vendor", "empty", message=f"{output.vendor} returned a blank response")
    return ResponseDraft(text=output.response, citations=list(output.citations), steps=[vendor_step(output)])


async def written_from_results(context: CallContext, output: VendorOutput, prompt: Prompt) -> ResponseDraft:
    """The answer writer's answer from ``output``'s results: a vendor step, then the answer writer's. Zero results
    raise ``VendorOutputFailure("vendor", "empty")`` before any answer-writer call."""
    if not output.results:
        raise VendorOutputFailure("vendor", "empty", message=f"{output.vendor} returned no results")
    written = await classified(context.answer_writer.write(prompt, results_text(output)), context.secrets)
    return ResponseDraft(text=written.text, citations=_read_urls(output), steps=[vendor_step(output), written.step])
