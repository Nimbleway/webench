"""Research: the vendor's own response, as-is, through WebRouter, or from the vendor's own agent
(``direct.exa_agent``).

Research by search (``config.SEARCH_BACKED_RESEARCH``) is the exception: its vendor returns results, not an answer,
so the answer writer writes the response from them, as for Search.
"""

from collections.abc import Mapping
from typing import Any

from webench.config import SEARCH_BACKED_RESEARCH, VendorConfig
from webench.models import Prompt, Vertical
from webench.tools.base import CallContext, ResponseDraft, classified
from webench.tools.search import own_answer, written_from_results
from webench.vendors.direct.exa_agent import ExaAgent
from webench.vendors.errors import VendorFailure
from webench.vendors.models import VendorOutput
from webench.vendors.ports import ResearchJob
from webench.vendors.research_request import research_request
from webench.vendors.webrouter import research_result, search, submit_research


class ResearchTool:
    name: Vertical = "research"
    submits_job = True  # the runner records a pending response with the job's id before polling

    def __init__(self, context: CallContext) -> None:
        self.context = context
        # submitted in this process, by job id, with the params sent (what ``_cost`` prices by)
        self._jobs: dict[str, tuple[ResearchJob, Mapping[str, Any]]] = {}

    async def call(self, config: VendorConfig, prompt: Prompt) -> VendorOutput:
        """Submit the job (``research_request``'s query and params); the output holds only its id (``request_id``)
        and the time submitting took. Research by search answers here, whole."""
        query, params = research_request(config, prompt)
        return await classified(self._call(config, query, params), self.context.secrets)

    async def _call(self, config: VendorConfig, query: str, params: Mapping[str, Any]) -> VendorOutput:
        context = self.context
        if config.searches_for_research:
            found = await search(config, query, context.router)
            return found.model_copy(update={"tool": "research"})
        asked = ExaAgent(context.http) if config.asks_own_agent else context.router
        submitted, job = await submit_research(config, query, asked, params)
        self._jobs[job.job_id] = (job, params)
        return submitted

    async def poll(self, config: VendorConfig, submitted: VendorOutput) -> VendorOutput:
        """Wait for the job ``call`` submitted. WebRouter can't re-attach to a job from another process, so a job
        lost to a crash is submitted again on resume (counted as re-paid)."""
        if config.searches_for_research:
            # ``call`` already timed the whole answer, and the runner adds a poll's wait to it: nothing was waited.
            return submitted.model_copy(update={"latency_s": 0.0})
        submitted_job = self._jobs.get(submitted.request_id or "")
        if submitted_job is None:
            raise VendorFailure(
                "ours", "job_lost", message=f"research job {submitted.request_id} isn't in this process"
            )
        job, sent = submitted_job
        output = await classified(research_result(config, job, sent), self.context.secrets)
        del self._jobs[job.job_id]
        return output

    async def response(self, output: VendorOutput, prompt: Prompt) -> ResponseDraft:
        """The vendor's response (or the JSON of its structured response), its citations, one vendor step; a
        blank response raises ``VendorOutputFailure("vendor", "empty")``. Research by search: the answer writer's
        answer from the results (``written_from_results``)."""
        if output.vendor in SEARCH_BACKED_RESEARCH and output.response is None:
            return await written_from_results(self.context, output, prompt)
        return own_answer(output)
