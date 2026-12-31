"""What a research vendor is sent for one prompt: the query and the params, shaped per vendor for a job's question.

A prompt built from a job (``Prompt.instructions``, ``Prompt.task`` and ``Prompt.output_schema`` all set) goes to
Nimble and Parallel as the benchmark they were ported from sent it
(Public-benchmarks ``usecase_bench/arms.py`` at 7181eed):

- **nimble:** the task as the input, the instructions as the run's ``skill``, the schema as its ``output_schema``, and
  the job's use case.
- **parallel:** the instructions, the task and a line asking for JSON as the input; the schema as the run's output
  schema, in the strict form Parallel takes (``strict_schema``).

Every other vendor, and every other prompt, is sent ``Prompt.asked_text()`` with the config's params, as before. Each
Nimble run, a job's or not, gets an agent of its own (``SENT_WITH_EVERY_CALL``).
"""

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from webench.config import VendorConfig
from webench.models import ManifestVendorConfig, Prompt

ResearchConfig = VendorConfig | ManifestVendorConfig
Shaped = tuple[str, dict[str, Any]]  # (query, params)


@dataclass(frozen=True)
class Job:
    """A prompt built from a job: its instructions, task and output schema, all set."""

    instructions: str
    task: str
    schema: dict[str, Any]


SENT_WITH_EVERY_CALL: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {"nimble": MappingProxyType({"agent_name": None})}
)
"""Per vendor, the ``provider_options`` of every research call, over the config's. Nimble: each run gets an agent of its
own (null, over the name WebRouter gives)."""

STORED_SETTINGS: Mapping[str, frozenset[str]] = MappingProxyType({"nimble": frozenset({"trust_mode"})})
"""Per vendor, the ``provider_options`` a research config names so that no account's default decides them."""


def strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """``schema`` with every object's properties all required and no others allowed, as Parallel wants it; nullable
    types keep "unknown" possible. The old benchmark's ``strict``, unchanged."""
    strict = copy.deepcopy(schema)

    def walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") == "object" or "properties" in node:
            properties = node.get("properties", {})
            node["required"] = list(properties)
            node["additionalProperties"] = False
            for value in properties.values():
                walk(value)
        if "items" in node:
            walk(node["items"])

    walk(strict)
    return strict


def _with_provider_options(params: dict[str, Any], options: Mapping[str, Any]) -> dict[str, Any]:
    """``params`` with ``options`` over its own ``provider_options``."""
    return {**params, "provider_options": {**params.get("provider_options", {}), **options}}


def research_params(config: ResearchConfig) -> dict[str, Any]:
    """The params a plain question goes to ``config``'s vendor with."""
    always = SENT_WITH_EVERY_CALL.get(config.vendor)
    return config.params if always is None else _with_provider_options(config.params, always)


def _nimble_job(config: ResearchConfig, prompt: Prompt, job: Job) -> Shaped:
    options = {"skill": job.instructions} | ({"use_case": prompt.use_case} if prompt.use_case else {})
    return job.task, _with_provider_options({**research_params(config), "output_schema": job.schema}, options)


def _parallel_job(config: ResearchConfig, prompt: Prompt, job: Job) -> Shaped:
    query = f"{job.instructions}\n\nTask: {job.task}\n\nReturn JSON matching the output schema."
    return query, {**config.params, "output_schema": strict_schema(job.schema)}


_JOB_REQUESTS: Mapping[str, Callable[[ResearchConfig, Prompt, Job], Shaped]] = MappingProxyType(
    {"nimble": _nimble_job, "parallel": _parallel_job}
)
"""How a vendor with its own job fields is sent a job's question; any other vendor gets the text."""


def _job_of(vendor: str, prompt: Prompt) -> Job | None:
    """``prompt`` as the job ``vendor`` is sent in its own fields; None when it's sent the prompt's text."""
    instructions, task, schema = prompt.instructions, prompt.task, prompt.output_schema
    if vendor not in _JOB_REQUESTS or instructions is None or task is None or schema is None:
        return None
    return Job(instructions=instructions, task=task, schema=schema)


def sent_as_job(vendor: str, prompt: Prompt) -> bool:
    """Whether a research ``prompt`` goes to ``vendor`` as a job (instructions and a schema in the vendor's own
    fields) instead of as its text. A board counts these: a job's score doesn't measure a plain question."""
    return prompt.vertical == "research" and _job_of(vendor, prompt) is not None


def research_request(config: ResearchConfig, prompt: Prompt) -> Shaped:
    """``(query, params)`` to submit ``prompt`` to ``config``'s vendor with."""
    job = _job_of(config.vendor, prompt)
    if job is None:
        return prompt.asked_text(), research_params(config)
    return _JOB_REQUESTS[config.vendor](config, prompt, job)
