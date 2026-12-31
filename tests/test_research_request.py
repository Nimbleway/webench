"""What a research vendor is sent for a job's question: the cases the faithful-port tests don't reach."""

from typing import Any

from tests.fixtures import prompt
from webench.config import VendorConfig
from webench.vendors.research_request import research_request, strict_schema

SCHEMA: dict[str, Any] = {"properties": {"name": {"type": "string"}}}  # an object by its properties, no "type"


def test_a_nimble_job_keeps_the_configs_own_provider_options() -> None:
    own = VendorConfig(vendor="nimble", tool="research", tier="high", params={"provider_options": {"region": "us"}})
    job = prompt("uc:j:1", text="Q", instructions="INSTRUCTIONS", task="TASK", output_schema=SCHEMA)
    _, params = research_request(own, job)
    assert params["provider_options"] == {"region": "us", "skill": "INSTRUCTIONS", "agent_name": None}


def test_no_two_nimble_answers_share_an_agent() -> None:
    """Each run gets an agent of its own: null, over the name WebRouter gives."""
    params = {"effort": "low", "provider_options": {"trust_mode": "full_trust"}}
    own = VendorConfig(vendor="nimble", tool="research", tier="low", params=params)
    job = prompt("uc:j:1", text="Q", instructions="INSTRUCTIONS", task="TASK", output_schema=SCHEMA)
    _, sent_for_a_job = research_request(own, job)
    _, sent_for_a_question = research_request(own, prompt("r1", text="Compare A and B."))
    alone = {"trust_mode": "full_trust", "agent_name": None}
    assert sent_for_a_question == {"effort": "low", "provider_options": alone}
    assert sent_for_a_job["provider_options"] == {**alone, "skill": "INSTRUCTIONS"}
    assert own.params == params  # the config, and so its hash, is untouched


def test_strict_schema_treats_a_node_with_properties_as_an_object() -> None:
    assert strict_schema(SCHEMA) == {**SCHEMA, "required": ["name"], "additionalProperties": False}
