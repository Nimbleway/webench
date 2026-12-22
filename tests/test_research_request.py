"""What a research vendor is sent for a job's question: the cases the public use-case configs don't reach."""

from typing import Any

from tests.fixtures import prompt
from webench.config import VendorConfig
from webench.vendors.research_request import research_request, strict_schema

SCHEMA: dict[str, Any] = {"properties": {"name": {"type": "string"}}}  # an object by its properties, no "type"


def test_a_nimble_job_keeps_the_configs_own_provider_options() -> None:
    own = VendorConfig(vendor="nimble", tool="research", tier="high", params={"provider_options": {"region": "us"}})
    job = prompt("uc:j:1", text="Q", instructions="INSTRUCTIONS", task="TASK", output_schema=SCHEMA)
    _, params = research_request(own, job)
    assert params["provider_options"] == {"region": "us", "skill": "INSTRUCTIONS"}


def test_strict_schema_treats_a_node_with_properties_as_an_object() -> None:
    assert strict_schema(SCHEMA) == {**SCHEMA, "required": ["name"], "additionalProperties": False}
