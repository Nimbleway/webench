"""The base of every model web-evals stores or returns: frozen, and refusing a field it doesn't know, so a misspelt or
renamed field in a saved file is an error, never dropped in silence."""

from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator


class Strict(BaseModel):
    """A stored or public model: frozen, unknown fields refused. A computed field is written with the rest
    (``model_dump``) but always computed again, so reading one back drops it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _computed_on_disk(cls, value: Any) -> Any:
        if (
            cls.model_computed_fields
            and isinstance(value, dict)
            and (computed := cls.model_computed_fields.keys() & value.keys())
        ):
            value = {k: v for k, v in value.items() if k not in computed}
        return value
