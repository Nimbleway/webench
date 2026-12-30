"""The run rules for parity (``parity_rules.toml``): the differences a run may have, each with its reason."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import Field

from webench.errors import InvalidParityRules
from webench.models import Record
from webench.parity.facts import Difference
from webench.toml_files import load_toml_model

PARITY_RULES = "parity_rules.toml"  # at the repo root
ANY_VALUE = "*"
RunKind = Literal["validate", "harness"]


class Allowed(Record):
    """One difference a run of kind ``run``, with its server set up as one of ``setups``, may have: this one, at this
    value, or at any (``ANY_VALUE``, for a text each build words anew)."""

    run: RunKind
    setups: tuple[str, ...] = ("default",)
    difference: str
    value: str
    reason: str = Field(min_length=1)

    def covers(self, difference: Difference) -> bool:
        return self.difference == difference.name and self.value in (ANY_VALUE, difference.run)


class _Rules(Record):
    allowed: list[Allowed] = []


class Judged(Record):
    """A difference and the reason the rules give for it: None when they don't name it, which stops the run."""

    subject: str  # the agent config, or the build, it was found on
    difference: Difference
    reason: str | None

    def __str__(self) -> str:
        return f"{self.subject}: {self.difference}: {self.reason or 'NOT IN THE RUN RULES'}"


def load_parity_rules(path: Path, run: RunKind, setup: str = "default") -> list[Allowed]:
    """The differences ``path`` allows a run of kind ``run`` with that server ``setup``. InvalidParityRules when it
    can't be read as rules."""
    rules = load_toml_model(path, _Rules, lambda reason: InvalidParityRules(f"{path}: {reason}; fix those rules"))
    return [allowed for allowed in rules.allowed if allowed.run == run and setup in allowed.setups]


def judged(subject: str, found: Sequence[Difference], rules: Sequence[Allowed]) -> list[Judged]:
    return [
        Judged(
            subject=subject,
            difference=difference,
            reason=next((rule.reason for rule in rules if rule.covers(difference)), None),
        )
        for difference in found
    ]
