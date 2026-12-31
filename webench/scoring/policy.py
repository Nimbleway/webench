"""Who may fact-check an answer: the one value every judging command passes down to the scorer.

A run that can't use every evidence vendor (a revoked key) says which to leave out. A run with one vendor left
may also let it check an answer written from its own results. Both change what the scores mean, so they are one
policy, and it names the verdicts it produces: scores made under different policies never share a file.
"""

from collections.abc import Collection, Sequence
from typing import Self

from pydantic import Field, field_validator

from webench.models import Record

OWN_EVIDENCE = "+own-evidence"
ANY_LEFT = "+any-left"


class EvidencePolicy(Record):
    """The default policy leaves nothing out and keeps every answer's own vendors out of its fact-check."""

    exclude: tuple[str, ...] = ()  # evidence vendors that never check an answer
    allow_own: bool = False  # when no other is left, a vendor an answer used may check it: not independent
    # When no other is left, the pick keeps out only ``exclude``: the earlier research harness's rule for its answers.
    # Left out of a record while off, so records of every other policy read as before.
    exclude_only_when_none_left: bool = Field(default=False, exclude_if=lambda on: not on)

    @field_validator("exclude")
    @classmethod
    def _one_sorted_set(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        """Lower case, without blanks or repeats, sorted: the same policy however it was written."""
        return tuple(sorted({name.strip().lower() for name in names if name.strip()}))

    @classmethod
    def of(cls, excluded: Sequence[str] | None, *, allow_own: bool) -> Self:
        """From command-line values: names given as ``a b`` or ``a,b`` (or both)."""
        names = tuple(part for value in excluded or () for part in value.split(","))
        return cls(exclude=names, allow_own=allow_own)

    def lets_any_check(self, vendors: Collection[str], kept_out: Collection[str]) -> bool:
        """Whether one of the evidence ``vendors`` may check an answer that ``kept_out`` are behind."""
        return self.allow_own or self.exclude_only_when_none_left or not set(vendors) <= set(kept_out)

    @property
    def is_default(self) -> bool:
        return not self.exclude and not self.allow_own and not self.exclude_only_when_none_left

    @property
    def version_suffix(self) -> str:
        """``+no-exa-parallel+own-evidence``: what the scorer adds to its version, empty for the default policy;
        ``+any-left`` when ``exclude_only_when_none_left`` is on."""
        left_out = f"+no-{'-'.join(self.exclude)}" if self.exclude else ""
        return (
            left_out + (ANY_LEFT if self.exclude_only_when_none_left else "") + (OWN_EVIDENCE if self.allow_own else "")
        )


DEFAULT_POLICY = EvidencePolicy()
"""The policy of a run that says nothing: a frozen value, so it is safe as a default argument."""
