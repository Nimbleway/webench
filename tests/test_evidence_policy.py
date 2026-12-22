"""The evidence policy: who may fact-check an answer, as one value that names its verdicts."""

import pytest
from pydantic import ValidationError

from webench.scoring.policy import EvidencePolicy


@pytest.mark.parametrize(
    ("policy", "exclude", "suffix"),
    [
        (EvidencePolicy(), (), ""),
        (EvidencePolicy(exclude=("Parallel", "exa", "EXA", " ", "")), ("exa", "parallel"), "+no-exa-parallel"),
        (EvidencePolicy(allow_own=True), (), "+own-evidence"),
        (
            EvidencePolicy.of(["exa,nimble", "parallel"], allow_own=True),
            ("exa", "nimble", "parallel"),
            "+no-exa-nimble-parallel+own-evidence",
        ),
        (EvidencePolicy(exclude=("nimble",), exclude_only_when_none_left=True), ("nimble",), "+no-nimble+any-left"),
        (EvidencePolicy(exclude_only_when_none_left=True), (), "+any-left"),
    ],
)
def test_a_policy_is_one_sorted_set_of_providers_and_names_its_verdicts(
    policy: EvidencePolicy, exclude: tuple[str, ...], suffix: str
) -> None:
    """Given in any order, case or repeat, it is the same policy, so its verdicts go to the same file."""
    assert (policy.exclude, policy.version_suffix, policy.is_default) == (exclude, suffix, not suffix)


def test_a_policy_is_a_frozen_strict_record() -> None:
    with pytest.raises(ValidationError):
        EvidencePolicy().allow_own = True  # type: ignore[misc]
    with pytest.raises(ValidationError):
        EvidencePolicy.model_validate({"exclude": [], "surprise": 1})
