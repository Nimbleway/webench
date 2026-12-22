"""A command that needs keys says, before it starts, every key that is missing, and never a key's value."""

import pytest

from webench.errors import MissingKeys
from webench.vendors.keys import VENDOR_KEYS, require_keys


def test_set_keys_pass() -> None:
    require_keys(("ANTHROPIC_API_KEY", "VALAR_API_KEY"), {"ANTHROPIC_API_KEY": "a-key", "VALAR_API_KEY": "v-key"})


def test_a_missing_key_fails_naming_every_missing_name() -> None:
    with pytest.raises(MissingKeys) as error:
        require_keys(("ANTHROPIC_API_KEY", "VALAR_API_KEY", "EXA_API_KEY"), {"VALAR_API_KEY": "v-key"})
    assert error.value.names == ("ANTHROPIC_API_KEY", "EXA_API_KEY")
    assert "ANTHROPIC_API_KEY" in str(error.value) and "EXA_API_KEY" in str(error.value)


def test_a_blank_key_counts_as_missing() -> None:
    with pytest.raises(MissingKeys, match="VALAR_API_KEY"):
        require_keys(("VALAR_API_KEY",), {"VALAR_API_KEY": "  "})


def test_a_key_value_never_appears_in_the_error() -> None:
    with pytest.raises(MissingKeys) as error:
        require_keys(("A_API_KEY", "B_API_KEY"), {"A_API_KEY": "sk-very-secret-value"})
    assert "sk-very-secret-value" not in str(error.value)


def test_any_one_group_of_a_vendor_set_is_enough() -> None:
    require_keys((VENDOR_KEYS["brave"],), {"BRAVE_API_KEY": "b-key"})


def test_a_vendor_with_no_group_set_is_named_with_every_alternative() -> None:
    with pytest.raises(MissingKeys) as error:
        require_keys(("VALAR_API_KEY", VENDOR_KEYS["brave"]), {"VALAR_API_KEY": "v-key"})
    assert error.value.names == ("BRAVE_SEARCH_API_KEY or BRAVE_API_KEY",)


def test_a_group_counts_only_when_every_name_in_it_is_set() -> None:
    with pytest.raises(MissingKeys, match="A_USER and A_PASS"):
        require_keys(((("A_USER", "A_PASS"),),), {"A_USER": "user"})
