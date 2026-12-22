import socket

import pytest


def test_tests_cannot_reach_the_network() -> None:
    with pytest.raises(RuntimeError, match="network"):
        socket.create_connection(("example.com", 443), timeout=1)
    with pytest.raises(RuntimeError, match="network"):
        socket.create_connection(("93.184.215.14", 443), timeout=1)


def test_live_tests_are_opt_in(pytestconfig: pytest.Config) -> None:
    """Tests marked ``live`` (the only ones the guard lets through) are deselected unless ``-m live`` asks for them."""
    assert "not live" in " ".join(pytestconfig.getini("addopts"))
    assert any(line.startswith("live:") for line in pytestconfig.getini("markers"))
