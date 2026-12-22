"""The router's errors. web-router reports a factory's or a ``route()``'s failure by its exception type alone."""

from __future__ import annotations


class ReleaseError(ValueError):
    """The shipped release cannot be used: a file is missing, damaged, or of a schema this version cannot read."""


class RouterConfigError(ValueError):
    """The router was built with a setting it does not take, such as ``prefer="cheapest"``."""


class WireError(ValueError):
    """``route()`` got what is not a schema-1 router request."""
