"""webrouter-data-driven: web-router's ``data-driven`` router, shipped as a router plugin.

It ranks a request's web methods and their backends from shipped, versioned tables, with no model call and no key.
:mod:`.patterns` and :mod:`.features` read the request, :mod:`.table` holds the release's tool table,
:mod:`.providers` its measured search candidates, :mod:`.methods` every method's measured backends and tiers, and
:mod:`.lines` the order they are tried in. :mod:`.router` is what web-router builds for ``router="data-driven"``, by
the ``webrouter.routers`` entry point, and :mod:`.wire` the JSON it is spoken to in. Nothing here imports web-router.

A release is ``data/manifest.json`` and the files it names; ``make release`` writes one from a training run's output.
"""

from webrouter_data_driven.router import DataDrivenRouter

__all__ = ["DataDrivenRouter"]
