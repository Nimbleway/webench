"""The data-driven router's name, data files, reasons and messages (:mod:`webrouter_data_driven`)."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal

DATA_DRIVEN_ROUTER_NAME = "data-driven"
"""The built-in router that ranks web methods and providers from bundled data, with no routing model call."""

DATA_DRIVEN_DATA_DIR = ("data",)
"""Where the data-driven router's release ships inside the package."""

DATA_DRIVEN_MANIFEST_FILE = "manifest.json"
"""The release's manifest: its version, its schema and each data file with its checksum."""

DATA_DRIVEN_SCHEMA = 1
"""The manifest schema this code reads. A release with another schema is refused, not half-read."""

DATA_DRIVEN_LAST_RESORT: Literal["search"] = "search"
"""The method ranked last when the table's row does not name it: the one every setup can run."""

DATA_DRIVEN_REASON = "data-driven {version}: {tool} for {features}"
"""The router's reason: its release, the method it ranked first, and the feature values that row was keyed on."""

DATA_DRIVEN_REASON_OVERALL = "data-driven {version}: {tool}, the most common method overall"
"""The reason when no feature narrowed the row: the request matched nothing the table saw often enough."""

DATA_DRIVEN_REASON_LAST_RESORT = (
    "data-driven {version}: search, which no training request with {features} ran, as the last resort"
)
"""The reason when every method of the row is held back: a browse not opted into, an extract with no URL."""

DATA_DRIVEN_REASON_BACKENDS = "{reason}; search backends {order}, by the {measured} measures"
"""The reason's tail when the router ranks search's backends from its provider table."""

DATA_DRIVEN_ORDERS = {
    "cheap": "cheapest first by benchmark prices",
    "fast": "fastest first",
    None: "by measured quality, the cheapest of the best first by benchmark prices",
}
"""How the search backends are ranked, by the preference: what :data:`DATA_DRIVEN_REASON_BACKENDS` says."""

DATA_DRIVEN_REASON_NO_BACKEND = "{reason}; {tool} has no backend here, so search runs"
"""The reason's middle when the row's first method cannot run and the call searches instead."""

DATA_DRIVEN_TIERED = ("search", "research", "extract", "browse")
"""The methods the method table measures per backend and tier."""

DATA_DRIVEN_MODE_TIERED = ("search", "browse")
"""The tiered methods whose tiers are vendor modes, run as candidates by backend and mode whatever a row's effort;
the rest run a backend at the row's ``effort``."""

DATA_DRIVEN_NEEDS_URL = ("extract", "browse")
"""The methods that need a URL to start from: when the call names none it may read,
:data:`DATA_DRIVEN_LAST_RESORT` runs instead, which the search-or-research model may then turn into research."""

DATA_DRIVEN_REASON_NO_URL = "{reason}; {tool} instead of {was}, since the call names no URL it may read"
"""The reason's tail when extract or browse had no URL to start from."""

DATA_DRIVEN_CI95 = 3.3
"""The half-width, in quality points, given a method-table row: the release delivers none for them, and the
provider table's search rows measured 3.0 to 3.6. A method table's rows are ranked best first, so it only shapes
``prefer``'s lines."""

DATA_DRIVEN_BIG_CALL_SHARE = 0.5
"""A research or browse call may cost at most this share of the budget left; a pricier one runs a cheaper method."""

DATA_DRIVEN_REASON_STAGE2 = "{reason}; {tool} by the search-or-research model"
"""The reason's tail when the search-or-research model changed the method the table ranked first."""

DATA_DRIVEN_REASON_BROWSE_RULE = "{reason}; browse, since it asks to find something by using the site"
"""The reason's tail when the browse rule turned the table's extract into browse."""

DATA_DRIVEN_REASON_BIG_CALL = "{reason}; {tool} instead of {was}, which would take over half the budget left"
"""The reason's tail when research or browse cost too much of the budget left."""

DATA_DRIVEN_REASON_TIERS = "{reason}; {tool} backends {order}, by the {measured} measures"
"""The reason's tail when the router ranks a measured method's backends and tiers from its method table."""

DATA_DRIVEN_MARGINS: Mapping[str | None, float] = MappingProxyType(
    {None: 2.0, "accurate": 0.0, "cheap": 5.0, "fast": 5.0}
)
"""By the preference: how many quality points below the best a tier may be and still count as its equal, for rows with
arrival times. A call that prefers ``accurate`` has none: it asked for the best."""

DATA_DRIVEN_ARRIVALS = 20
"""How many arrival times a row carries: the seconds by which each twentieth of its questions was answered."""

DATA_DRIVEN_IN_TIME_ORDERS: Mapping[str | None, str] = MappingProxyType(
    {
        None: "by the quality that arrives in time, the cheapest of the near-best first",
        "accurate": "by the quality that arrives in time, the best first",
        "cheap": "the cheapest near the best quality that arrives in time first",
        "fast": "the fastest near the best quality that arrives in time first",
    }
)
"""How tiers whose rows have arrival times are ranked, by the preference: what the reason says."""

DATA_DRIVEN_ORDER_BUDGET = "best measured quality that fits the budget left first"
"""How backends are ranked under a budget with no preference: what the reason says."""

ID_METHODS = ("search", "extract", "live_data", "answer", "research", "open_browser", "browse")
"""Every method name a candidate id may start with, as web-router names them."""

DATA_DRIVEN_SEARCH_ID = "search:"
"""What every provider-table row's candidate id starts with: the table measures search alone."""

MSG_DATA_DRIVEN_PROVIDERS = "the data-driven router's provider table is not usable: {why}."

MSG_DATA_DRIVEN_POINT = (
    "the row {row!r} needs a search candidate's id and four measures, each a finite number of 0 or more"
)
MSG_DATA_DRIVEN_POINT_ID = "it names {ids} more than once"
MSG_DATA_DRIVEN_METHOD_RUN = (
    "it measures {runs} in more than one row; each research or extract backend, mode and effort needs one,"
    " and each search or browse backend and mode, whatever its effort"
)
MSG_DATA_DRIVEN_PROVIDERS_READ = "it could not be read ({error})"

MSG_DATA_DRIVEN_METHOD_TABLE = "the data-driven router's method table is not usable: {why}."
MSG_DATA_DRIVEN_METHOD_ROW = (
    "the row {row!r} needs an arm, a method it measures, a provider, an effort or null, a mode or null, and "
    "quality, cost and latency, each a finite number of 0 or more; a browse row also needs cost_p90, its "
    "90th-percentile cost per run, at or above its cost, and no other row may have one"
)
MSG_DATA_DRIVEN_ARRIVALS = (
    "the row {arm!r} needs {count} arrivals_s in rising order, each a finite number of 0 or more, or null for the "
    "questions it never answered"
)
MSG_DATA_DRIVEN_SOME_ARRIVALS = (
    "only some of its {method} rows have arrivals_s; a method's rows all have them or none do"
)
MSG_DATA_DRIVEN_STAGE2 = "the data-driven router's search-or-research model is not usable: {why}."
MSG_DATA_DRIVEN_STAGE2_SHAPE = (
    "it needs features it can compute, an intercept, one-hot and term weights, and a threshold"
)

MSG_DATA_DRIVEN_BROWSE = "the data-driven router takes browse=True or browse=False; got {got!r}."

MSG_DATA_DRIVEN_SCHEMA = (
    "the data-driven router's manifest has schema {got!r}; this version of webrouter-data-driven reads schema {want}."
)

MSG_DATA_DRIVEN_TABLE = "the data-driven router's tool table is not usable: {why}."

MSG_DATA_DRIVEN_UNREADABLE = "its release files could not be read ({error}); router=None runs without it"
MSG_DATA_DRIVEN_ROW_TOTAL = "a row's total must equal the sum of its method counts"
MSG_DATA_DRIVEN_CHECKSUM = "its checksum does not match the manifest"
MSG_DATA_DRIVEN_MIN_COUNT = "min_count must be a positive integer"
MSG_DATA_DRIVEN_FEATURES = "it names features this version cannot compute"
MSG_DATA_DRIVEN_METHODS = "it names methods web-router does not route"
MSG_DATA_DRIVEN_TABLE_DEPTH = "it needs one table per key length"
MSG_DATA_DRIVEN_ROW_WIDTH = "a row needs one count per method and their total"
MSG_DATA_DRIVEN_ROOT = "it has no row for every request"
MSG_DATA_DRIVEN_SHAPE = "it is not an object of features, labels, min_count and a list of row tables"
MSG_DATA_DRIVEN_KEY_PARTS = "table 0 holds only the empty key; a key in table N joins N feature values with |"

MSG_OPTIMIZE_FOR = "optimize_for takes {known} or None; got {got!r}."
MSG_PREFER = "prefer takes {known} or None; got {got!r}."
