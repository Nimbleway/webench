"""The runner's own seams: where records go, and where saved search results come from. Tests inject fakes.

Everything else the runner handles is a real type from its owner: vendor configs and the answer writer (``config``),
vendor outputs and failures (``vendors``), tools (``tools``), the run folder (``store``); time is ``ports``'.
"""

from typing import Any, Protocol

from webench.models import Response
from webench.vendors.models import VendorOutput


class RawIndex(Protocol):
    """Saved search results in raw/, for vendor calls that failed only at the answer writer."""

    def saved(self, prompt_id: str, vendor_config_hash: str) -> VendorOutput | None: ...


class RecordSink(Protocol):
    """Where the runner writes: responses.jsonl and raw/<hash>.jsonl (under the run's lock)."""

    def append_response(self, response: Response) -> None: ...

    def append_raw(self, vendor_config_hash: str, response_id: str, payload: dict[str, Any]) -> None: ...
