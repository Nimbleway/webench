"""The run folder as the runner's ``RecordSink`` and ``RawIndex``: responses.jsonl and raw/<hash>.jsonl.

The caller holds the lock on responses.jsonl for the whole run, so these only append.
"""

from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from webench.errors import CorruptRecord
from webench.field_errors import invalid_fields
from webench.models import Record, Response
from webench.rules import Key
from webench.store.files import append_jsonl, read_jsonl
from webench.store.folder import RunFolder
from webench.vendors.models import VendorOutput


class RawLine(Record):
    """One line of raw/<hash>.jsonl: a response's whole vendor output, so a resume can rebuild it."""

    response_id: str
    payload: dict[str, Any]


class FolderSink:
    def __init__(self, folder: RunFolder) -> None:
        self.folder = folder

    def append_response(self, response: Response) -> None:
        append_jsonl(self.folder.responses, response)

    def append_raw(self, vendor_config_hash: str, response_id: str, payload: dict[str, Any]) -> None:
        path = self.folder.raw(vendor_config_hash)
        path.parent.mkdir(parents=True, exist_ok=True)
        append_jsonl(path, RawLine(response_id=response_id, payload=payload))


class FolderRawIndex:
    """The saved vendor output of each final response, read from raw/ once per vendor config."""

    def __init__(self, folder: RunFolder, finals: Mapping[Key, Response]) -> None:
        self.folder = folder
        self.finals = finals
        self._payloads: dict[str, dict[str, dict[str, Any]]] = {}

    def _by_response_id(self, vendor_config_hash: str) -> dict[str, dict[str, Any]]:
        if vendor_config_hash not in self._payloads:
            lines = read_jsonl(self.folder.raw(vendor_config_hash), RawLine)
            self._payloads[vendor_config_hash] = {line.response_id: line.payload for line in lines}
        return self._payloads[vendor_config_hash]

    def saved(self, prompt_id: str, vendor_config_hash: str) -> VendorOutput | None:
        final = self.finals.get((prompt_id, vendor_config_hash))
        if final is None:
            return None
        payload = self._by_response_id(vendor_config_hash).get(final.response_id)
        if payload is None:
            return None
        try:
            return VendorOutput.model_validate(payload)
        except ValidationError as error:
            where = f"{self.folder.raw(vendor_config_hash)}, the output of {final.response_id}"
            raise CorruptRecord(f"{where}: not a valid VendorOutput: {invalid_fields(error)}") from None
