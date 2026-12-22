"""A judge's model clients (one per model, made once and shared by every thread) and what each one's calls send
(its ``CallSettings``), read once per judge so its calls and its results' settings can't disagree."""

import threading
from collections.abc import Iterable, Mapping
from typing import Any

from web_evals.clients.models.base import CallSettings, ModelClient, ModelUnavailableError
from web_evals.clients.models.refs import client_class, client_for_model
from web_evals.errors import JudgeNotConfigured


class JudgeClients:
    """The clients of a judge's models. ``api_keys`` are the keys passed in, by the provider whose client takes them
    (every other client reads its environment); ``replayed`` call settings replace the environment's, field by field
    (``model_fields_set``), on a client that sends that field."""

    def __init__(self, api_keys: Mapping[str, str | None], replayed: CallSettings | None = None) -> None:
        self._api_keys = dict(api_keys)
        self._replayed = replayed
        self._clients: dict[str, ModelClient] = {}
        self._sent: dict[str, CallSettings] = {}
        self._lock = threading.Lock()  # so threads scoring at once share one client per model

    def client(self, model: str) -> ModelClient:
        """The client of ``model``, made on first use.

        Raises:
            JudgeNotConfigured: its provider isn't set up (a key, the Valar settings, AWS).
        """
        with self._lock:
            if model not in self._clients:
                try:
                    self._clients[model] = client_for_model(
                        model, api_key=self._api_keys.get(client_class(model).provider), call_settings=self.sent(model)
                    )
                except ModelUnavailableError as exc:  # a setting every call would fail on: not one answer's failure
                    raise JudgeNotConfigured(str(exc)) from exc
            return self._clients[model]

    def sent(self, model: str) -> CallSettings:
        """What every call of ``model`` sends beyond the version (its client's ``call_settings``)."""
        if model not in self._sent:
            sent = client_class(model).read_call_settings()
            if self._replayed is not None:
                given = self._replayed.model_fields_set & sent.model_fields_set
                sent = sent.model_copy(update={name: getattr(self._replayed, name) for name in given})
            self._sent[model] = sent
        return self._sent[model]

    def sent_by(self, models: Iterable[str]) -> CallSettings:
        """What the calls of ``models`` send, laid over one another (each client sets only its own fields)."""
        merged: dict[str, Any] = {}
        hosts: dict[str, str] = {}
        for model in models:
            sent = self.sent(model)
            hosts.update(sent.hosts)
            merged.update(sent.model_dump(exclude={"hosts"}, exclude_unset=True))
        return CallSettings(**merged, hosts=hosts)
