"""What every model client shares: its error classes, the statuses they are classified by, and what ``calls.converse``
asks a client (``ModelClient``)."""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Self

from pydantic import Field

from web_evals.clients.models import catalog
from web_evals.clients.models.catalog import ThinkingControl
from web_evals.clients.models.payloads import ConverseReply, ConverseUsage
from web_evals.errors import ErrorType
from web_evals.strict import Strict

# How long a streamed model reply may go quiet between chunks, for every client.
CHUNK_TIMEOUT_S = 600.0


class ProviderCallError(RuntimeError):
    """A failed client call; ``error_type`` is ``provider_transient``, ``provider_rejected`` (this request only) or
    ``provider_fatal``, ``timed_out`` marks the host's own timeout, ``retry_after`` the seconds its
    ``Retry-After`` asked to wait, and ``usage`` the tokens a reply the call couldn't use was still billed for."""

    def __init__(
        self,
        message: str,
        *,
        error_type: ErrorType,
        timed_out: bool = False,
        retry_after: float | None = None,
        usage: ConverseUsage | None = None,
    ) -> None:
        super().__init__(message)
        self.error_type = ErrorType(error_type)
        self.timed_out = timed_out
        self.retry_after = retry_after
        self.usage = usage


class ModelUnavailableError(RuntimeError):
    """A model client can't be set up (a key, credentials or model access missing): fix it before re-running."""


class CallSettings(Strict):
    """What every call of a client sends beyond the judge version, as results record it (``types.Settings`` adds the
    run's own). A client sets only its own: Valar its host and windows, LiteLLM its host, thinking and routing,
    Bedrock its endpoint."""

    api_base: str | None = Field(default=None, description="The OpenAI-compatible host (JUDGE_API_BASE), if any.")
    thinking: dict[str, str] = Field(
        default_factory=dict,
        description="Thinking settings of the environment (reasoning_effort, max_thinking_tokens), sent to a "
        "LiteLLM model the version's thinking settings (budget or effort) are not sent to; empty: the provider's "
        "default.",
    )
    hosts: dict[str, str] = Field(
        default_factory=dict,
        description="The host each outside service was called on: 'valar' or 'bedrock' for such a model, and the "
        "page reads of the evidence provider ('nimble', 'exa', 'parallel'; on a judge's own settings, every provider "
        "it may pick). "
        "Searches go through WebRouter: to the same host when its base-URL variable is set, else the provider's own.",
    )
    window: str | None = Field(
        default=None,
        description="The completion window, for a model that has one (Valar's, WEB_EVALS_VALAR_WINDOW).",
    )
    fallback_window: str | None = Field(
        default=None,
        description="The window a call that timed out is retried on (Valar's: asap). Which calls were shows in "
        "usage, as <model>@<window>.",
    )
    routing: dict[str, Any] = Field(
        default_factory=dict,
        description="Provider routing sent with every call (WEB_EVALS_OPENROUTER_PROVIDERS for an openrouter/ "
        "model: the upstream providers in order, no fallback); empty: the host picks.",
    )


class ModelClient(ABC):
    """A model host's client: ``converse`` takes one Bedrock Converse request and returns its Converse response, one
    attempt per call (``calls.converse`` owns retries and sizing). A client whose models LiteLLM's model list holds
    names them there (``catalog_name``), for their output limit, prompt caching and price."""

    # The prefix of the model ids this client serves (``valar:<model>``); ``refs`` picks the client by it.
    provider: ClassVar[str]

    def __init__(self, call_settings: CallSettings | None = None) -> None:
        # What every call sends beyond the judge version_file: read from the environment once, when the client is made.
        self.call_settings = self.read_call_settings() if call_settings is None else call_settings
        # Models whose host refused a cache point, or a reply schema: their later calls on this client go without.
        self.refused_cache_points: set[str] = set()
        self.refused_reply_schema: set[str] = set()

    @classmethod
    def host_model(cls, model_id: str) -> str:
        """``model_id`` as its host names the model: without this client's ``provider:`` prefix."""
        return model_id.removeprefix(f"{cls.provider}:")

    @classmethod
    @abstractmethod
    def create(cls, model_id: str, *, api_key: str | None = None, call_settings: CallSettings | None = None) -> Self:
        """The client for ``model_id``, sending ``call_settings`` (``read_call_settings`` by default), without a
        call. ``api_key`` is the host's key for a client that takes one (Valar's, else its environment variable); the
        others read theirs from the environment.

        Raises:
            ModelUnavailableError: the host isn't set up here (a key, its settings, AWS region or credentials).
        """

    @abstractmethod
    def converse(self, request: dict[str, Any], *, after_timeout: bool = False) -> ConverseReply:
        """One Converse ``request`` (``converse``'s keyword arguments); raises a ``ProviderCallError`` subclass.
        ``after_timeout`` marks a retry of a call that hit the host's own timeout (``timed_out``), which a host may send
        another way (Valar: on its realtime window)."""

    def usage_id(self, model_id: str, *, after_timeout: bool = False) -> str:
        """The id the usage of ``model_id``'s calls (``after_timeout``: their retries after the host's timeout) is
        recorded under: the model id itself."""
        return model_id

    def takes_cache_points(self, model_id: str) -> bool:
        """Whether a call to ``model_id`` may carry prompt-cache points (``shapes.with_cache_points``): a model in
        LiteLLM's list only if the list says it caches (one that can't rejects a cache point); a host outside the list
        (Valar) takes them."""
        name = self.catalog_name(model_id)
        return name is None or catalog.reads_cache_marks(name)

    def takes_reply_schema(self, model_id: str) -> bool:
        """Whether a call to ``model_id`` may carry a reply schema (a Converse ``outputConfig``)."""
        return True

    @classmethod
    def thinking_control(cls, model_id: str) -> ThinkingControl | None:
        """Which of the version's thinking settings a call to ``model_id`` is sent, read from its id alone: ``effort``
        (``shapes.effort_fields``: Claude 4.6 and newer), ``budget`` (``shapes.thinking_fields``: older Claude, a
        model LiteLLM's list says takes one, any model of a host outside the list such as Valar's), or None (neither:
        the provider's default)."""
        if catalog.is_claude(model_id):
            return catalog.claude_thinking_control(model_id)
        name = cls.catalog_name(model_id)
        return "budget" if name is None else catalog.thinking_control(name)

    @classmethod
    def catalog_name(cls, model_id: str) -> str | None:
        """``model_id``'s name in LiteLLM's model list (``catalog``), which sizes its requests (no more ``max_tokens``
        than its output limit: above it the host refuses the call), says whether it caches prompts and prices its
        usage. None for a host the list doesn't hold: requests go uncapped, and usage is priced from a prices file or
        the judge's own list prices (``harness/list_prices.json``), else not at all."""
        return None

    @classmethod
    def key_label(cls, model_id: str) -> str:
        """Where this client's key for ``model_id`` comes from, as a name, never a value (``web-evals check``)."""
        return ""

    @classmethod
    def read_call_settings(cls) -> CallSettings:
        """What every call of this client sends beyond the judge version_file, as results record it. Read from the
        environment, so no key is needed; a client reads them once and sends every call with them
        (``call_settings``)."""
        return CallSettings()
