"""One fact-check's pages, for a judge version that reads whole pages (``budgets.whole_page_chars``): the provider is
asked for each page once, and ``Pages.show`` gives its first part and says how much there is."""

from __future__ import annotations

import threading
from concurrent.futures import Future

from web_evals.clients.evidence.providers import PAGE_WITHOUT_TEXT
from web_evals.errors import result_error
from web_evals.scoring.evidence.evidence_report import PageRead
from web_evals.types import EvidenceTools

_OPENED_WITHOUT_TEXT = "{url} opened, but no text could be read from it. That says nothing about what the page states."


def _page_of(url: str) -> str:
    """``url`` without its fragment, which names a place in the page, unless it is a route (``#/reports``,
    ``#!/reports``): a single-page app shows another page for each."""
    page, _, fragment = url.partition("#")
    return url if fragment.startswith(("/", "!")) else page


class Pages:
    """The pages of one fact-check, read with ``tools``. Safe to call from several threads: calls for one page wait for
    its one read, and different pages are read at the same time. URLs of one page (``_page_of``) are
    read by the first of them asked for, as given."""

    def __init__(self, tools: EvidenceTools, *, shown_chars: int, whole_chars: int) -> None:
        self._tools = tools
        self._shown_chars = shown_chars
        self._whole_chars = whole_chars
        self._texts: dict[str, Future[str]] = {}
        self._lock = threading.Lock()
        self.reads: list[PageRead] = []  # every read, in the order they ended

    def show(self, url: str) -> str:
        """The first part of the page at ``url``, and how much of the page that is. Raises what its read raises."""
        text = self._text(url)
        if not text:
            return _OPENED_WITHOUT_TEXT.format(url=url)
        if len(text) <= self._shown_chars:
            return f"{text}\n\n[End of the page: all of it is shown.]"
        shown = text[: self._shown_chars]
        return f"{shown}\n\n[Only the first {self._shown_chars:,} of {self._length(text)} are shown.]"

    def _length(self, text: str) -> str:
        """The length of a page as the verifier is told it. One as long as a page is read may go on."""
        beyond = ", and the page goes on beyond them" if len(text) >= self._whole_chars else ""
        return f"{len(text):,} characters{beyond}"

    def _text(self, url: str) -> str:
        """The page's text, empty when it has none. A read that failed is not kept, so the next call reads again."""
        page = _page_of(url)
        own: Future[str] = Future()
        with self._lock:
            read = self._texts.setdefault(page, own)
        if read is not own:
            return read.result()
        try:
            own.set_result(self._read(url))
        except BaseException as exc:  # whatever ended the read, the calls waiting for it must end too
            error = result_error(f"{type(exc).__name__}: {exc}")
            self.reads.append(PageRead(url=url, status="not_opened", error=error))
            with self._lock:
                del self._texts[page]
            own.set_exception(exc)
        return own.result()

    def _read(self, url: str) -> str:
        text = self._tools.fetch(url, page_chars=self._whole_chars)
        if text.strip() in ("", PAGE_WITHOUT_TEXT.format(url=url)):
            self.reads.append(PageRead(url=url, status="empty"))
            return ""
        self.reads.append(PageRead(url=url, status="read", chars=len(text), whole=len(text) < self._whole_chars))
        return text
