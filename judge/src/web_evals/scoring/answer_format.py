"""The answer as the judge reads it: its text, then its numbered sources, cut to the version's length."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from web_evals.scoring.judge_version import JudgeVersion
    from web_evals.types import Citation


def format_answer_for_judge(answer: str, citations: Sequence[Citation] = (), *, version_file: JudgeVersion) -> str:
    """The answer and its sources, numbered from 1, as the judge version ``version_file`` formats them
    (``answer_format: {max_chars, compact_citations}``). ``compact_citations`` renders each source as
    ``[index] title — url``.
    """
    max_chars = version_file.answer_format.max_chars
    compact = version_file.answer_format.compact_citations
    body = answer
    lines = [_citation_line(n, c, compact=compact) for n, c in enumerate(citations, start=1)]
    sources = _sources(lines)
    original = len(body) + len(sources)
    if original > max_chars:
        # The answer is cut first: the judge must still see what it cites. The sources are cut too only when they
        # would take more than what the answer leaves and more than half the limit, so the answer keeps its share.
        room = max(max_chars - len(body), max_chars // 2)
        if len(sources) > room:
            sources = _sources(lines, room)
        if len(body) + len(sources) > max_chars:
            body = body[: max(0, max_chars - len(sources))] + f"\n…[truncated for judge; original_chars={original}]"
    return body + sources


def _sources(lines: Sequence[str], room: int | None = None) -> str:
    """The "Sources:" block of ``lines``; with ``room``, only the first lines that fit in it, and how many were cut."""
    if not lines:
        return ""
    head = "\n\nSources:\n"
    if room is None:
        return head + "\n".join(lines)
    note = f"\n…[{len(lines)} more sources cut for judge]"  # its longest: counted in, so the cut block fits ``room``
    kept, used = [], len(head) + len(note)
    for line in lines:
        if used + len(line) + 1 > room:
            break
        kept.append(line)
        used += len(line) + 1
    return head + "\n".join(kept) + f"\n…[{len(lines) - len(kept)} more sources cut for judge]"


def _citation_line(index: int, citation: Citation, *, compact: bool) -> str:
    url, title = citation.url, citation.title
    if compact and url:
        return f"[{index}] {title} — {url}" if title else f"[{index}] {url}"
    # Frozen: the line a version's prompts were sent with, once printed as a dict's repr; keep it character for
    # character.
    return f"- {{'index': {index}, 'title': {title!r}, 'url': {url!r}}}"
