"""Benchmark answer keys and dataset mirrors the verifier must not read.

People score answers to public benchmarks with this judge. A fact-check that reads the benchmark's own answer key
checks the answer against the key, not against the web. So search results on these locations are dropped, and page
reads of them are refused.

The list is short and partial on purpose: the official homes of common benchmarks and the dataset hubs that mirror
them. It does not catch reposts, forks, blog posts or papers quoting the answers.

A location is a host and a path prefix: a URL matches when its host is exactly that host (``www.`` aside) and its
path is the prefix or under it, compared case-insensitively, after backslashes are read as slashes and dot segments
(``/./``, ``/x/../``) resolved, as fetchers do. A look-alike host (``huggingface.co.example``) or a sibling path
(``/openai/simple-evals-fork``) does not match.

Not caught: other routes to the same files (``api.github.com/repos/...``, ``cdn.jsdelivr.net/gh/...``, archived copies
on ``web.archive.org``, ``m.kaggle.com``), and a provider-side redirect to a blocked page, which nothing re-checks.
"""

from __future__ import annotations

import posixpath
import re
from urllib.parse import unquote, urlsplit

BLOCKED: tuple[str, ...] = (
    # Hugging Face datasets: the pages, short links, API and the viewer's row server.
    "huggingface.co/datasets",
    "hf.co/datasets",
    "huggingface.co/api/datasets",
    "datasets-server.huggingface.co",
    # Mirrors of Hugging Face datasets.
    "hf-mirror.com/datasets",
    "modelscope.cn/datasets",
    # SimpleQA and BrowseComp: OpenAI's simple-evals repo and the CSV files it downloads.
    "github.com/openai/simple-evals",
    "raw.githubusercontent.com/openai/simple-evals",
    "openaipublic.blob.core.windows.net/simple-evals",
    # Humanity's Last Exam: its site and repo (the dataset is on Hugging Face).
    "lastexam.ai",
    "github.com/centerforaisafety/hle",
    "raw.githubusercontent.com/centerforaisafety/hle",
    # DeepSearchQA: its Kaggle dataset and leaderboard (and Hugging Face).
    "kaggle.com/datasets/deepmind/deepsearchqa",
    "kaggle.com/benchmarks/google/dsqa",
    # WideSearch: its repo and project site (and Hugging Face).
    "github.com/bytedance-seed/widesearch",
    "raw.githubusercontent.com/bytedance-seed/widesearch",
    "widesearch-seed.github.io",
)

SEARCH_WITHHELD = "{count} result(s) withheld: benchmark answer keys and dataset pages are not used as evidence."
_WITHHELD = re.compile(re.escape(SEARCH_WITHHELD).replace(re.escape("{count}"), r"(\d+)"))
PAGE_WITHHELD = (
    "Page withheld: {url} is a benchmark answer key or dataset page, which is not used as evidence. "
    "The page may well exist and support the claim; this says nothing either way. Check the claim with other sources."
)


def _location(url: str) -> tuple[str, str]:
    """``url``'s host (lowercase, no ``www.``, port or trailing dot) and path (decoded, lowercase, single slashes,
    no trailing slash, dot segments resolved). A URL with no scheme is read as ``https``; ``\\`` is read as ``/``."""
    text = str(url or "").strip().replace("\\", "/")
    if not re.match(r"[a-z][a-z0-9+.-]*://", text, re.IGNORECASE):
        text = "https://" + text.lstrip("/")
    try:
        parts = urlsplit(text)
        host = (parts.hostname or "").rstrip(".").removeprefix("www.")
    except ValueError:
        return "", ""
    # normpath keeps a leading "//" as is: the lstrip makes it one slash.
    path = "/" + posixpath.normpath("/" + unquote(parts.path).lower()).lstrip("/")
    return host, path.rstrip("/")


_ENTRIES = [_location(entry) for entry in BLOCKED]


def is_blocked(url: str) -> bool:
    """Whether ``url`` is on the blocklist (``BLOCKED``): its host is an entry's host and its path the entry's path
    or under it."""
    host, path = _location(url)
    return bool(host) and any(host == h and (path == p or path.startswith(p + "/")) for h, p in _ENTRIES)


def withheld(search_result: str) -> int:
    """How many results a search says it withheld: the count in its last line (``SEARCH_WITHHELD``), else 0."""
    match = _WITHHELD.fullmatch(search_result.rsplit("\n", 1)[-1])
    return int(match.group(1)) if match else 0
