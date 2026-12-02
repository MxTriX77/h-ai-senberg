"""Web search behind one small interface: an adapter takes a query and a count and returns ranked results.

The adapter in use is named by web.provider and gets its own settings block, web.providers.<name>, which it checks
itself. Another provider is another adapter registered in ADAPTERS and a config block, with no change to the callers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx

from haisenberg.config import ConfigError


@dataclass(frozen=True)
class SearchResult:
    url: str
    title: str
    snippet: str


class SearchError(Exception):
    """The provider failed (no answer, an error status, an answer that cannot be read) or gave no result (its engines
    may be throttled); the message is the note. Such a search is not cached."""


class Adapter(Protocol):
    async def search(self, query: str, count: int) -> list[SearchResult]:
        """At most `count` results, best first. Raises SearchError, also when there is no result."""
        ...


# adapter name -> its factory: (its settings block, the HTTP client) -> Adapter; a bad block raises ConfigError
ADAPTERS: dict[str, Callable[[dict[str, Any], httpx.AsyncClient], Adapter]] = {}


def register(name: str) -> Callable:
    def add(factory: Callable) -> Callable:
        ADAPTERS[name] = factory
        return factory

    return add


def is_web_url(url: Any) -> bool:
    """An http or https URL."""
    try:
        return isinstance(url, str) and urlsplit(url).scheme.lower() in ("http", "https")
    except ValueError:
        return False


def _text(value: Any) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _engines(entries: Any) -> list[str]:
    """The engines a SearXNG answer reports as not responding (`unresponsive_engines`, undocumented: entries seen as
    [name, reason]; a bare name is taken too, anything else left out)."""
    out = []
    for e in entries if isinstance(entries, list) else []:
        if isinstance(e, str):
            out.append(e)
        elif isinstance(e, list) and e and isinstance(e[0], str):
            out.append(f"{e[0]} ({e[1]})" if len(e) > 1 and isinstance(e[1], str) and e[1] else e[0])
    return out


@register("searxng")
class SearxngAdapter:
    """A SearXNG instance's JSON search API: GET {url}/search with q, format=json and the configured params. The
    instance answers 403 unless its settings.yml lists json under search.formats. The answer's shape is not
    documented, so it is read defensively: `results` (else none), and of each entry its `url` (an entry without an
    http or https one is left out), `title` and `content` (missing: empty). An answer without a result is an error
    naming the engines it reports as not responding: a throttled instance answers that way."""

    def __init__(self, settings: dict[str, Any], client: httpx.AsyncClient):
        where = "web.providers.searxng"
        if unknown := sorted(set(settings) - {"url", "params"}):
            raise ConfigError(f"{where}: unknown keys {unknown}")
        url, params = settings.get("url"), settings.get("params") or {}
        if not is_web_url(url):
            raise ConfigError(f"{where}.url: {url!r} is not an http or https address of the instance")
        if not isinstance(params, dict):
            raise ConfigError(f"{where}.params: must be a mapping of query parameters")
        self.url, self.params, self.client = url.rstrip("/"), params, client

    async def search(self, query: str, count: int) -> list[SearchResult]:
        try:
            r = await self.client.get(f"{self.url}/search", params={**self.params, "q": query, "format": "json"})
        except httpx.HTTPError as e:
            raise SearchError(f"searxng: no answer ({type(e).__name__}: {e})") from e
        if r.status_code == 403:
            raise SearchError("searxng: HTTP 403; is json listed under search.formats in the instance's settings.yml?")
        if r.status_code != 200:
            raise SearchError(f"searxng: HTTP {r.status_code}")
        try:
            data = r.json()
        except ValueError:
            raise SearchError("searxng: the answer is not JSON") from None
        entries = data.get("results") if isinstance(data, dict) else None
        found = [
            SearchResult(e["url"], _text(e.get("title")), _text(e.get("content")))
            for e in (entries if isinstance(entries, list) else [])
            if isinstance(e, dict) and is_web_url(e.get("url"))
        ]
        if not found:
            silent = _engines(data.get("unresponsive_engines") if isinstance(data, dict) else None)
            raise SearchError("searxng: returned nothing" + (f"; engines not responding: {', '.join(silent)}"
                                                             if silent else ""))
        return found[:count]
