"""WebEvidence: one awaited search gives passages of web pages, through the configured provider, the page fetch and
the cache. Answers call it through haisenberg.tools.Knowledge.run_web, on the web route only."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import httpx

from haisenberg.config import Config, ConfigError
from haisenberg.web.cache import WebCache
from haisenberg.web.fetch import Page, Resolver, fetch, http_client, system_resolver
from haisenberg.web.passages import WebPassageRecord, choose, page_passages
from haisenberg.web.search import ADAPTERS, SearchError, SearchResult


@dataclass
class WebResult:
    passages: list[WebPassageRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # pages skipped and why, cache misses, a provider failure
    misses: int = 0  # searches and pages the cache did not hold in replay mode

    def to_dict(self) -> dict:
        passages = [{"label": p.label(), **p.to_dict()} for p in self.passages]
        return {"passages": passages, "notes": self.notes, "misses": self.misses}


class WebEvidence:
    """Built from the config. In `live` mode a search or page is read from the cache, else fetched and stored. In
    `replay` mode it has no HTTP client and no adapter, so no code path reaches the network: what the cache does not
    hold is a miss. `transport` and `resolve` replace the network in tests."""

    def __init__(self, cfg: Config, transport: httpx.AsyncBaseTransport | None = None,
                 resolve: Resolver = system_resolver):
        self.web, self.min_share = cfg.web, cfg.retrieval.min_term_share
        self.cache = WebCache(self.web.cache_dir)
        self.settings = self.web.providers[self.web.provider]
        self.params = self.settings.get("params") or {}  # part of a search's cache key
        factory = ADAPTERS.get(self.web.provider)
        if factory is None:
            raise ConfigError(f"web.provider: no search adapter named {self.web.provider!r} ({sorted(ADAPTERS)})")
        self.resolve = resolve
        self.client: httpx.AsyncClient | None = None
        self.adapter = None
        if self.web.mode == "live":
            self.client = http_client(self.web, transport)
            self.adapter = factory(self.settings, self.client)

    async def aclose(self) -> None:
        if self.client is not None:
            await self.client.aclose()

    async def search(self, query: str, k: int | None = None) -> WebResult:
        """At most k (else web.passages) passages for the query, with the notes; never raises for the network."""
        query = " ".join(query.split())  # two spellings of a question are two searches; spacing is not one
        out = WebResult()
        key = (self.web.provider, query, self.params, self.web.results)
        results = self.cache.search(*key)
        if results is None:
            if self.adapter is None:
                out.misses += 1
                out.notes.append(f"not cached: the search {query!r}")
                return out
            try:
                results = await self.adapter.search(query, self.web.results)
            except SearchError as e:  # the instance's state, not the web's: not cached
                out.notes.append(str(e))
                return out
            if not results:  # an adapter that returns no result instead of raising: not cached either
                out.notes.append(f"{self.web.provider}: returned nothing")
                return out
            self.cache.put_search(*key, results)
        firsts: dict[str, SearchResult] = {}
        for r in results:
            firsts.setdefault(r.url, r)  # a URL given twice counts once, at its first rank
        found = [p for result, page in await self._pages(list(firsts.values()), out)
                 for p in page_passages(page, result.title, self.web.passage_chars, self.web.replace)]
        out.passages = choose(query, found, self.min_share, k or self.web.passages)
        return out

    async def _pages(self, results: list[SearchResult], out: WebResult) -> list[tuple[SearchResult, Page]]:
        """The fetched pages of the results in rank order, up to web.pages: a page that cannot be had is skipped (a
        note) and the next result taken in its place. The pages of a round are fetched together."""
        got: list[tuple[SearchResult, Page]] = []
        rest = list(results)
        while rest and len(got) < self.web.pages:
            batch, rest = rest[: self.web.pages - len(got)], rest[self.web.pages - len(got) :]
            pages = await asyncio.gather(*(self._page(r.url, out) for r in batch))
            for result, page in zip(batch, pages):
                if page is not None and page.ok:
                    got.append((result, page))
                elif page is not None:
                    out.notes.append(f"skipped {result.url}: {page.reason}")
        return got

    async def _page(self, url: str, out: WebResult) -> Page | None:
        """The page from the cache, else fetched and stored (live); None for a miss (replay)."""
        page = self.cache.page(url)
        if page is None and self.client is None:
            out.misses += 1
            out.notes.append(f"not cached: {url}")
        elif page is None:
            page = await fetch(self.client, url, self.web, self.resolve)
            self.cache.put_page(page)
        return page
