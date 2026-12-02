"""A fetched page as passages of the literature store's kind, marked as web sources, and the choice for a query.

An HTML page goes through the literature store's walker (haisenberg.l2.text), keeping only its `article` or `main`
element when it has one; a plain-text page is cut the same way without headings. The choice is the store's weak-hit
rule (tools.term_share against retrieval.min_term_share), best share first.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import httpx

from haisenberg.l1.store import Citation
from haisenberg.l2.store import PassageRecord
from haisenberg.l2.text import Block, blocks, chunks
from haisenberg.tools import term_share
from haisenberg.web.fetch import Page

SOURCE = "web"  # the citation's source of every web passage
ROOT_TAGS = ("article", "main")  # the page's own text, when it marks it


@dataclass
class WebPassageRecord(PassageRecord):
    """A passage of a web page. `web` marks it apart from every offline record; `collection` is the page's host,
    `domains` is empty (the web is not a subject), `score` the share of the query's words it shows, and the citation
    holds the page's URL, the passage's number in the page (from 1) and the fetch date (`version`)."""

    web: bool = True

    def label(self) -> str:
        where = f"{self.title} › {self.heading}" if self.heading else self.title
        return f"{where} ({self.citation.source}: {self.collection}, {self.citation.version})"


def page_passages(page: Page, title: str, limit: int) -> list[WebPassageRecord]:
    """The passages of a fetched page in page order, cut at `limit` characters as the literature store's are;
    `title` is the page's title (the search result's), its host if empty."""
    if page.content_type == "text/plain":
        parts = [Block((), " ".join(p.split())) for p in re.split(r"\n\s*\n", page.body) if p.strip()]
    else:
        parts = blocks(page.body, root_tags=ROOT_TAGS)
    url = page.final_url
    host = httpx.URL(url).host
    return [
        WebPassageRecord(
            title=title or host,
            heading=heading,
            path=url,
            text=text,
            score=0.0,
            domains=[],
            collection=host,
            citation=Citation(SOURCE, "", page.date, "", {"url": url, "passage": n}, url),
        )
        for n, (heading, text) in enumerate(chunks(parts, limit), 1)
    ]


def choose(query: str, found: list[WebPassageRecord], min_share: float, k: int) -> list[WebPassageRecord]:
    """Of the passages (`found` in page rank order), those showing at least `min_share` of the query's content
    words, best share first and in their order among equals; at most k."""
    scored = [replace(p, score=term_share(query, p.text)) for p in found]
    return sorted((p for p in scored if p.score >= min_share), key=lambda p: -p.score)[:k]
