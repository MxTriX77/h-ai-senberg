"""A fetched page as passages of the literature store's kind, marked as web sources, and the choice for a query.

An HTML page goes through the literature store's walker (haisenberg.l2.text), keeping only its first `article` or
`main` element when it has one that holds ROOT_SHARE of the page's text; a plain-text page is cut the same way without
headings. Every passage's text, title and headings get web.replace (`replacements`) as it is made, so that no reader
sees a page's control markup. The choice is the store's weak-hit rule (tools.term_share against
retrieval.min_term_share, on a passage's title, headings and text as the store reads a hit's label and text), best
share first.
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
# The first such element is kept only when it holds this share of the page's text (characters of the walker's blocks);
# else the whole page is: a teaser `article` in a side column must not hide the page's `main`.
ROOT_SHARE = 1 / 3


@dataclass
class WebPassageRecord(PassageRecord):
    """A passage of a web page. `web` marks it apart from every offline record; `collection` is the page's host,
    `domains` is empty (the web is not a subject), `score` the share of the query's words it shows, and the citation
    holds the page's URL, the passage's number in the page (from 1) and the fetch date (`version`)."""

    web: bool = True

    def label(self) -> str:
        where = f"{self.title} › {self.heading}" if self.heading else self.title
        return f"{where} ({self.citation.source}: {self.collection}, {self.citation.version})"


def page_passages(page: Page, title: str, limit: int,
                  replacements: dict[str, str] | None = None) -> list[WebPassageRecord]:
    """The passages of a fetched page in page order, cut at `limit` characters as the literature store's are;
    `title` is the page's title (the search result's), its host if empty. Each of `replacements` (text -> its
    replacement, web.replace) is made in every passage's text, title and headings."""
    if page.content_type == "text/plain":
        parts = [Block((), " ".join(p.split())) for p in re.split(r"\n\s*\n", page.body) if p.strip()]
    else:
        parts = _html_blocks(page.body)
    url = page.final_url
    host = httpx.URL(url).host
    clean = _replacer(replacements or {})
    return [
        WebPassageRecord(
            title=clean(title or host),
            heading=clean(heading),
            path=url,
            text=clean(text),
            score=0.0,
            domains=[],
            collection=host,
            citation=Citation(SOURCE, "", page.date, "", {"url": url, "passage": n}, url),
        )
        for n, (heading, text) in enumerate(chunks(parts, limit), 1)
    ]


def _replacer(replacements: dict[str, str]):
    """A function that makes every replacement in a text, in one pass (a replacement is never replaced again)."""
    if not replacements:
        return lambda text: text
    found = re.compile("|".join(re.escape(old) for old in sorted(replacements, key=len, reverse=True)))
    return lambda text: found.sub(lambda m: replacements[m.group()], text)


def _html_blocks(html: str) -> list[Block]:
    """The blocks of the page's first `article` or `main` element if it holds ROOT_SHARE of the page's text, else
    those of the whole page."""
    whole, rooted = blocks(html), blocks(html, root_tags=ROOT_TAGS)
    in_whole, in_root = (sum(len(b.text) for b in found) for found in (whole, rooted))
    return rooted if in_root >= ROOT_SHARE * in_whole else whole


def choose(query: str, found: list[WebPassageRecord], min_share: float, k: int) -> list[WebPassageRecord]:
    """Of the passages (`found` in page rank order), those showing at least `min_share` of the query's content
    words in their title, headings and text together, best share first and in their order among equals; at most k."""
    scored = [replace(p, score=term_share(query, f"{p.title} {p.heading} {p.text}")) for p in found]
    return sorted((p for p in scored if p.score >= min_share), key=lambda p: -p.score)[:k]
