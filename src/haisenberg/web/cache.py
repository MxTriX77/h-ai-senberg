"""The web cache on disk (web.cache_dir): searches by provider, query, parameters and the number of results asked,
pages by URL, each with its date. A page that could not be fetched is kept with its reason, so a replay skips it too.
An entry that cannot be read (cut short, of another shape, a fetched page whose final URL is not a web address)
counts as absent. Nothing expires (evals need stable pages); the folder can be deleted at any time.

    searches/<sha256 of provider, query, params, count>.json  provider, query, params, count, date, results
    pages/<sha256 of the url>.json  url, final url, date, status, content type, body or reason
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import httpx

from haisenberg.web.fetch import Page, today
from haisenberg.web.search import SearchResult, is_web_url


class WebCache:
    def __init__(self, root: Path | str):
        self.root = Path(root)

    def search(self, provider: str, query: str, params: dict[str, Any], count: int) -> list[SearchResult] | None:
        """The stored results of this search; None if none can be read."""
        path = self._search_path(provider, query, params, count)
        return _read(path, lambda data: [_typed(SearchResult, r) for r in data["results"]])

    def put_search(self, provider: str, query: str, params: dict[str, Any], count: int,
                   results: list[SearchResult]) -> None:
        data = {"provider": provider, "query": query, "params": params, "count": count, "date": today(),
                "results": [asdict(r) for r in results]}
        _write(self._search_path(provider, query, params, count), data)

    def page(self, url: str) -> Page | None:
        """The stored fetch of this URL (fetched or not); None if none can be read."""
        return _read(self._page_path(url), _page)

    def put_page(self, page: Page) -> None:
        _write(self._page_path(page.url), asdict(page))

    def _search_path(self, provider: str, query: str, params: dict[str, Any], count: int) -> Path:
        key = json.dumps([provider, query, params, count], ensure_ascii=False, sort_keys=True)
        return self.root / "searches" / f"{_sha256(key)}.json"

    def _page_path(self, url: str) -> Path:
        return self.root / "pages" / f"{_sha256(url)}.json"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _typed(cls: type, data: dict) -> Any:
    """cls(**data) when every field holds a value of its annotated type (str or int); else TypeError."""
    obj = cls(**data)
    if not all(isinstance(getattr(obj, f.name), {"str": str, "int": int}[f.type]) for f in fields(cls)):
        raise TypeError(f"a stored {cls.__name__} of another shape")
    return obj


def _page(data: dict) -> Page:
    """A stored Page; a fetched one (no reason) needs a final URL that reads as a web address with a host, else
    TypeError (its passages could not be made)."""
    page = _typed(Page, data)
    if page.ok:
        try:
            readable = is_web_url(page.final_url) and bool(httpx.URL(page.final_url).host)
        except httpx.InvalidURL:
            readable = False
        if not readable:
            raise TypeError("a stored page whose final URL is not a web address")
    return page


def _read(path: Path, build: Callable[[Any], Any]) -> Any:
    try:
        return build(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError):  # absent, cut short or of another shape
        return None


def _write(path: Path, data: dict) -> None:
    """Written whole or not at all, through a temporary file of its own (two processes never share one)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, part = tempfile.mkstemp(dir=path.parent, prefix=f"{path.stem}.", suffix=".part")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(part, path)
