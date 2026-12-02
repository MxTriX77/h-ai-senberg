"""The web cache on disk (web.cache_dir): searches by provider, query and parameters, pages by URL, each with its
date. A page that could not be fetched is kept with its reason, so a replay skips it too. Nothing expires (evals need
stable pages); the folder can be deleted at any time.

    searches/<sha256 of provider, query and params>.json   provider, query, params, date, results
    pages/<sha256 of the url>.json                         url, final url, date, status, content type, body or reason
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from haisenberg.web.fetch import Page, today
from haisenberg.web.search import SearchResult


class WebCache:
    def __init__(self, root: Path | str):
        self.root = Path(root)

    def search(self, provider: str, query: str, params: dict[str, Any]) -> list[SearchResult] | None:
        """The stored results of this search; None if it was never stored."""
        data = _read(self._search_path(provider, query, params))
        return None if data is None else [SearchResult(**r) for r in data["results"]]

    def put_search(self, provider: str, query: str, params: dict[str, Any], results: list[SearchResult]) -> None:
        data = {"provider": provider, "query": query, "params": params, "date": today(),
                "results": [asdict(r) for r in results]}
        _write(self._search_path(provider, query, params), data)

    def page(self, url: str) -> Page | None:
        """The stored fetch of this URL (fetched or not); None if it was never stored."""
        data = _read(self._page_path(url))
        return None if data is None else Page(**data)

    def put_page(self, page: Page) -> None:
        _write(self._page_path(page.url), asdict(page))

    def _search_path(self, provider: str, query: str, params: dict[str, Any]) -> Path:
        key = json.dumps([provider, query, params], ensure_ascii=False, sort_keys=True)
        return self.root / "searches" / f"{_sha256(key)}.json"

    def _page_path(self, url: str) -> Path:
        return self.root / "pages" / f"{_sha256(url)}.json"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _write(path: Path, data: dict) -> None:
    """Written whole or not at all: an interrupted run leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    part.replace(path)
