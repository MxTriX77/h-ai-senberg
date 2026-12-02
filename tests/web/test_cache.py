import json

import pytest

from haisenberg.web.cache import WebCache
from haisenberg.web.fetch import Page, today
from haisenberg.web.search import SearchResult

RESULTS = [SearchResult("https://a.example.org/1", "First", "snippet one"),
           SearchResult("https://b.example.org/2", "Zweite Seite – ü", "")]
OK = Page("https://a.example.org/1", "https://www.a.example.org/1", "2026-12-02", 200, "text/html", "<p>é</p>")


def test_search_read_back_equal_with_its_date(tmp_path):
    cache = WebCache(tmp_path / "web_cache")
    assert cache.search("searxng", "ethanol boiling point", {}, 8) is None
    cache.put_search("searxng", "ethanol boiling point", {"language": "en"}, 8, RESULTS)
    assert cache.search("searxng", "ethanol boiling point", {"language": "en"}, 8) == RESULTS
    assert cache.search("searxng", "ethanol boiling point", {}, 8) is None  # other params: another search
    assert cache.search("other", "ethanol boiling point", {"language": "en"}, 8) is None  # another provider
    assert cache.search("searxng", "ethanol boiling point", {"language": "en"}, 5) is None  # fewer results asked
    (stored,) = (tmp_path / "web_cache" / "searches").glob("*.json")
    data = json.loads(stored.read_text(encoding="utf-8"))
    assert (data["provider"], data["query"], data["params"], data["count"], data["date"]) == (
        "searxng", "ethanol boiling point", {"language": "en"}, 8, today())


def test_two_queries_two_files(tmp_path):
    cache = WebCache(tmp_path)
    cache.put_search("searxng", "ethanol", {}, 8, RESULTS[:1])
    cache.put_search("searxng", "methanol", {}, 8, RESULTS[1:])
    assert len(list((tmp_path / "searches").glob("*.json"))) == 2
    assert cache.search("searxng", "ethanol", {}, 8) == RESULTS[:1]
    assert cache.search("searxng", "methanol", {}, 8) == RESULTS[1:]


def test_page_and_failed_page_read_back_equal(tmp_path):
    cache = WebCache(tmp_path)
    failed = Page("https://b.example.org/2", "https://b.example.org/2", "2026-12-02", 200, "application/pdf", "",
                  "not a text page (application/pdf)")
    cache.put_page(OK)
    cache.put_page(failed)
    assert cache.page(OK.url) == OK and cache.page(failed.url) == failed and not cache.page(failed.url).ok
    assert cache.page("https://c.example.org/3") is None
    assert len(list((tmp_path / "pages").glob("*.json"))) == 2 and not list(tmp_path.rglob("*.part"))


def test_folder_created_on_first_use(tmp_path):
    root = tmp_path / "data" / "web_cache"
    cache = WebCache(root)
    assert cache.search("searxng", "q", {}, 8) is None and cache.page("https://a.example.org/") is None
    assert not root.exists()  # reading creates nothing
    cache.put_search("searxng", "q", {}, 8, RESULTS)
    assert (root / "searches").is_dir() and cache.search("searxng", "q", {}, 8) == RESULTS


@pytest.mark.parametrize("damage", [
    lambda text: text[: len(text) // 2],  # cut short
    lambda text: "",
    lambda text: "[]",
    lambda text: json.dumps({**json.loads(text), "status": "200"}),  # a field of another type
    lambda text: json.dumps({k: v for k, v in json.loads(text).items() if k != "body"}),  # a field missing
    lambda text: json.dumps({**json.loads(text), "extra": 1}),
])
def test_damaged_page_counts_as_absent(tmp_path, damage):
    cache = WebCache(tmp_path)
    cache.put_page(OK)
    (stored,) = (tmp_path / "pages").glob("*.json")
    stored.write_text(damage(stored.read_text(encoding="utf-8")), encoding="utf-8")
    assert cache.page(OK.url) is None
    cache.put_page(OK)  # stored again over it
    assert cache.page(OK.url) == OK


@pytest.mark.parametrize("damage", ['{"results": [{"url": "x"}]}', '{"results": [["x", "y", "z"]]}', '{"date": 1}',
                                    '{"results": [{"url": 1, "title": "", "snippet": ""}]}', "{"])
def test_damaged_search_counts_as_absent(tmp_path, damage):
    cache = WebCache(tmp_path)
    cache.put_search("searxng", "q", {}, 8, RESULTS)
    (stored,) = (tmp_path / "searches").glob("*.json")
    stored.write_text(damage, encoding="utf-8")
    assert cache.search("searxng", "q", {}, 8) is None
