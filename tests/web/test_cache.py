import json

from haisenberg.web.cache import WebCache
from haisenberg.web.fetch import Page, today
from haisenberg.web.search import SearchResult

RESULTS = [SearchResult("https://a.example.org/1", "First", "snippet one"),
           SearchResult("https://b.example.org/2", "Zweite Seite – ü", "")]


def test_search_read_back_equal_with_its_date(tmp_path):
    cache = WebCache(tmp_path / "web_cache")
    assert cache.search("searxng", "ethanol boiling point", {}) is None
    cache.put_search("searxng", "ethanol boiling point", {"language": "en"}, RESULTS)
    assert cache.search("searxng", "ethanol boiling point", {"language": "en"}) == RESULTS
    assert cache.search("searxng", "ethanol boiling point", {}) is None  # other params: another search
    assert cache.search("other", "ethanol boiling point", {"language": "en"}) is None  # another provider
    (stored,) = (tmp_path / "web_cache" / "searches").glob("*.json")
    data = json.loads(stored.read_text(encoding="utf-8"))
    assert (data["provider"], data["query"], data["params"], data["date"]) == ("searxng", "ethanol boiling point",
                                                                               {"language": "en"}, today())


def test_two_queries_two_files(tmp_path):
    cache = WebCache(tmp_path)
    cache.put_search("searxng", "ethanol", {}, RESULTS[:1])
    cache.put_search("searxng", "methanol", {}, RESULTS[1:])
    assert len(list((tmp_path / "searches").glob("*.json"))) == 2
    assert cache.search("searxng", "ethanol", {}) == RESULTS[:1] and cache.search("searxng", "methanol", {}) == RESULTS[1:]


def test_page_and_failed_page_read_back_equal(tmp_path):
    cache = WebCache(tmp_path)
    ok = Page("https://a.example.org/1", "https://www.a.example.org/1", "2026-12-02", 200, "text/html", "<p>é</p>")
    failed = Page("https://b.example.org/2", "https://b.example.org/2", "2026-12-02", 200, "application/pdf", "",
                  "not a text page (application/pdf)")
    cache.put_page(ok)
    cache.put_page(failed)
    assert cache.page(ok.url) == ok and cache.page(failed.url) == failed and not cache.page(failed.url).ok
    assert cache.page("https://c.example.org/3") is None
    assert len(list((tmp_path / "pages").glob("*.json"))) == 2 and not list(tmp_path.rglob("*.part"))


def test_folder_created_on_first_use(tmp_path):
    root = tmp_path / "data" / "web_cache"
    cache = WebCache(root)
    assert cache.search("searxng", "q", {}) is None and cache.page("https://a.example.org/") is None
    assert not root.exists()  # reading creates nothing
    cache.put_search("searxng", "q", {}, [])
    assert (root / "searches").is_dir() and cache.search("searxng", "q", {}) == []
