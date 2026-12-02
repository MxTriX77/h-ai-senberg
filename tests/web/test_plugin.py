import httpx
import pytest

from haisenberg.config import ConfigError
from haisenberg.web import WebEvidence, WebPassageRecord
from haisenberg.web.cache import WebCache
from haisenberg.web.search import ADAPTERS, SearchResult

from .fixtures import ARTICLE_PAGE, PROPERTIES, SEARX, UNRELATED_PAGE, FakeWeb, page, searx

pytestmark = pytest.mark.anyio

Q = "boiling point of ethanol"
ETHANOL = "https://chem.example.org/ethanol"
ROSES = "https://garden.example.org/roses"
PDF = "https://papers.example.org/ethanol.pdf"
BIG = "https://big.example.org/ethanol"
LOCAL = "http://127.0.0.1:8080/ethanol"
MIRROR = "https://mirror.example.org/ethanol"


def web_of(*urls: str, **pages) -> FakeWeb:
    """A provider answering every query with these result URLs, and the pages."""
    results = searx(*((u, f"Title of {u.split('/')[2]}", "snippet") for u in urls))
    return FakeWeb({f"{SEARX}/search": lambda r: httpx.Response(200, json=results), **pages})


PAGES = {ETHANOL: page(ARTICLE_PAGE), ROSES: page(UNRELATED_PAGE), MIRROR: page(ARTICLE_PAGE),
         PDF: page("%PDF-1.7", content_type="application/pdf"), BIG: page(ARTICLE_PAGE * 10)}


async def run(wcfg, net: FakeWeb, query: str = Q, k=None):
    web = WebEvidence(wcfg, net.transport, net.resolve)
    try:
        return await web.search(query, k)
    finally:
        await web.aclose()


async def test_search_returns_passages(wcfg):
    net = web_of(ETHANOL, ROSES, **PAGES)
    out = await run(wcfg, net)
    (p,) = out.passages  # Uses shows only "ethanol" (1 of 3 words), the roses page nothing
    assert isinstance(p, WebPassageRecord) and p.web and p.text == PROPERTIES and p.score == 1.0
    assert p.label() == f"Title of chem.example.org › Physical properties (web: chem.example.org, {p.citation.version})"
    assert p.citation.url == ETHANOL and out.notes == [] and out.misses == 0
    assert net.urls()[0] == f"{SEARX}/search" and sorted(net.urls()[1:]) == [ETHANOL, ROSES]


async def test_k_and_web_passages_limit(wcfg):
    wcfg.retrieval.min_term_share = 0
    net = web_of(ETHANOL, **PAGES)
    assert len((await run(wcfg, net)).passages) == 2
    assert len((await run(wcfg, net, k=1)).passages) == 1
    wcfg.web.passages = 1
    assert [p.text for p in (await run(wcfg, net)).passages] == [PROPERTIES]


async def test_second_identical_search_makes_no_request(wcfg):
    net = web_of(ETHANOL, PDF, **PAGES)
    first = await run(wcfg, net)
    asked = len(net.requests)
    again = await run(wcfg, net, f"  {Q.replace(' ', '   ')} ")  # spacing is not another search
    assert len(net.requests) == asked == 3
    assert again.to_dict() == first.to_dict() and first.passages  # the failed fetch is cached too: same note
    assert again.notes == first.notes == [f"skipped {PDF}: not a text page (application/pdf)"]


async def test_replay_of_a_recorded_search(wcfg):
    live = await run(wcfg, web_of(ETHANOL, PDF, ROSES, **PAGES))
    wcfg.web.mode = "replay"
    down = web_of(ETHANOL, PDF, ROSES, **PAGES)
    down.down = True  # the provider and every site are unreachable
    web = WebEvidence(wcfg, down.transport, down.resolve)
    assert web.client is None and web.adapter is None  # no code path to the network
    out = await web.search(Q)
    assert out.to_dict() == live.to_dict() and out.passages and out.misses == 0
    assert down.requests == [] and down.lookups == []


async def test_replay_of_an_unknown_query(wcfg):
    wcfg.web.mode = "replay"
    net = web_of(ETHANOL, **PAGES)
    out = await run(wcfg, net, "freezing point of methanol")
    assert out.passages == [] and out.misses == 1 and net.requests == []
    assert out.notes == ["not cached: the search 'freezing point of methanol'"]


async def test_replay_counts_pages_not_cached(wcfg):
    results = [SearchResult(ETHANOL, "Ethanol", ""), SearchResult(ROSES, "Roses", "")]
    WebCache(wcfg.web.cache_dir).put_search("searxng", Q, {}, wcfg.web.results, results)
    wcfg.web.mode = "replay"
    net = web_of(ETHANOL, **PAGES)
    out = await run(wcfg, net)
    assert out.passages == [] and out.misses == 2 and net.requests == []
    assert out.notes == [f"not cached: {ETHANOL}", f"not cached: {ROSES}"]


@pytest.mark.parametrize("status, note", [(None, "searxng: no answer"), (500, "searxng: HTTP 500"),
                                          (403, "searxng: HTTP 403")])
async def test_provider_failure_gives_a_note(wcfg, status, note):
    net = web_of(ETHANOL, **PAGES)
    if status is None:
        net.down = True
    else:
        net.routes[f"{SEARX}/search"] = lambda r: httpx.Response(status)
    out = await run(wcfg, net)
    assert out.passages == [] and len(out.notes) == 1 and out.notes[0].startswith(note)
    assert not (wcfg.web.cache_dir / "searches").exists()  # the instance's state is not cached
    assert (await run(wcfg, web_of(ETHANOL, **PAGES))).passages  # the next search asks again


async def test_an_empty_answer_is_not_kept(wcfg):
    empty = {"results": [], "unresponsive_engines": [["google", "too many requests"]]}
    net = FakeWeb({f"{SEARX}/search": lambda r: httpx.Response(200, json=empty), **PAGES})
    first, second = await run(wcfg, net), await run(wcfg, net)
    assert net.urls() == [f"{SEARX}/search"] * 2  # asked again
    note = "searxng: returned nothing; engines not responding: google (too many requests)"
    assert first.notes == second.notes == [note] and first.passages == second.passages == []
    assert not (wcfg.web.cache_dir / "searches").exists()


async def test_another_adapters_empty_answer_is_not_kept(wcfg, monkeypatch):
    class Empty:
        def __init__(self, settings, client):
            pass

        async def search(self, query, count):
            return []

    monkeypatch.setitem(ADAPTERS, "empty", Empty)
    wcfg.web.providers["empty"] = {}
    wcfg.web.provider = "empty"
    out = await run(wcfg, FakeWeb())
    assert out.notes == ["empty: returned nothing"] and not (wcfg.web.cache_dir / "searches").exists()


async def test_number_of_results_is_part_of_the_key(wcfg):
    net = web_of(ETHANOL, **PAGES)
    await run(wcfg, net)
    wcfg.web.results = 5
    await run(wcfg, net)
    assert net.urls().count(f"{SEARX}/search") == 2 and net.urls().count(ETHANOL) == 1  # the page stays cached


async def test_damaged_page_fetched_again_live_and_a_miss_in_replay(wcfg):
    net = web_of(ETHANOL, **PAGES)
    first = await run(wcfg, net)
    (stored,) = (wcfg.web.cache_dir / "pages").glob("*.json")
    stored.write_text(stored.read_text(encoding="utf-8")[:40], encoding="utf-8")  # cut short
    again = await run(wcfg, net)
    assert net.urls().count(ETHANOL) == 2 and again.to_dict() == first.to_dict()  # fetched and stored again
    assert WebCache(wcfg.web.cache_dir).page(ETHANOL) is not None
    stored.write_text("{", encoding="utf-8")
    wcfg.web.mode = "replay"
    out = await run(wcfg, net)
    assert out.passages == [] and out.misses == 1 and out.notes == [f"not cached: {ETHANOL}"]
    assert net.urls().count(ETHANOL) == 2


async def test_a_url_given_twice_counts_once(wcfg):
    net = web_of(ETHANOL, ETHANOL, MIRROR, **PAGES)
    out = await run(wcfg, net)
    assert net.urls().count(ETHANOL) == 1 and [p.citation.url for p in out.passages] == [ETHANOL, MIRROR]


async def test_host_name_that_cannot_be_encoded_is_skipped(wcfg):
    bad = "http://xn--a.com/ethanol"
    net = web_of(bad, ETHANOL, **PAGES)
    out = await run(wcfg, net)
    assert [p.citation.url for p in out.passages] == [ETHANOL]
    assert len(out.notes) == 1 and out.notes[0].startswith(f"skipped {bad}: the host name cannot be looked up (")


async def test_skipped_pages_replaced_by_the_next_results(wcfg):
    wcfg.web.max_bytes = 5000
    net = web_of(PDF, ETHANOL, BIG, LOCAL, ROSES, MIRROR, "https://unused.example.org/x", **PAGES)
    out = await run(wcfg, net)
    # rounds: PDF ETHANOL BIG (one fetched), LOCAL ROSES (one more; LOCAL never asked), MIRROR; the last one unused
    assert sorted(net.urls()) == sorted([f"{SEARX}/search", PDF, ETHANOL, BIG, ROSES, MIRROR])
    assert out.notes == [f"skipped {PDF}: not a text page (application/pdf)",
                         f"skipped {BIG}: larger than 5000 bytes",
                         f"skipped {LOCAL}: a local or private address"]
    assert [p.citation.url for p in out.passages] == [ETHANOL, MIRROR]  # equal shares: page rank order


async def test_pages_fetched_together(wcfg):
    net = web_of(ETHANOL, ROSES, MIRROR, **PAGES)
    net.delay_s = 0.05
    await run(wcfg, net)
    assert net.most == 3


async def test_another_provider(wcfg, monkeypatch):
    class Fixed:
        def __init__(self, settings, client):
            self.settings = settings

        async def search(self, query, count):
            return [SearchResult(ETHANOL, self.settings["title"], "")]

    monkeypatch.setitem(ADAPTERS, "fixed", Fixed)
    wcfg.web.providers["fixed"] = {"title": "From the other provider"}
    wcfg.web.provider = "fixed"
    net = FakeWeb(PAGES)
    out = await run(wcfg, net)
    assert [p.title for p in out.passages] == ["From the other provider"] and net.urls() == [ETHANOL]


def test_provider_without_an_adapter(wcfg):
    wcfg.web.providers["nobody"] = {}
    wcfg.web.provider = "nobody"
    with pytest.raises(ConfigError, match=r"web\.provider: no search adapter named 'nobody'"):
        WebEvidence(wcfg)


def test_adapter_settings_checked_when_built(wcfg):
    wcfg.web.providers["searxng"] = {"params": {}}
    with pytest.raises(ConfigError, match=r"web\.providers\.searxng\.url"):
        WebEvidence(wcfg)
