import httpx
import pytest

from haisenberg.config import ConfigError
from haisenberg.web.fetch import http_client
from haisenberg.web.search import ADAPTERS, SearchError, SearchResult, SearxngAdapter

from .fixtures import SEARX, FakeWeb, searx

pytestmark = pytest.mark.anyio

THREE = searx(
    ("https://a.example.org/1", "First", "the first snippet"),
    ("https://b.example.org/2", "Second", "the second snippet"),
    ("http://c.example.org/3", "Third", "the third snippet"),
)


def adapter(wcfg, net: FakeWeb, **settings) -> SearxngAdapter:
    block = {**wcfg.web.providers["searxng"], **settings}
    return ADAPTERS["searxng"](block, http_client(wcfg.web, net.transport))


def answering(data=None, status=200, body=None):
    def route(request):
        if body is not None:
            return httpx.Response(status, content=body)
        return httpx.Response(status, json=data)

    return FakeWeb({f"{SEARX}/search": route})


async def test_request_and_three_results_in_order(wcfg):
    net = answering(THREE)
    found = await adapter(wcfg, net, params={"language": "en", "categories": "general"}).search("ethanol  boils", 8)
    assert found == [SearchResult("https://a.example.org/1", "First", "the first snippet"),
                     SearchResult("https://b.example.org/2", "Second", "the second snippet"),
                     SearchResult("http://c.example.org/3", "Third", "the third snippet")]
    (r,) = net.requests
    assert r.method == "GET" and r.url.path == "/search" and str(r.url).startswith(SEARX)
    assert dict(r.url.params) == {"q": "ethanol  boils", "format": "json", "language": "en", "categories": "general"}
    assert r.headers["user-agent"] == wcfg.web.user_agent


async def test_count_limits_the_results(wcfg):
    assert [r.title for r in await adapter(wcfg, answering(THREE)).search("q", 2)] == ["First", "Second"]


async def test_entries_without_a_web_url_left_out(wcfg):
    data = searx(("https://a.example.org/1", "Kept", "x"))
    data["results"] += [{"url": "ftp://files.example.org/x", "title": "ftp"}, {"title": "no url"},
                        {"url": "javascript:alert(1)"}, {"url": 42}, "not an entry",
                        {"url": "https://b.example.org/2"}]  # no title, no content
    found = await adapter(wcfg, answering(data)).search("q", 8)
    assert found == [SearchResult("https://a.example.org/1", "Kept", "x"), SearchResult("https://b.example.org/2", "", "")]


@pytest.mark.parametrize("data", [{}, {"results": None}, {"results": "x"}, [], {"answers": []}, {"results": []},
                                  {"results": [{"url": "ftp://files.example.org/x"}]}])
async def test_no_result_is_an_empty_answer(wcfg, data):
    with pytest.raises(SearchError, match=r"^searxng: returned nothing$"):
        await adapter(wcfg, answering(data)).search("q", 8)


async def test_empty_answer_names_the_engines_not_responding(wcfg):
    data = {"results": [], "unresponsive_engines": [["google", "too many requests"], ["brave", "timeout"], ["qwant"],
                                                     "bing", 42, [7, "x"], ["mojeek", None]]}
    with pytest.raises(SearchError) as e:
        await adapter(wcfg, answering(data)).search("q", 8)
    assert str(e.value) == ("searxng: returned nothing; engines not responding: google (too many requests), "
                            "brave (timeout), qwant, bing, mojeek")


@pytest.mark.parametrize("engines", [None, "google", {"google": "timeout"}, []])
async def test_engines_read_defensively(wcfg, engines):
    with pytest.raises(SearchError, match=r"^searxng: returned nothing$"):
        await adapter(wcfg, answering({"results": [], "unresponsive_engines": engines})).search("q", 8)


@pytest.mark.parametrize("net, note", [
    (answering(status=403, body=b"Forbidden"), r"403.*search\.formats"),
    (answering(status=500, body=b"oops"), "HTTP 500"),
    (answering(status=200, body=b"<html>not json</html>"), "not JSON"),
])
async def test_error_answers(wcfg, net, note):
    with pytest.raises(SearchError, match=note):
        await adapter(wcfg, net).search("q", 8)


async def test_connection_error(wcfg):
    net = answering(THREE)
    net.down = True
    with pytest.raises(SearchError, match="searxng: no answer.*ConnectError"):
        await adapter(wcfg, net).search("q", 8)


@pytest.mark.parametrize("settings, named", [
    ({"params": {}}, r"web\.providers\.searxng\.url"),
    ({"url": "", "params": {}}, r"web\.providers\.searxng\.url"),
    ({"url": "localhost:8888"}, r"web\.providers\.searxng\.url"),
    ({"url": "http://127.0.0.1:8888", "params": ["language=en"]}, r"web\.providers\.searxng\.params"),
    ({"url": "http://127.0.0.1:8888", "parms": {}}, r"unknown keys \['parms'\]"),
])
def test_settings_checked_by_the_adapter(settings, named):
    with pytest.raises(ConfigError, match=named):
        SearxngAdapter(settings, httpx.AsyncClient())
