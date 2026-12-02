import httpx
import pytest

from haisenberg.web.fetch import fetch, http_client, today

from .fixtures import ARTICLE_PAGE, FakeWeb, page, redirect

pytestmark = pytest.mark.anyio

URL = "https://chem.example.org/ethanol"


async def get(wcfg, net: FakeWeb, url: str = URL):
    async with http_client(wcfg.web, net.transport) as client:
        return await fetch(client, url, wcfg.web, net.resolve)


async def test_a_normal_page(wcfg):
    net = FakeWeb({URL: page(ARTICLE_PAGE)})
    p = await get(wcfg, net)
    assert p.ok and p.reason == "" and p.body == ARTICLE_PAGE
    assert (p.url, p.final_url, p.status, p.content_type, p.date) == (URL, URL, 200, "text/html", today())
    assert net.lookups == ["chem.example.org"]


async def test_user_agent_sent_and_no_cookie(wcfg):
    other = "https://chem.example.org/water"
    net = FakeWeb({URL: page(ARTICLE_PAGE, **{"set-cookie": "session=abc; Path=/"}), other: page(ARTICLE_PAGE)})
    async with http_client(wcfg.web, net.transport) as client:
        await fetch(client, URL, wcfg.web, net.resolve)
        await fetch(client, other, wcfg.web, net.resolve)
    for r in net.requests:
        assert r.headers["user-agent"] == wcfg.web.user_agent
        assert "cookie" not in r.headers and "referer" not in r.headers


async def test_redirect_followed_and_checked(wcfg):
    final = "https://www.chem.example.org/ethanol"
    net = FakeWeb({URL: redirect("//www.chem.example.org/ethanol", 301), final: page(ARTICLE_PAGE)})
    p = await get(wcfg, net)
    assert p.ok and p.final_url == final and net.lookups == ["chem.example.org", "www.chem.example.org"]


async def test_redirect_to_a_private_address_refused(wcfg):
    net = FakeWeb({URL: redirect("http://intranet.example.org/admin")}, hosts={"intranet.example.org": ["10.0.0.7"]})
    p = await get(wcfg, net)
    assert not p.ok and p.reason == "a local or private address" and p.body == ""
    assert net.urls() == [URL]  # the private target was not asked


@pytest.mark.parametrize("url", ["http://127.0.0.1:8080/x", "http://[::1]/x", "http://192.168.1.1/",
                                 "http://169.254.169.254/latest", "http://[::ffff:127.0.0.1]/"])
async def test_local_address_refused(wcfg, url):
    net = FakeWeb({url: page(ARTICLE_PAGE)})
    p = await get(wcfg, net, url)
    assert p.reason == "a local or private address" and net.requests == [] and net.lookups == []


@pytest.mark.parametrize("url", ["http://[::7f00:1]/", "http://[64:ff9b::a00:7]/"])
async def test_reserved_address_refused(wcfg, url):
    net = FakeWeb({url: page(ARTICLE_PAGE)})
    assert (await get(wcfg, net, url)).reason == "a local or private address" and net.requests == []


@pytest.mark.parametrize("address", ["::7f00:1", "64:ff9b::a00:7"])
async def test_host_resolving_to_a_reserved_address_refused(wcfg, address):
    net = FakeWeb({URL: page(ARTICLE_PAGE)}, hosts={"chem.example.org": [address]})
    assert (await get(wcfg, net)).reason == "a local or private address" and net.requests == []


async def test_international_host_checked_as_the_client_connects_to_it(wcfg):
    # the OS lookup would encode faß.de as fass.de (IDNA 2003); the client connects to xn--fa-hia.de (IDNA 2008)
    url = "http://faß.de/page"
    net = FakeWeb({str(httpx.URL(url)): page(ARTICLE_PAGE)}, hosts={"fass.de": ["10.0.0.1"]})
    p = await get(wcfg, net, url)
    assert p.ok and net.lookups == ["xn--fa-hia.de"] and net.urls() == ["http://xn--fa-hia.de/page"]
    net = FakeWeb({str(httpx.URL(url)): page(ARTICLE_PAGE)}, hosts={"xn--fa-hia.de": ["10.0.0.1"]})
    assert (await get(wcfg, net, url)).reason == "a local or private address" and net.requests == []


async def test_host_name_that_cannot_be_encoded(wcfg):
    net = FakeWeb()
    p = await get(wcfg, net, "http://xn--a.com/x")  # building the URL fails (no valid IDNA form)
    assert p.reason.startswith("the host name cannot be looked up (") and p.body == "" and net.requests == []

    async def idna_2003(host, port):  # what the system lookup does with a name it cannot encode
        return [host.encode("idna").decode()]

    async with http_client(wcfg.web, net.transport) as client:
        p = await fetch(client, "http://a..b/x", wcfg.web, idna_2003)
    assert p.reason.startswith("the host name cannot be looked up (") and net.requests == []


async def test_charset_from_the_http_header(wcfg):
    text = "<p>Этанол кипит при 78,37 °C.</p>"
    net = FakeWeb({URL: lambda r: httpx.Response(200, headers={"content-type": "text/html; charset=windows-1251"},
                                                 content=text.encode("windows-1251"))})
    p = await get(wcfg, net)
    assert p.ok and p.body == text


async def test_no_charset_read_as_utf8(wcfg):
    net = FakeWeb({URL: lambda r: httpx.Response(200, headers={"content-type": "text/html"},
                                                 content="<p>Этанол</p>".encode("utf-8"))})
    assert (await get(wcfg, net)).body == "<p>Этанол</p>"


async def test_host_resolving_to_loopback_refused(wcfg):
    net = FakeWeb({URL: page(ARTICLE_PAGE)}, hosts={"chem.example.org": ["93.184.216.34", "127.0.0.1"]})
    assert (await get(wcfg, net)).reason == "a local or private address" and net.requests == []


async def test_not_http(wcfg):
    net = FakeWeb()
    assert (await get(wcfg, net, "ftp://files.example.org/x")).reason == "not an http or https address"
    assert net.requests == []


async def test_host_that_does_not_resolve(wcfg):
    net = FakeWeb()

    async def nowhere(host, port):
        raise OSError("Name or service not known")

    async with http_client(wcfg.web, net.transport) as client:
        p = await fetch(client, URL, wcfg.web, nowhere)
    assert p.reason.startswith("the host does not resolve") and net.requests == []


async def test_page_over_max_bytes(wcfg):
    wcfg.web.max_bytes = 1000
    net = FakeWeb({URL: page("x" * 1001)})
    p = await get(wcfg, net)
    assert p.reason == "larger than 1000 bytes" and p.body == ""


async def test_page_over_max_bytes_without_a_length(wcfg):
    class Chunks(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(10):
                yield b"y" * 300

    wcfg.web.max_bytes = 1000
    net = FakeWeb({URL: lambda r: httpx.Response(200, headers={"content-type": "text/html"}, stream=Chunks())})
    p = await get(wcfg, net)
    assert p.reason == "larger than 1000 bytes" and p.body == ""


@pytest.mark.parametrize("kind", ["application/pdf", "image/png", ""])
async def test_not_a_text_page(wcfg, kind):
    net = FakeWeb({URL: page("%PDF-1.7", content_type=kind)})
    p = await get(wcfg, net)
    assert p.reason == f"not a text page ({kind or 'no content type'})" and p.body == ""


async def test_plain_text_kept(wcfg):
    net = FakeWeb({URL: page("Ethanol boils at 78.37 °C.", content_type="text/plain")})
    p = await get(wcfg, net)
    assert p.ok and p.content_type == "text/plain" and p.body == "Ethanol boils at 78.37 °C."


async def test_error_status(wcfg):
    p = await get(wcfg, FakeWeb())
    assert p.reason == "HTTP 404" and p.status == 404


async def test_timeout(wcfg):
    wcfg.web.timeout_s = 0.05
    net = FakeWeb({URL: page(ARTICLE_PAGE)})
    net.delay_s = 5
    p = await get(wcfg, net)
    assert p.reason == "no page within 0.05 s" and p.body == ""


async def test_connection_error(wcfg):
    net = FakeWeb({URL: page(ARTICLE_PAGE)})
    net.down = True
    assert (await get(wcfg, net)).reason.startswith("ConnectError")


async def test_redirect_loop(wcfg):
    net = FakeWeb({URL: redirect(URL)})
    assert (await get(wcfg, net)).reason == "more than 5 redirects" and len(net.requests) == 6
