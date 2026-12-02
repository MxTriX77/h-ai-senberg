"""A fake network for the web plug-in (no request leaves the process, no name is looked up), an answer in the shape of
SearXNG's JSON search API, and pages."""

import asyncio

import httpx

SEARX = "http://127.0.0.1:8888"  # the shipped web.providers.searxng.url
PUBLIC = "93.184.216.34"  # what an unlisted host resolves to

PROPERTIES = (
    "Ethanol boils at 78.37 °C at standard atmospheric pressure. "
    "Its boiling point is lower than that of water because its molecules form fewer hydrogen bonds. "
    "The liquid is clear and colourless, and its vapour is denser than air. "
    "Mixtures with water form an azeotrope that boils at 78.2 °C, so distillation alone stops near 95.6 percent. "
    "The melting point of ethanol is −114.1 °C, far below that of water. "
    "Its density at 20 °C is 0.789 grams per cubic centimetre."
)
USES = (
    "Ethanol is used as a solvent in perfumes, paints and tinctures, and as a fuel or a fuel additive in engines. "
    "Hospitals use it as an antiseptic, often at seventy percent in water, which kills more microbes than pure alcohol. "
    "The chemical industry turns it into ethyl esters and acetaldehyde. "
    "Beverages hold it at a few percent to about forty percent by volume."
)
MENU = "Home Chemistry Recipes Contact Subscribe to our newsletter"
FOOTER = "Copyright Example Chemistry. All rights reserved. Privacy policy and terms of use."

ARTICLE_PAGE = f"""<!doctype html><html><head><title>Ethanol facts</title><script>var tracker = 1;</script></head>
<body>
<nav><ul><li>{MENU}</li></ul></nav>
<div class="menu"><p>{MENU}</p></div>
<article>
<h1>Ethanol</h1>
<h2>Physical properties</h2><p>{PROPERTIES}</p>
<h2>Uses</h2><p>{USES}</p>
</article>
<footer><p>{FOOTER}</p></footer>
</body></html>"""

UNRELATED_PAGE = """<html><body><main><h2>Roses</h2><p>Roses need six hours of sun a day, well drained soil and water
at the roots in the morning. Prune them in late winter, just above an outward facing bud, and feed them in spring.
Mulch keeps the soil moist and the roots cool through the summer months.</p></main></body></html>"""

PLAIN_PAGE = f"{PROPERTIES}\n\n{USES}\n"


def page(body: str, content_type: str = "text/html; charset=utf-8", status: int = 200, **headers):
    """A route answering with this body."""
    return lambda request: httpx.Response(status, headers={"content-type": content_type, **headers},
                                          content=body.encode("utf-8"))


def redirect(location: str, status: int = 302):
    return lambda request: httpx.Response(status, headers={"location": location})


def searx(*results: tuple[str, str, str]) -> dict:
    """An answer of SearXNG's JSON API: (url, title, content) per result, with the other keys an instance sends."""
    return {
        "query": "q", "number_of_results": 0, "answers": [], "corrections": [], "infoboxes": [], "suggestions": [],
        "unresponsive_engines": [],
        "results": [
            {"url": url, "title": title, "content": content, "engine": "duckduckgo", "engines": ["duckduckgo"],
             "positions": [i], "score": 1.0, "category": "general", "template": "default.html",
             "parsed_url": ["https", url.split("/")[2], "/", "", "", ""]}
            for i, (url, title, content) in enumerate(results, 1)
        ],
    }


class FakeWeb:
    """Answers requests from `routes` (URL without its query -> a function of the request giving the response; 404
    for others) and records them; `hosts` maps a host name to its addresses (others resolve to PUBLIC). `down`: every
    request fails to connect. `delay_s`: each page answer waits this long (concurrency is recorded in `most`)."""

    def __init__(self, routes: dict | None = None, hosts: dict | None = None):
        self.routes = dict(routes or {})
        self.hosts = dict(hosts or {})
        self.requests: list[httpx.Request] = []
        self.lookups: list[str] = []
        self.down = False
        self.delay_s = 0.0
        self.open = self.most = 0

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        route = self.routes.get(str(request.url.copy_with(query=None)))
        if route is None:
            return httpx.Response(404)
        self.open += 1
        self.most = max(self.most, self.open)
        try:
            await asyncio.sleep(self.delay_s)
            return route(request)
        finally:
            self.open -= 1

    async def resolve(self, host: str, port: int) -> list[str]:
        self.lookups.append(host)
        return self.hosts.get(host, [PUBLIC])

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)

    def urls(self) -> list[str]:
        return [str(r.url.copy_with(query=None)) for r in self.requests]
