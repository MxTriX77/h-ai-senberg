"""One page fetch with its checks. It never raises: a page that cannot be fetched comes back with the reason.

Checks: an http or https URL; a host whose every address is public (resolved once, through a resolver the caller may
replace); redirects followed by hand, each target checked the same way; web.timeout_s for the whole fetch; at most
web.max_bytes read; HTML or plain text only. The client sends web.user_agent, keeps no cookie (so it sends none) and
no referrer. Not defended against: DNS rebinding between the check and the request (a local tool that fetches a few
search results, accepted in the design).
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from http.cookiejar import CookieJar, DefaultCookiePolicy

import httpx

from haisenberg.config import WebConfig

MAX_REDIRECTS = 5
REDIRECTS = frozenset({301, 302, 303, 307, 308})
TEXT_TYPES = frozenset({"text/html", "application/xhtml+xml", "text/plain"})

Resolver = Callable[[str, int], Awaitable[list[str]]]  # (host, port) -> its addresses; OSError if it has none


@dataclass
class Page:
    url: str  # as asked
    final_url: str  # after redirects
    date: str  # day of the fetch (UTC, YYYY-MM-DD)
    status: int  # the last HTTP status; 0 if none came
    content_type: str  # e.g. text/html, without parameters
    body: str  # the page's text; '' when it could not be fetched
    reason: str = ""  # why it could not be fetched; '' = fetched

    @property
    def ok(self) -> bool:
        return not self.reason


def today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def http_client(cfg: WebConfig, transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    """The plug-in's HTTP client: the configured user agent and time limit, no cookie kept, redirects not followed."""
    return httpx.AsyncClient(
        transport=transport,
        timeout=cfg.timeout_s,
        headers={"User-Agent": cfg.user_agent},
        cookies=CookieJar(DefaultCookiePolicy(allowed_domains=[])),  # no domain may set a cookie
        follow_redirects=False,
    )


async def system_resolver(host: str, port: int) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


def _public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])  # an IPv6 zone index is not part of the address
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    # not loopback, private, link-local, reserved (e.g. ::/8, which holds NAT64 and IPv4-compatible forms) or multicast
    return ip.is_global and not ip.is_reserved and not ip.is_multicast


async def _refused(url: httpx.URL, resolve: Resolver) -> str:
    """Why the URL may not be fetched; '' if it may. The name checked is the one the client connects to: an
    international name in its ASCII form (IDNA 2008, as httpx encodes it), never the OS lookup's own encoding."""
    if url.scheme not in ("http", "https") or not url.host:
        return "not an http or https address"
    host = url.raw_host.decode("ascii")
    try:
        ipaddress.ip_address(host)  # an address written in the URL is not looked up
        addresses = [host]
    except ValueError:
        try:
            addresses = await resolve(host, url.port or (443 if url.scheme == "https" else 80))
        except OSError as e:
            return f"the host does not resolve ({e})"
    if not addresses:
        return "the host does not resolve"
    if not all(_public(a) for a in addresses):
        return "a local or private address"
    return ""


async def fetch(client: httpx.AsyncClient, url: str, cfg: WebConfig, resolve: Resolver = system_resolver) -> Page:
    """The page at `url` with its text, or with the reason it could not be had."""
    page = Page(url, url, today(), 0, "", "")
    try:
        async with asyncio.timeout(cfg.timeout_s):
            await _fetch(client, page, cfg.max_bytes, resolve)
    except TimeoutError:
        page.reason = f"no page within {cfg.timeout_s:g} s"
    except (httpx.HTTPError, httpx.InvalidURL) as e:
        page.reason = f"{type(e).__name__}: {e}"
    except UnicodeError as e:  # a host name with no ASCII form, from building the URL or from the lookup
        page.reason = f"the host name cannot be looked up ({e})"
    if page.reason:
        page.body = ""
    return page


async def _fetch(client: httpx.AsyncClient, page: Page, max_bytes: int, resolve: Resolver) -> None:
    url = httpx.URL(page.url)
    for _ in range(MAX_REDIRECTS + 1):
        if why := await _refused(url, resolve):
            page.final_url, page.reason = str(url), why
            return
        async with client.stream("GET", url) as r:
            page.final_url, page.status = str(url), r.status_code
            if r.status_code in REDIRECTS and "location" in r.headers:
                url = url.join(r.headers["location"])
                continue
            if not r.is_success:
                page.reason = f"HTTP {r.status_code}"
                return
            page.content_type = r.headers.get("content-type", "").split(";")[0].strip().lower()
            if page.content_type not in TEXT_TYPES:
                page.reason = f"not a text page ({page.content_type or 'no content type'})"
                return
            length = r.headers.get("content-length", "")
            if length.isdigit() and int(length) > max_bytes:
                page.reason = f"larger than {max_bytes} bytes"
                return
            data = bytearray()
            async for chunk in r.aiter_bytes():
                data += chunk
                if len(data) > max_bytes:
                    page.reason = f"larger than {max_bytes} bytes"
                    return
            page.body = data.decode(r.encoding or "utf-8", errors="replace")
            return
    page.reason = f"more than {MAX_REDIRECTS} redirects"
