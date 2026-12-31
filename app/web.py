"""Web access for the research agent.

Web addresses can come from strangers, so a page could point at our own network (SSRF). Only public addresses are
allowed, and the connection goes to exactly the address that was checked.
"""

import asyncio
import ipaddress
import logging
import socket
from collections.abc import Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Protocol

import httpx

log = logging.getLogger("app.web")

TIMEOUT_SECONDS = 10
PAGE_SECONDS = 15
MAX_BYTES = 1_000_000
MAX_REDIRECTS = 3
RESULTS = 5
_TEXT_TYPES = ("text/html", "text/plain", "application/xhtml+xml")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")  # reaches IPv4 addresses, also private ones


class WebError(Exception):
    """The page or the search cannot be used."""


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    text: str
    published: str = ""


class WebSearch(Protocol):
    async def search(self, query: str) -> list[SearchResult]: ...

    async def read(self, url: str) -> str:
        """The text of a page."""


def is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if ip.version == 6:
        if ip in _NAT64:
            return False
        inner = ip.ipv4_mapped or ip.sixtofour
        if inner is not None:
            return is_public(str(inner))
    return ip.is_global and not ip.is_multicast


async def resolve(host: str, port: int) -> list[str]:
    try:
        found = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as error:
        raise WebError(f"Unknown host {host}") from error
    return [entry[4][0] for entry in found]


class PageReader:
    def __init__(
        self, allowed_domains: Sequence[str] = (), transport: httpx.AsyncBaseTransport | None = None
    ):
        self._allowed = [domain.lower().lstrip(".") for domain in allowed_domains]
        # trust_env=False: a proxy would look up the address again, after our check.
        self._client = httpx.AsyncClient(timeout=TIMEOUT_SECONDS, transport=transport, trust_env=False)

    async def read(self, url: str) -> str:
        try:
            async with asyncio.timeout(PAGE_SECONDS):
                for _ in range(MAX_REDIRECTS + 1):
                    text, url = await self._get(httpx.URL(url))
                    if text is not None:
                        return text
        except (httpx.HTTPError, httpx.InvalidURL, TimeoutError) as error:
            raise WebError(type(error).__name__) from error
        raise WebError("Too many redirects")

    async def _get(self, url: httpx.URL) -> tuple[str | None, str]:
        """Returns the text, or None and the address to go to next."""
        address = await self._check(url)
        request = self._client.build_request(
            "GET",
            url.copy_with(host=address),
            headers={"Host": url.netloc.decode(), "User-Agent": "Mozilla/5.0 (compatible; ResearchBot)"},
            extensions={"sni_hostname": url.host},  # the certificate must still match the name
        )
        response = await self._client.send(request, stream=True)
        try:
            if response.is_redirect:
                return None, str(url.join(response.headers["Location"]))
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if content_type not in _TEXT_TYPES:
                raise WebError(f"Not a text page: {content_type}")
            body = b""
            async for part in response.aiter_bytes():
                body += part
                if len(body) > MAX_BYTES:
                    break
            text = body[:MAX_BYTES].decode(response.charset_encoding or "utf-8", errors="replace")
            return (text if content_type == "text/plain" else html_to_text(text)), ""
        finally:
            await response.aclose()

    async def _check(self, url: httpx.URL) -> str:
        if url.scheme not in ("http", "https") or url.port not in (None, 80, 443) or url.userinfo:
            raise WebError("Address not allowed")
        host = url.host.lower()
        if self._allowed and not any(host == d or host.endswith(f".{d}") for d in self._allowed):
            raise WebError(f"Domain not allowed: {host}")
        addresses = await resolve(host, url.port or (443 if url.scheme == "https" else 80))
        if not addresses or not all(is_public(address) for address in addresses):
            raise WebError(f"Not a public address: {host}")
        return addresses[0]


class TavilySearch:
    """https://docs.tavily.com - a search service made for AI agents."""

    def __init__(self, api_key: str, allowed_domains: Sequence[str] = ()):
        self._client = httpx.AsyncClient(
            base_url="https://api.tavily.com",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=TIMEOUT_SECONDS,
        )
        self._allowed = list(allowed_domains)
        self._pages = PageReader(allowed_domains)

    async def search(self, query: str) -> list[SearchResult]:
        body = {"query": query, "max_results": RESULTS, "include_domains": self._allowed}
        try:
            response = await self._client.post("/search", json=body)
            response.raise_for_status()
            return [
                SearchResult(r["title"], r["url"], r["content"], str(r.get("published_date") or ""))
                for r in response.json()["results"]
            ]
        except (httpx.HTTPError, KeyError, ValueError) as error:
            raise WebError(f"Search failed: {type(error).__name__}") from error

    async def read(self, url: str) -> str:
        return await self._pages.read(url)


class _TextExtractor(HTMLParser):
    _SKIP = frozenset({"script", "style", "noscript", "template", "svg", "nav", "footer", "header", "form"})
    _BLOCKS = frozenset(
        {"p", "div", "li", "br", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}
    )

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self._SKIP:
            self._skipping += 1
        elif tag in self._BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skipping:
            self._skipping -= 1

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return "\n".join(line for line in lines if line)
