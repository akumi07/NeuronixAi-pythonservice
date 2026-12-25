import httpx
import pytest

from app import web
from app.agents.research import SearchPlan
from app.contracts import AgentName
from app.web import PageReader, SearchResult, WebError, html_to_text, is_public


@pytest.fixture
def anyio_backend():
    return "asyncio"


class StubWeb:
    def __init__(self):
        self.queries = []

    async def search(self, query):
        self.queries.append(query)
        if query == "broken":
            raise WebError("HTTP 500")
        return [
            SearchResult("Shared", "https://shared.example/", "short shared"),
            SearchResult(f"About {query}", f"https://{query}.example/", f"short {query}"),
            SearchResult("Odd", "javascript:alert(1)", "x"),
        ]

    async def read(self, url):
        if "a.example" in url:
            raise WebError("404")
        return f"full text of {url}"


@pytest.fixture
def stub_web(client, services):
    stub = StubWeb()
    object.__setattr__(services, "web", stub)
    return stub


def test_answers_name_only_the_pages_they_use(ask, models, stub_web):
    models.parsed[SearchPlan] = SearchPlan(queries=["a", "b", "broken", "too many"])
    models.answers["research"] = "It is so [1, 3]."
    events = ask("What is new?", selectedAgent=AgentName.RESEARCH.value)

    done = events[-1][1]
    assert [(s["number"], s["url"]) for s in done["sources"]] == [
        (1, "https://shared.example/"),
        (3, "https://b.example/"),
    ]
    assert stub_web.queries == ["a", "b", "broken"]
    prompt = models.prompt("research")
    assert "full text of https://b.example/" in prompt
    assert "short a" in prompt  # that page could not be read
    assert "javascript:" not in prompt
    assert ("tool", {"name": "web search", "status": "completed"}) in events


def test_without_a_key_the_agent_says_so(ask, services, models):
    object.__setattr__(services, "web", None)
    assert "not set up" in ask("News?", selectedAgent="research")[-1][1]["answer"]
    assert models.calls == []


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1", "10.0.0.5", "172.16.0.1", "192.168.1.1", "169.254.169.254", "100.64.0.1", "0.0.0.0",
        "224.0.0.1", "::1", "fe80::1", "fc00::1", "::ffff:127.0.0.1", "::ffff:10.0.0.1", "2002:7f00:1::",
        "64:ff9b::a00:1",
    ],
)  # fmt: skip
def test_private_addresses_are_not_public(address):
    assert not is_public(address)


def test_public_addresses_are_public():
    assert is_public("93.184.215.14")
    assert is_public("2606:4700:4700::1111")


@pytest.fixture
def dns(monkeypatch):
    names = {"good.example": ["93.184.215.14"], "evil.example": ["93.184.215.14", "127.0.0.1"]}

    async def resolve(host, port):
        return names.get(host, [host])

    monkeypatch.setattr(web, "resolve", resolve)


def reader(handler, *domains) -> PageReader:
    return PageReader(domains, httpx.MockTransport(handler))


@pytest.mark.anyio
async def test_the_connection_goes_to_the_checked_address(dns):
    def page(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "93.184.215.14"
        assert request.headers["Host"] == "good.example"
        assert request.extensions["sni_hostname"] == "good.example"
        return httpx.Response(200, html="<script>x()</script><h1>Title</h1><p>Some  text</p>")

    assert await reader(page).read("https://good.example/a") == "Title\nSome text"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/", "http://169.254.169.254/latest/meta-data", "https://evil.example/",
        "file:///etc/passwd", "ftp://good.example/", "http://good.example:8080/", "http://user:pw@good.example/",
        "http://[::1]/",
    ],
)  # fmt: skip
async def test_other_addresses_are_never_contacted(dns, url):
    def fail(request):
        raise AssertionError("contacted")

    with pytest.raises(WebError):
        await reader(fail).read(url)


@pytest.mark.anyio
async def test_redirects_are_checked_too(dns):
    def redirect(request):
        assert request.url.host == "93.184.215.14"
        return httpx.Response(302, headers={"Location": "http://127.0.0.1/admin"})

    with pytest.raises(WebError, match="Not a public address"):
        await reader(redirect).read("https://good.example/")


@pytest.mark.anyio
async def test_size_type_and_domain_are_limited(dns):
    big = reader(lambda r: httpx.Response(200, text="x" * 3_000_000))
    assert len(await big.read("https://good.example/")) == web.MAX_BYTES
    with pytest.raises(WebError, match="Not a text page"):
        await reader(lambda r: httpx.Response(200, content=b"1", headers={"Content-Type": "image/png"})).read(
            "https://good.example/"
        )
    with pytest.raises(WebError, match="Domain not allowed"):
        await reader(lambda r: httpx.Response(200, text="x"), "wikipedia.org").read("https://good.example/")


def test_html_without_closing_tags_does_not_break():
    assert html_to_text("<p>One<p>Two<br>Three") == "One\nTwo\nThree"
