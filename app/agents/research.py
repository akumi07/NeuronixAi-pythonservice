"""Searches the web, reads the best pages and answers with sources."""

import asyncio
import logging
import re
from collections import Counter
from urllib.parse import parse_qsl, urlencode, urlsplit

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from pydantic import BaseModel

from app import prompts
from app.agents.knowledge import stream_with_sources
from app.checks import numbers_in
from app.contracts import SourcesEvent, TokenEvent, ToolEvent, WebSource
from app.guardrails import as_data, without_secrets
from app.llm import AiUnavailable
from app.state import Services, TurnState, conversation, emit, history_of
from app.web import SearchResult, WebError, WebSearch

log = logging.getLogger("app.research")

MAX_QUERIES = 3
MAX_SOURCES = 8
PER_SITE = 3
PAGES_TO_READ = 3
PAGE_CHARS = 6000
_TRACKING = frozenset({"gclid", "fbclid", "ref"})

NOT_SET_UP = "Web search is not set up on this server, so I can't research this."
SEARCH_DOWN = "The web search is not working right now, so I can't research this. Please try again later."
NOTHING_FOUND = "I couldn't find anything useful on the web about this."


class SearchPlan(BaseModel):
    queries: list[str]


async def research(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    text, results = await answer(state, runtime.context)
    emit(SourcesEvent(sources=used_sources(text, results)))
    return {}


async def answer(state: TurnState, services: Services, first: int = 1) -> tuple[str, list[SearchResult]]:
    """Answers from web pages, which are numbered from `first` on, or says why that is not possible."""
    if services.web is None:
        emit(TokenEvent(text=NOT_SET_UP))
        return NOT_SET_UP, []
    results = await _search(services.web, await _queries(state, services))
    if results is None:
        emit(TokenEvent(text=SEARCH_DOWN))
        return SEARCH_DOWN, []
    if not results:
        emit(TokenEvent(text=NOTHING_FOUND))
        return NOTHING_FOUND, []
    texts = await _read_best(services.web, results)
    material = "\n".join(
        _source(number, result, text)
        for number, (result, text) in enumerate(zip(results, texts, strict=True), first)
    )
    question = f"{material}\n\nQuestion: {state['message']}"
    messages = conversation(state, prompts.RESEARCH, question)
    known = range(first, first + len(results))
    return await stream_with_sources(services, "research", messages, known), results


def _source(number: int, result: SearchResult, text: str) -> str:
    details = {"address": result.url.replace('"', "%22")}
    if re.fullmatch(r"[\w ,:+-]{4,40}", result.published):
        details["published"] = result.published
    if text == result.text:
        details["summary"] = "yes"  # the page itself was not read
    return as_data(text, source=number, **details)


def used_sources(text: str, results: list[SearchResult], first: int = 1) -> list[WebSource]:
    """Only the pages that the answer refers to."""
    used = numbers_in(text)
    return [
        WebSource(number=number, title=result.title, url=result.url)
        for number, result in enumerate(results, first)
        if number in used
    ]


async def _queries(state: TurnState, services: Services) -> list[str]:
    earlier = "\n".join(f"{m.role}: {m.content[:500]}" for m in history_of(state)[-4:])
    messages = [
        SystemMessage(prompts.SEARCH_QUERIES),
        HumanMessage(f"Conversation:\n{earlier or '(none)'}\n\nLatest message:\n{state['message']}"),
    ]
    try:
        plan = await services.models.parse("router", messages, SearchPlan)
    except AiUnavailable:
        plan = SearchPlan(queries=[])
    queries = [query for query in plan.queries[:MAX_QUERIES] if query.strip()] or [state["message"]]
    return [without_secrets(query)[:300] for query in queries]


async def _search(web: WebSearch, queries: list[str]) -> list[SearchResult] | None:
    """The results of all queries, each address once, best results first. None if no search worked."""
    emit(ToolEvent(name="web search", status="started"))
    answers = await asyncio.gather(*(web.search(query) for query in queries), return_exceptions=True)
    lists = []
    for answer in answers:
        if isinstance(answer, WebError):
            log.warning("%s", answer)
        elif isinstance(answer, BaseException):
            raise answer
        else:
            lists.append(answer)
    emit(ToolEvent(name="web search", status="completed" if lists else "failed"))
    return _best(lists) if lists else None


def _best(lists: list[list[SearchResult]]) -> list[SearchResult]:
    """Each page once, and not everything from one website, so the answer rests on several sources."""
    found: dict[str, SearchResult] = {}
    per_site: Counter[str] = Counter()
    for rank in range(max(map(len, lists), default=0)):
        for result in (results[rank] for results in lists if rank < len(results)):
            page, site = _page_key(result.url)
            if page and page not in found and per_site[site] < PER_SITE:
                found[page] = result
                per_site[site] += 1
    return list(found.values())[:MAX_SOURCES]


def _page_key(url: str) -> tuple[str, str]:
    """The same for addresses that differ only in tracking or "www". Empty if it is not a web address."""
    try:
        parts = urlsplit(url)
        site = (parts.hostname or "").removeprefix("www.")
    except ValueError:
        return "", ""
    if parts.scheme not in ("http", "https") or not site:
        return "", ""
    query = [(k, v) for k, v in parse_qsl(parts.query) if not k.startswith("utm_") and k not in _TRACKING]
    return f"{site}{parts.path.rstrip('/')}?{urlencode(query)}", site


async def _read_best(web: WebSearch, results: list[SearchResult]) -> list[str]:
    """Full text for the first results. The short text from the search is used where a page cannot be read."""

    async def read(result: SearchResult) -> str:
        try:
            return (await web.read(result.url))[:PAGE_CHARS] or result.text
        except WebError as error:
            log.info("Page skipped: %s", error)
            return result.text

    emit(ToolEvent(name="read pages", status="started"))
    texts = await asyncio.gather(*(read(result) for result in results[:PAGES_TO_READ]))
    emit(ToolEvent(name="read pages", status="completed"))
    return [*texts, *(result.text for result in results[PAGES_TO_READ:])]
