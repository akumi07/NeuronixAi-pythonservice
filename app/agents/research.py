"""Searches the web, reads the best pages and answers with sources."""

import asyncio
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from pydantic import BaseModel

from app import prompts
from app.contracts import SourcesEvent, TokenEvent, ToolEvent, WebSource
from app.guardrails import as_data
from app.llm import AiUnavailable
from app.state import Services, TurnState, conversation, emit, history_of, stream_answer
from app.web import SearchResult, WebError, WebSearch

log = logging.getLogger("app.research")

MAX_QUERIES = 3
MAX_SOURCES = 8
PAGES_TO_READ = 3
PAGE_CHARS = 6000

NOT_SET_UP = "Web search is not set up on this server, so I can't research this."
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
    if not results:
        emit(TokenEvent(text=NOTHING_FOUND))
        return NOTHING_FOUND, []
    texts = await _read_best(services.web, results)
    material = "\n".join(
        as_data(text, source=number, address=result.url.replace('"', "%22"))
        for number, (result, text) in enumerate(zip(results, texts, strict=True), first)
    )
    question = f"{material}\n\nQuestion: {state['message']}"
    return await stream_answer(services, "research", conversation(state, prompts.RESEARCH, question)), results


def used_sources(text: str, results: list[SearchResult], first: int = 1) -> list[WebSource]:
    """Only the pages that the answer refers to."""
    used = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", text) for n in re.findall(r"\d+", group)}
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
        return [state["message"][:300]]
    return [query[:300] for query in plan.queries[:MAX_QUERIES] if query.strip()] or [state["message"][:300]]


async def _search(web: WebSearch, queries: list[str]) -> list[SearchResult]:
    """The results of all queries, each address once, best results first."""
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
    found: dict[str, SearchResult] = {}
    for rank in range(max(map(len, lists), default=0)):
        for results in lists:
            if rank < len(results) and results[rank].url.startswith(("https://", "http://")):
                found.setdefault(results[rank].url, results[rank])
    return list(found.values())[:MAX_SOURCES]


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
