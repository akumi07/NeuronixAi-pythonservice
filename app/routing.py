"""Decides which agent answers."""

import logging
import re
import time

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app import prompts
from app.contracts import AgentName, HistoryMessage
from app.llm import AiUnavailable, Models
from app.metrics import ROUTES, ROUTING

log = logging.getLogger("app.routing")

_CONTEXT_MESSAGES = 4  # enough to understand "and now in Java"
_CONTEXT_CHARS = 500

_KEYWORDS: list[tuple[AgentName, str]] = [
    (
        AgentName.KNOWLEDGE,
        r"(my|this|the|these|attached|uploaded) (documents?|pdfs?|files?|contract|handbook)",
    ),
    (
        AgentName.CODING,
        (
            r"code|function|bug|python|java|javascript|typescript|react|sql|regex|script|api|"
            r"compile|algorithm|unit tests?|dockerfile|stack ?trace"
        ),
    ),
    (AgentName.PLANNING, r"plan|roadmap|schedule|milestones?|step[- ]by[- ]step|break .* down"),
    (
        AgentName.RESEARCH,
        r"latest|news|research|search|current(ly)?|today'?s|recent(ly)?|sources|find articles",
    ),
]
_BUILD = re.compile(r"\b(build|implement|create|develop|code)\b", re.IGNORECASE)


class Route(BaseModel):
    agent: AgentName
    reason: str
    build_from_documents: bool = False


def keyword_route(message: str, has_documents: bool) -> Route:
    """Used when the model cannot decide."""
    agent = next(
        (a for a, words in _KEYWORDS if re.search(rf"\b({words})\b", message, re.IGNORECASE)),
        AgentName.KNOWLEDGE if has_documents else AgentName.GENERAL,
    )
    build = has_documents and agent == AgentName.KNOWLEDGE and bool(_BUILD.search(message))
    return Route(agent=agent, reason="Chosen by keywords in your message.", build_from_documents=build)


async def choose_route(
    models: Models,
    message: str,
    selected: AgentName | None,
    has_documents: bool,
    history: list[HistoryMessage],
) -> Route:
    """The user's choice always wins. A chosen coding agent may still build from attached documents."""
    started = time.perf_counter()
    if selected and not (selected == AgentName.CODING and has_documents):
        route, source = Route(agent=selected, reason="You chose this agent."), "user"
    else:
        try:
            route, source = await _ask_model(models, message, has_documents, history), "model"
        except AiUnavailable as error:
            log.warning("Router model failed (%s), using keywords", error)
            route, source = keyword_route(message, has_documents), "keywords"
        if selected:
            route.agent, route.reason = selected, "You chose this agent."
        route.build_from_documents = route.build_from_documents and has_documents
    seconds = time.perf_counter() - started
    ROUTES.labels(route.agent.value, source).inc()
    ROUTING.observe(seconds)
    log.info(
        "Routed to %s",
        route.agent.value,
        extra={
            "agent": route.agent.value,
            "routedBy": source,
            "buildFromDocuments": route.build_from_documents,
            "routingMs": round(seconds * 1000),
        },
    )
    return route


async def _ask_model(
    models: Models, message: str, has_documents: bool, history: list[HistoryMessage]
) -> Route:
    context = "\n".join(f"{m.role}: {m.content[:_CONTEXT_CHARS]}" for m in history[-_CONTEXT_MESSAGES:])
    question = (
        f"Documents attached: {'yes' if has_documents else 'no'}\n"
        f"Conversation so far:\n{context or '(none)'}\n\nLatest message:\n{message}"
    )
    return await models.parse("router", [SystemMessage(prompts.ROUTER), HumanMessage(question)], Route)
