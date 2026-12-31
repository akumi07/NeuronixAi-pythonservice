"""Decides which agent answers, or which agents work on the message one after another.

The model only suggests. `decide` applies the rules in code, so an odd suggestion can't start a team that makes no
sense, or send someone to the knowledge agent who has no documents.
"""

import logging
import re
import time
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app import prompts
from app.contracts import AgentName, HistoryMessage
from app.llm import AiUnavailable, Models
from app.metrics import ROUTES, ROUTING

log = logging.getLogger("app.routing")

# Every agent works with what the ones before it have found, so this order is always the right one.
TEAM_ORDER = [AgentName.KNOWLEDGE, AgentName.RESEARCH, AgentName.PLANNING, AgentName.CODING]
CHOSEN_BY_USER = "You chose this agent."
UNSURE = " If this isn't what you meant, you can choose an agent yourself."

_CONTEXT_MESSAGES = 4  # enough to understand "and now in Java"
_CONTEXT_CHARS = 500
_INLINE_CHARS = 60  # shorter quotes are part of the request itself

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
_THEN_CODE = re.compile(
    r"\b(and|then)\b.{0,30}\b(code( it)?|(write|implement|build|develop)\b.{0,40}"
    r"\b(code|function|script|program|app|api|class|it))\b",
    re.IGNORECASE | re.DOTALL,
)
_FENCE = re.compile(r"```.*?(```|\Z)", re.DOTALL)
_QUOTE = re.compile(rf'"[^"]{{{_INLINE_CHARS},}}"|“[^”]{{{_INLINE_CHARS},}}”', re.DOTALL)
_AFTER_COLON = re.compile(rf"(?<=:)\s+\S.{{{_INLINE_CHARS},}}\Z", re.DOTALL)
_AFTER_GAP = re.compile(rf"\n\s*\n\s*\S.{{{_INLINE_CHARS},}}\Z", re.DOTALL)


class RouterAnswer(BaseModel):
    """What the model answers."""

    agents: list[AgentName] = Field(
        description="The one best agent, or several that must work one after another"
    )
    needs_documents: bool = Field(description="True only if the answer is in the user's attached files")
    sure: bool = Field(description="False if the request is ambiguous")
    reason: str


class Route(BaseModel):
    agent: AgentName  # who gives the (last part of the) answer
    team: list[AgentName] = []  # everyone who works on it, in order; empty if one agent answers alone
    reason: str


def without_inline_text(message: str) -> str:
    """The request itself, without the text that it is about ("Summarise this: ...")."""
    for text in (_FENCE, _QUOTE, _AFTER_COLON, _AFTER_GAP):
        message = text.sub(" ", message)
    return message.strip()


def has_inline_text(message: str) -> bool:
    return len(message) - len(without_inline_text(message)) >= _INLINE_CHARS


def decide(answer: RouterAnswer, message: str, has_documents: bool) -> Route:
    """Turns the model's suggestion into a route that can work."""
    agents = set(answer.agents)
    if len(agents) > 1:
        agents.discard(AgentName.GENERAL)  # it has nothing to add to the work of specialists
    if AgentName.KNOWLEDGE in agents and not has_documents:
        others = agents - {AgentName.KNOWLEDGE}
        # Alone and really about files: the knowledge agent explains how to attach them.
        if others or not answer.needs_documents or has_inline_text(message):
            agents = others or {AgentName.GENERAL}
    if {AgentName.KNOWLEDGE, AgentName.CODING} <= agents:
        agents.add(AgentName.PLANNING)  # code from a document needs a plan in between
    team = [agent for agent in TEAM_ORDER if agent in agents]
    reason = answer.reason.strip() + ("" if answer.sure else UNSURE)
    if len(team) > 1:
        return Route(agent=team[-1], team=team, reason=reason)
    return Route(agent=team[0] if team else AgentName.GENERAL, reason=reason)


def keyword_route(message: str, has_documents: bool) -> Route:
    """Used when the model cannot decide."""
    request = without_inline_text(message)
    found = [a for a, words in _KEYWORDS if re.search(rf"\b({words})\b", request, re.IGNORECASE)]
    if found:
        agents = [found[0]]
    else:
        agents = [
            AgentName.KNOWLEDGE if has_documents and not has_inline_text(message) else AgentName.GENERAL
        ]
    if has_documents and agents == [AgentName.KNOWLEDGE] and _BUILD.search(request):
        agents.append(AgentName.CODING)
    elif AgentName.PLANNING in found and _THEN_CODE.search(request):
        agents = [AgentName.PLANNING, AgentName.CODING]
    answer = RouterAnswer(
        agents=agents, needs_documents=True, sure=True, reason="Chosen by keywords in your message."
    )
    return decide(answer, message, has_documents)


async def choose_route(
    models: Models,
    message: str,
    selected: AgentName | None,
    has_documents: bool,
    history: list[HistoryMessage],
) -> Route:
    """The user's choice always wins. A chosen coding agent may still build from attached documents."""
    started = time.perf_counter()
    source: Literal["user", "model", "keywords"] = "user"
    route = Route(agent=selected or AgentName.GENERAL, reason=CHOSEN_BY_USER)
    if selected is None or (selected == AgentName.CODING and has_documents):
        try:
            suggested, source = await ask_model(models, message, has_documents, history), "model"
        except AiUnavailable as error:
            log.warning("Router model failed (%s), using keywords", error)
            suggested, source = keyword_route(message, has_documents), "keywords"
        if selected is None:
            route = suggested
        elif AgentName.KNOWLEDGE in suggested.team and suggested.agent == selected:
            route.team = suggested.team
    seconds = time.perf_counter() - started
    ROUTES.labels(route.agent.value, source).inc()
    ROUTING.observe(seconds)
    log.info(
        "Routed to %s",
        route.agent.value,
        extra={
            "agent": route.agent.value,
            "routedBy": source,
            "team": [agent.value for agent in route.team],
            "routingMs": round(seconds * 1000),
        },
    )
    return route


async def ask_model(
    models: Models, message: str, has_documents: bool, history: list[HistoryMessage]
) -> Route:
    context = "\n".join(f"{m.role}: {m.content[:_CONTEXT_CHARS]}" for m in history[-_CONTEXT_MESSAGES:])
    question = (
        f"Documents attached: {'yes' if has_documents else 'no'}\n"
        f"Conversation so far:\n{context or '(none)'}\n\nLatest message:\n{message}"
    )
    answer = await models.parse(
        "router", [SystemMessage(prompts.ROUTER), HumanMessage(question)], RouterAnswer
    )
    return decide(answer, message, has_documents)
