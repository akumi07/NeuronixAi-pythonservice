"""The agent graph: check the message, choose an agent, let it answer."""

import asyncio
import logging

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from app import guardrails
from app.agents import simple, team
from app.agents.knowledge import knowledge
from app.agents.planning import planning
from app.agents.research import research
from app.contracts import AgentName, RouteEvent, TokenEvent
from app.llm import AiUnavailable
from app.metrics import GUARDRAILS
from app.routing import Route, choose_route, without_inline_text
from app.state import Services, TurnState, emit, history_of

log = logging.getLogger("app.graph")


async def triage(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    """Checks the message and chooses the agents at the same time, so the answer starts sooner."""
    # Only the request itself: "summarise this: ..." may quote such words.
    if guardrails.asks_for_instructions(without_inline_text(state["message"])):
        GUARDRAILS.labels("asks_for_instructions").inc()
        return {"refusal": guardrails.REFUSED_INSTRUCTIONS}
    harmful, chosen = await asyncio.gather(
        _is_harmful(state["message"], runtime.context), _route(state, runtime.context)
    )
    if harmful:
        GUARDRAILS.labels("harmful").inc()
        return {"refusal": guardrails.REFUSED_HARMFUL}
    emit(RouteEvent(agent=chosen.agent, route_reason=chosen.reason, team=chosen.team))
    return {
        "agent": chosen.agent.value,
        "route_reason": chosen.reason,
        "team": [agent.value for agent in chosen.team],
        "finished": [],
    }


async def _is_harmful(message: str, services: Services) -> bool:
    try:
        return await services.models.is_harmful(message)
    except AiUnavailable as error:
        # The models refuse harmful requests themselves, so chat goes on without this extra check.
        log.warning("Moderation is not available: %s", error)
        return False


async def _route(state: TurnState, services: Services) -> Route:
    selected = state.get("selected_agent")
    return await choose_route(
        services.models,
        state["message"],
        AgentName(selected) if selected else None,
        bool(state.get("document_ids")),
        history_of(state),
    )


async def refuse(state: TurnState) -> TurnState:
    log.info("Message refused")
    emit(RouteEvent(agent=AgentName.GENERAL, route_reason="This request can't be answered."))
    emit(TokenEvent(text=state["refusal"]))
    return {}


AGENTS = {
    "general": simple.general,
    "planning": planning,
    "coding": simple.coding,
    "knowledge": knowledge,
    "research": research,
}


def _next(state: TurnState) -> str:
    if state.get("refusal"):
        return "refuse"
    return "team" if state["team"] else state["agent"]


def build_graph(checkpoints: BaseCheckpointSaver | None = None):
    graph = StateGraph(TurnState, context_schema=Services)
    graph.add_node("triage", triage)
    graph.add_node("refuse", refuse)
    graph.add_edge(START, "triage")
    graph.add_edge("refuse", END)
    for name, agent in AGENTS.items():
        graph.add_node(name, agent)
        graph.add_edge(name, END)
    graph.add_conditional_edges("triage", _next, [*AGENTS, "team", "refuse"])
    # One round per agent of the team. It ends, because every round finishes one of at most four steps.
    graph.add_node("team", team.step)
    graph.add_conditional_edges("team", lambda s: END if team.is_finished(s) else "team", ["team", END])
    return graph.compile(checkpointer=checkpoints)
