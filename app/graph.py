"""The agent graph: check the message, choose an agent, let it answer."""

import logging

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from app import guardrails
from app.agents import build, simple
from app.agents.knowledge import knowledge
from app.agents.planning import planning
from app.agents.research import research
from app.contracts import AgentName, RouteEvent, TokenEvent
from app.llm import AiUnavailable
from app.metrics import GUARDRAILS
from app.routing import choose_route
from app.state import AGENT_NAMES, Services, TurnState, emit, history_of

log = logging.getLogger("app.graph")


async def guard(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    message = state["message"]
    if guardrails.asks_for_instructions(message):
        GUARDRAILS.labels("asks_for_instructions").inc()
        return {"refusal": guardrails.REFUSED_INSTRUCTIONS}
    try:
        if await runtime.context.models.is_harmful(message):
            GUARDRAILS.labels("harmful").inc()
            return {"refusal": guardrails.REFUSED_HARMFUL}
    except AiUnavailable as error:
        # The models refuse harmful requests themselves, so chat goes on without this extra check.
        log.warning("Moderation is not available: %s", error)
    return {}


async def refuse(state: TurnState) -> TurnState:
    log.info("Message refused")
    emit(RouteEvent(agent=AgentName.GENERAL, route_reason="This request can't be answered."))
    emit(TokenEvent(text=state["refusal"]))
    return {}


async def route(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    selected = state.get("selected_agent")
    chosen = await choose_route(
        runtime.context.models,
        state["message"],
        AgentName(selected) if selected else None,
        bool(state.get("document_ids")),
        history_of(state),
    )
    agent = AgentName.CODING if chosen.build_from_documents else chosen.agent
    emit(RouteEvent(agent=agent, route_reason=chosen.reason))
    return {
        "agent": agent.value,
        "route_reason": chosen.reason,
        "build": chosen.build_from_documents,
    }


AGENTS = {
    "general": simple.general,
    "planning": planning,
    "coding": simple.coding,
    "knowledge": knowledge,
    "research": research,
}


def build_graph(checkpoints: BaseCheckpointSaver | None = None):
    graph = StateGraph(TurnState, context_schema=Services)
    graph.add_node("guard", guard)
    graph.add_node("refuse", refuse)
    graph.add_node("route", route)
    graph.add_edge(START, "guard")
    graph.add_conditional_edges(
        "guard", lambda s: "refuse" if s.get("refusal") else "route", ["refuse", "route"]
    )
    graph.add_edge("refuse", END)
    for name, agent in AGENTS.items():
        graph.add_node(name, agent)
        graph.add_edge(name, END)
    graph.add_conditional_edges(
        "route", lambda s: "requirements" if s["build"] else s["agent"], [*AGENT_NAMES, "requirements"]
    )
    # From a requirements document to code.
    graph.add_node("requirements", build.requirements)
    graph.add_node("plan", build.plan)
    graph.add_node("code", build.code)
    graph.add_conditional_edges("requirements", lambda s: "plan" if s["requirements"] else END, ["plan", END])
    graph.add_edge("plan", "code")
    graph.add_edge("code", END)
    return graph.compile(checkpointer=checkpoints)
