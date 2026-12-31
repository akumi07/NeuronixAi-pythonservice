"""The agent graph: check the message, choose an agent, let it answer."""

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
from app.routing import choose_route
from app.state import Services, TurnState, emit, history_of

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
    emit(RouteEvent(agent=chosen.agent, route_reason=chosen.reason, team=chosen.team))
    return {
        "agent": chosen.agent.value,
        "route_reason": chosen.reason,
        "team": [agent.value for agent in chosen.team],
        "finished": [],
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
    graph.add_conditional_edges("route", lambda s: "team" if s["team"] else s["agent"], [*AGENTS, "team"])
    # One round per agent of the team. It ends, because every round finishes one of at most four steps.
    graph.add_node("team", team.step)
    graph.add_conditional_edges("team", lambda s: END if team.is_finished(s) else "team", ["team", END])
    return graph.compile(checkpointer=checkpoints)
