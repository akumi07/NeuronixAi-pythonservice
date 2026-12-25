"""Agents that answer with one model call."""

from langgraph.runtime import Runtime

from app import prompts
from app.state import Services, TurnState, conversation, stream_answer


async def general(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    await stream_answer(runtime.context, "general", conversation(state, prompts.GENERAL))
    return {}


async def planning(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    await stream_answer(runtime.context, "planning", conversation(state, prompts.PLANNING))
    return {}


async def coding(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    await stream_answer(runtime.context, "coding", conversation(state, prompts.CODING))
    return {}
