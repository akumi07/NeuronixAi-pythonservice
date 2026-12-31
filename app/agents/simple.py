"""Agents that answer with one model call."""

from langchain_core.messages import AnyMessage
from langgraph.runtime import Runtime

from app import prompts
from app.checks import code_note
from app.contracts import TokenEvent
from app.metrics import GUARDRAILS
from app.state import Services, TurnState, conversation, emit, stream_answer


async def general(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    await stream_answer(runtime.context, "general", conversation(state, prompts.GENERAL))
    return {}


async def coding(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    await write_code(runtime.context, conversation(state, prompts.CODING))
    return {}


async def write_code(services: Services, messages: list[AnyMessage]) -> str:
    text = await stream_answer(services, "coding", messages)
    if note := code_note(text):
        GUARDRAILS.labels("invalid_code").inc()
        emit(TokenEvent(text=note))
    return text + note
