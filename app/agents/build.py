"""From a requirements document to code: Knowledge, then Planning, then Coding."""

from collections.abc import Awaitable, Callable
from functools import wraps

from langgraph.runtime import Runtime

from app import prompts
from app.agents.knowledge import cited, find, passages
from app.contracts import AgentName, CitationsEvent, RetrievedChunk, StageEvent, TokenEvent
from app.guardrails import as_data
from app.state import Services, TurnState, conversation, emit, stream_answer

QUERIES = (
    "functional requirements and features",
    "user roles, screens and workflows",
    "data, inputs, outputs and business rules",
    "technology, architecture, security and performance requirements",
)
PER_QUERY = 10
MAX_PASSAGES = 24
NO_REQUIREMENTS = (
    "I couldn't find any requirements in the attached documents, so there is nothing to build yet."
)

Step = Callable[[TurnState, Runtime[Services]], Awaitable[TurnState]]


def stage(agent: AgentName, title: str) -> Callable[[Step], Step]:
    """Tells the user when a stage starts and ends, and gives its text a heading."""

    def decorate(step: Step) -> Step:
        @wraps(step)
        async def run(state: TurnState, runtime: Runtime[Services]) -> TurnState:
            emit(StageEvent(agent=agent, status="started"))
            emit(TokenEvent(text=f"## {title}\n\n"))
            result = await step(state, runtime)
            emit(TokenEvent(text="\n\n"))
            emit(StageEvent(agent=agent, status="completed"))
            return result

        return run

    return decorate


@stage(AgentName.KNOWLEDGE, "Requirements")
async def requirements(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    chunks = await _requirement_passages(state, runtime.context)
    if not chunks:
        emit(TokenEvent(text=NO_REQUIREMENTS))
        return {"requirements": ""}
    question = f"{passages(chunks)}\n\nThe user's request: {state['message']}"
    text = await stream_answer(
        runtime.context, "knowledge", conversation(state, prompts.REQUIREMENTS, question)
    )
    emit(CitationsEvent(citations=cited(text, chunks)))
    return {"requirements": text}


@stage(AgentName.PLANNING, "Plan")
async def plan(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    question = (
        f"{as_data(state['requirements'], content='requirements')}\n\n"
        f"The user's request: {state['message']}\n\nPlan how to build this."
    )
    return {
        "plan": await stream_answer(
            runtime.context, "planning", conversation(state, prompts.BUILD_PLAN, question)
        )
    }


@stage(AgentName.CODING, "Code")
async def code(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    question = (
        f"{as_data(state['requirements'], content='requirements')}\n"
        f"{as_data(state['plan'], content='plan')}\n\n"
        f"The user's request: {state['message']}\n\nWrite the code for this plan."
    )
    await stream_answer(runtime.context, "coding", conversation(state, prompts.CODING, question))
    return {}


async def _requirement_passages(state: TurnState, services: Services) -> list[RetrievedChunk]:
    """Searches from several angles, because one query would miss parts of the document."""
    found: dict[int, RetrievedChunk] = {}
    for query in (state["message"][:1000], *QUERIES):
        for chunk in await find(state, services, query, PER_QUERY):
            found.setdefault(chunk.chunk_id, chunk)
    best = sorted(found.values(), key=lambda c: c.score, reverse=True)[:MAX_PASSAGES]
    return sorted(best, key=lambda c: (c.document_id, c.page, c.chunk_id))
