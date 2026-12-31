"""Several agents work on one message, one after another. Each one gets what the others have finished.

This is real teamwork, not one model that plays several roles: every step is its own model call with its own
instructions and its own model setting. What a step has finished is saved, so a task can go on after a failure.
"""

import logging
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import NamedTuple

from langgraph.runtime import Runtime

from app import prompts
from app.agents import knowledge, planning, research
from app.agents.simple import write_code
from app.continuation import is_going_on
from app.contracts import (
    AgentName,
    Citation,
    CitationsEvent,
    SourcesEvent,
    StageEvent,
    StepResult,
    TokenEvent,
    WebSource,
)
from app.guardrails import as_data
from app.llm import Usage, usage_var
from app.metrics import STEPS
from app.state import FinishedStep, Services, TurnState, conversation, emit, stream_answer

log = logging.getLogger("app.team")

HANDOVER_CHARS = 16_000  # per step
NO_REQUIREMENTS = (
    "I couldn't find any requirements in the attached documents, so there is nothing to build yet."
)


class Output(NamedTuple):
    """What an agent hands over to the next ones."""

    text: str
    citations: Sequence[Citation] = ()
    sources: Sequence[WebSource] = ()
    numbers: int = 0  # how many [1], [2], ... this step has used up
    stop: bool = False  # without this result, the next agents have nothing to work with


def _builds(state: TurnState) -> bool:
    return AgentName.CODING.value in state["team"]


def _finished(state: TurnState) -> list[FinishedStep]:
    return state.get("finished", [])


def _handover(state: TurnState, task: str) -> str:
    """The question for an agent: what the others have found, the user's words, and what to do now."""
    blocks = [as_data(step["text"][:HANDOVER_CHARS], result_of=step["agent"]) for step in _finished(state)]
    return "\n".join([*blocks, f"\nThe user's request: {state['message']}\n\n{task}"])


def heading(state: TurnState, agent: AgentName) -> str:
    return f"## {_title(state, agent)}\n\n"


def _title(state: TurnState, agent: AgentName) -> str:
    if agent == AgentName.KNOWLEDGE:
        return "Requirements" if _builds(state) else "From your documents"
    return {AgentName.RESEARCH: "Research", AgentName.PLANNING: "Plan", AgentName.CODING: "Code"}[agent]


async def _knowledge(state: TurnState, services: Services) -> Output:
    if not _builds(state):
        text, chunks = await knowledge.answer(state, services)
        return Output(text, knowledge.cited(text, chunks), numbers=len(chunks))
    chunks = await knowledge.requirement_passages(state, services)
    if not chunks:
        emit(TokenEvent(text=NO_REQUIREMENTS))
        return Output(NO_REQUIREMENTS, stop=True)
    question = f"{knowledge.passages(chunks)}\n\nThe user's request: {state['message']}"
    messages = conversation(state, prompts.REQUIREMENTS, question)
    text = await knowledge.stream_with_sources(services, "knowledge", messages, range(1, len(chunks) + 1))
    return Output(text, knowledge.cited(text, chunks), numbers=len(chunks))


async def _research(state: TurnState, services: Services) -> Output:
    # The search queries come from the user's message only. Text from private documents never goes to a search service.
    first = 1 + sum(step["numbers"] for step in _finished(state))
    text, results = await research.answer(state, services, first)
    return Output(text, sources=research.used_sources(text, results, first), numbers=len(results))


async def _planning(state: TurnState, services: Services) -> Output:
    facts = await planning.collect_facts(state, services)
    if _builds(state):
        instructions, task = prompts.BUILD_PLAN, "Plan how to build this."
    else:
        instructions, task = prompts.PLANNING, "Make the plan. Base it on the results above."
    question = "\n".join([*facts, _handover(state, task)])
    return Output(await stream_answer(services, "planning", conversation(state, instructions, question)))


async def _coding(state: TurnState, services: Services) -> Output:
    question = _handover(
        state, "Write the code. Follow the plan and the requirements above, if there are any."
    )
    return Output(await write_code(services, conversation(state, prompts.CODING, question)))


_STEPS: dict[AgentName, Callable[[TurnState, Services], Awaitable[Output]]] = {
    AgentName.KNOWLEDGE: _knowledge,
    AgentName.RESEARCH: _research,
    AgentName.PLANNING: _planning,
    AgentName.CODING: _coding,
}


async def step(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    """Runs the next agent of the team and saves its result."""
    finished = _finished(state)
    agent = next_agent(state)
    usage = usage_var.get(None) or Usage()
    tokens = usage.input_tokens, usage.output_tokens
    started = datetime.now(UTC)

    def result(error: str | None = None) -> StepResult:
        done = StepResult(
            id=f"{state.get('task_id', 'task')}-{len(finished) + 1}",
            agent=agent,
            status="failed" if error else "completed",
            uses=[AgentName(earlier["agent"]) for earlier in finished],
            started_at=started,
            finished_at=datetime.now(UTC),
            input_tokens=usage.input_tokens - tokens[0],
            output_tokens=usage.output_tokens - tokens[1],
            error=error,
        )
        STEPS.labels(agent.value, done.status).observe((done.finished_at - started).total_seconds())
        log.info("Step %s %s", done.id, done.status, extra={"agent": agent.value, "stepError": error})
        return done

    emit(StageEvent(agent=agent, status="started"))
    if not is_going_on():
        emit(TokenEvent(text=heading(state, agent)))
    try:
        output = await _STEPS[agent](state, runtime.context)
    except Exception as error:
        emit(StageEvent(agent=agent, status="failed", result=result(type(error).__name__)))
        raise
    emit(TokenEvent(text="\n\n"))
    if output.citations:
        emit(CitationsEvent(citations=list(output.citations)))
    if output.sources:
        emit(SourcesEvent(sources=list(output.sources)))
    done = result()
    emit(StageEvent(agent=agent, status="completed", result=done))
    record: FinishedStep = {
        "agent": agent.value,
        "text": output.text,
        "numbers": output.numbers,
        "citations": [citation.model_dump() for citation in output.citations],
        "sources": [source.model_dump() for source in output.sources],
        "result": done.model_dump(mode="json"),
    }
    changes: TurnState = {"finished": [*finished, record]}
    if output.stop:
        changes["team"] = state["team"][: len(finished) + 1]
    return changes


def next_agent(state: TurnState) -> AgentName:
    return AgentName(state["team"][len(_finished(state))])


def is_finished(state: TurnState) -> bool:
    return len(_finished(state)) >= len(state["team"])
