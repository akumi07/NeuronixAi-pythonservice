"""What the graph remembers during a turn, and what its steps can use."""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.config import get_stream_writer

from app import prompts
from app.continuation import go_on_from, take_unfinished
from app.contracts import ApiModel, HistoryMessage, TokenEvent
from app.java_client import DocumentSearch
from app.llm import Models, Role
from app.tools import ToolBox
from app.web import WebSearch

HISTORY_CHARS = 24_000  # about 6,000 tokens


class FinishedStep(TypedDict):
    """What one agent of a team has handed over."""

    agent: str
    text: str
    numbers: int
    citations: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    result: dict[str, Any]


class TurnState(TypedDict, total=False):
    """Plain values only (no classes), so it can be saved and read again after an update."""

    task_id: str
    user_id: int
    message: str
    selected_agent: str | None
    document_ids: list[int]
    history: list[dict[str, Any]]
    agent: str
    route_reason: str
    team: list[str]  # empty if one agent answers alone
    finished: list[FinishedStep]
    refusal: str


@dataclass(frozen=True)
class Services:
    """Dependencies of the agents. Tests pass fakes."""

    models: Models
    documents: DocumentSearch
    tools: ToolBox
    web: WebSearch | None  # None: not set up


def emit(event: ApiModel) -> None:
    """Sends an event to whoever reads this turn."""
    get_stream_writer()(event)


def history_of(state: TurnState) -> list[HistoryMessage]:
    return [HistoryMessage.model_validate(m) for m in state.get("history", [])]


def conversation(state: TurnState, instructions: str, question: str | None = None) -> list[AnyMessage]:
    """Instructions, the most recent messages that fit, and the question."""
    recent: list[AnyMessage] = []
    room = HISTORY_CHARS
    for past in reversed(history_of(state)):
        room -= len(past.content)
        if room < 0:
            break
        recent.append(HumanMessage(past.content) if past.role == "user" else AIMessage(past.content))
    return [
        SystemMessage(f"{prompts.COMMON}\n{instructions}\nToday is {datetime.now(UTC):%d %B %Y}."),
        *reversed(recent),
        HumanMessage(question or state["message"]),
    ]


async def stream_answer(services: Services, role: Role, messages: list[AnyMessage]) -> str:
    """Streams an answer to the user and returns all of it, also what was written before an interruption."""
    parts = []
    if before := take_unfinished():
        parts.append(before)
        messages = [*messages, *go_on_from(before)]
    async for text in services.models.stream(role, messages):
        emit(TokenEvent(text=text))
        parts.append(text)
    return "".join(parts)
