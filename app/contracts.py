"""Pydantic models matching backend/docs/contracts/ai-service.yaml.

If you change a model here, change the contract YAML in the same PR (and vice versa).
"""

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class ApiModel(BaseModel):
    """Base for every contract model: camelCase JSON, unknown fields rejected."""

    model_config = ConfigDict(
        alias_generator=to_camel,  # python user_id <-> JSON "userId"
        populate_by_name=True,  # also allow ChatTurnRequest(user_id=...) in Python code
        extra="forbid",  # reject any field that is not in the contract
    )


class AgentName(str, Enum):
    PLANNING = "planning"
    CODING = "coding"
    RESEARCH = "research"
    KNOWLEDGE = "knowledge"
    GENERAL = "general"


# ---------- Java -> Python: POST /internal/v1/chat/turn ----------


class HistoryMessage(ApiModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatTurnRequest(ApiModel):
    request_id: str
    user_id: int
    conversation_id: int
    message: str = Field(min_length=1, max_length=8000)
    selected_agent: AgentName | None = None
    document_ids: list[int] = Field(default_factory=list, max_length=100)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=50)
    resume: bool = False  # go on with the stopped task of this conversation
    # With resume: the text of the part that was not finished. The other fields then describe the original question.
    partial_answer: str | None = Field(default=None, max_length=400_000)


class Citation(ApiModel):
    number: int = Field(ge=1)  # the [1] in the answer
    document_id: int
    page: int = Field(ge=1)
    chunk_id: int
    snippet: str


class WebSource(ApiModel):
    number: int = Field(ge=1)  # the [1] in the answer
    title: str
    url: str


class TokenUsage(ApiModel):
    input_tokens: int
    output_tokens: int


class StepResult(ApiModel):
    """The record of one agent's part in a team task. Contains no text of the user or the agents."""

    id: str
    agent: AgentName
    status: Literal["completed", "failed"]
    uses: list[AgentName] = Field(default_factory=list)  # whose results it was given
    started_at: datetime
    finished_at: datetime
    input_tokens: int
    output_tokens: int
    error: str | None = None  # the kind of error, never its message


class ChatTurnResponse(ApiModel):
    answer: str
    agent: AgentName
    route_reason: str
    citations: list[Citation] = Field(default_factory=list)
    sources: list[WebSource] = Field(default_factory=list)
    stages: list[AgentName] = Field(default_factory=list)
    team: list[AgentName] = Field(default_factory=list)  # who should work on it; empty for one agent
    steps: list[StepResult] = Field(default_factory=list)
    thread_id: str
    status: Literal["completed", "interrupted"]
    usage: TokenUsage = Field(default_factory=lambda: TokenUsage(input_tokens=0, output_tokens=0))


# ---------- Events of POST /internal/v1/chat/stream. The last one is "done" (ChatTurnResponse) or "error". ----------


class RouteEvent(ApiModel):
    agent: AgentName
    route_reason: str
    team: list[AgentName] = Field(default_factory=list)


class ResumeEvent(ApiModel):
    """After a request with a partial answer, before any new text: how much of that text stays."""

    keep: int = Field(ge=0)  # characters of partialAnswer, counted as in Java and JavaScript
    restarted: bool = False  # nothing was saved: the whole task starts again, also its finished steps


class UsageEvent(ApiModel):
    """Tokens of this turn so far. Counts for the user's limit if the turn is stopped."""

    input_tokens: int
    output_tokens: int


class StageEvent(ApiModel):
    """One step of a task that several agents work on."""

    agent: AgentName
    status: Literal["started", "completed", "failed"]
    result: StepResult | None = None  # when it is over


class ToolEvent(ApiModel):
    name: str
    status: Literal["started", "completed", "failed"]


class CitationsEvent(ApiModel):
    """Which passages the text so far refers to. Sent to the user as part of "done"."""

    citations: list[Citation]


class SourcesEvent(ApiModel):
    """Which web pages the answer refers to. Sent to the user as part of "done"."""

    sources: list[WebSource]


class TokenEvent(ApiModel):
    text: str


class ErrorEvent(ApiModel):
    error: str
    message: str


def event_name(event: ApiModel) -> str:
    return _EVENT_NAMES[type(event)]


_EVENT_NAMES: dict[type[ApiModel], str] = {
    RouteEvent: "route",
    ResumeEvent: "resume",
    UsageEvent: "usage",
    StageEvent: "stage",
    ToolEvent: "tool",
    TokenEvent: "token",
    ChatTurnResponse: "done",
    ErrorEvent: "error",
}


# ---------- Python -> Java: POST /internal/v1/rag/retrieve ----------


class RetrieveRequest(ApiModel):
    user_id: int
    document_ids: list[int] = Field(min_length=1, max_length=100)
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class RetrievedChunk(ApiModel):
    chunk_id: int
    document_id: int
    page: int = Field(ge=1)
    text: str
    score: float


class RetrieveResponse(ApiModel):
    chunks: list[RetrievedChunk]


# ---------- Shared error shape (same as the Java backend) ----------


class ErrorResponse(ApiModel):
    timestamp: datetime
    status: int
    error: str
    message: str
    path: str
    field_errors: dict[str, str] | None = None
