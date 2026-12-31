"""Answers from the user's documents, with sources."""

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.runtime import Runtime

from app import prompts
from app.checks import numbers_in, source_note
from app.contracts import Citation, CitationsEvent, RetrievedChunk, TokenEvent
from app.guardrails import as_data
from app.llm import AiUnavailable, Role
from app.metrics import GUARDRAILS
from app.state import Services, TurnState, conversation, emit, history_of, stream_answer

REQUIREMENT_QUERIES = (
    "functional requirements and features",
    "user roles, screens and workflows",
    "data, inputs, outputs and business rules",
    "technology, architecture, security and performance requirements",
)
PER_QUERY = 10
MAX_PASSAGES = 24
TOP_K = 8
MIN_SCORE = 0.15  # below this, a passage has nothing to do with the question
SNIPPET_CHARS = 240
QUESTION_CHARS = 1000

NO_DOCUMENTS = (
    "No documents are attached to this chat. Attach a knowledge base or a document, then ask me again. "
    "You can also paste the text into your message and choose the general agent."
)
NOT_FOUND = "I couldn't find anything about this in your documents."


async def knowledge(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    if not state["document_ids"]:
        emit(TokenEvent(text=NO_DOCUMENTS))
        return {}
    text, chunks = await answer(state, runtime.context)
    emit(CitationsEvent(citations=cited(text, chunks)))
    return {}


async def answer(state: TurnState, services: Services) -> tuple[str, list[RetrievedChunk]]:
    """Answers from the best passages, or says that there are none."""
    question = await _standalone_question(state, services)
    chunks = await find(state, services, question, TOP_K)
    if not chunks:
        emit(TokenEvent(text=NOT_FOUND))
        return NOT_FOUND, []
    messages = conversation(state, prompts.KNOWLEDGE, f"{passages(chunks)}\n\nQuestion: {state['message']}")
    return await stream_with_sources(services, "knowledge", messages, range(1, len(chunks) + 1)), chunks


async def stream_with_sources(
    services: Services, role: Role, messages: list[AnyMessage], known: range
) -> str:
    """Streams an answer and tells the reader if it names a source that was never given to the model."""
    text = await stream_answer(services, role, messages)
    if note := source_note(text, known):
        GUARDRAILS.labels("unknown_source").inc()
        emit(TokenEvent(text=note))
    return text + note


async def _standalone_question(state: TurnState, services: Services) -> str:
    """Turns "and for managers?" into a question that can be searched for."""
    message = state["message"][:QUESTION_CHARS]
    if not state["history"]:
        return message
    earlier = "\n".join(f"{m.role}: {m.content[:500]}" for m in history_of(state)[-4:])
    messages = [
        SystemMessage(prompts.STANDALONE_QUESTION),
        HumanMessage(f"Conversation:\n{earlier}\n\nLatest message:\n{message}"),
    ]
    try:
        text = "".join([part async for part in services.models.stream("router", messages)]).strip()
    except AiUnavailable:
        return message
    return text[:QUESTION_CHARS] or message


async def find(state: TurnState, services: Services, query: str, top_k: int) -> list[RetrievedChunk]:
    chunks = await services.documents.search(state["user_id"], state["document_ids"], query, top_k)
    return [chunk for chunk in chunks if chunk.score >= MIN_SCORE]


async def requirement_passages(state: TurnState, services: Services) -> list[RetrievedChunk]:
    """Searches from several angles, because one query would miss parts of the document."""
    found: dict[int, RetrievedChunk] = {}
    for query in (state["message"][:QUESTION_CHARS], *REQUIREMENT_QUERIES):
        for chunk in await find(state, services, query, PER_QUERY):
            found.setdefault(chunk.chunk_id, chunk)
    best = sorted(found.values(), key=lambda c: c.score, reverse=True)[:MAX_PASSAGES]
    return sorted(best, key=lambda c: (c.document_id, c.page, c.chunk_id))


def passages(chunks: list[RetrievedChunk]) -> str:
    return "\n".join(
        as_data(chunk.text, passage=number, document=chunk.document_id, page=chunk.page)
        for number, chunk in enumerate(chunks, 1)
    )


def cited(answer: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    """Only the passages that the answer refers to, such as [2] or [1, 3]."""
    return [
        Citation(
            number=number,
            document_id=chunk.document_id,
            page=chunk.page,
            chunk_id=chunk.chunk_id,
            snippet=chunk.text[:SNIPPET_CHARS],
        )
        for number in sorted(numbers_in(answer))
        if 1 <= number <= len(chunks)
        for chunk in [chunks[number - 1]]
    ]
