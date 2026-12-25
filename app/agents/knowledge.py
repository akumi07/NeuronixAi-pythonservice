"""Answers from the user's documents, with sources."""

import re

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime

from app import prompts
from app.contracts import Citation, CitationsEvent, RetrievedChunk, TokenEvent
from app.guardrails import as_data
from app.llm import AiUnavailable
from app.state import Services, TurnState, conversation, emit, history_of, stream_answer

TOP_K = 8
MIN_SCORE = 0.15  # below this, a passage has nothing to do with the question
SNIPPET_CHARS = 240
QUESTION_CHARS = 1000

NO_DOCUMENTS = (
    "No documents are attached to this chat. Attach a knowledge base or a document, then ask me again."
)
NOT_FOUND = "I couldn't find anything about this in your documents."


async def knowledge(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    if not state["document_ids"]:
        emit(TokenEvent(text=NO_DOCUMENTS))
        return {}
    question = await _standalone_question(state, runtime.context)
    chunks = await find(state, runtime.context, question, TOP_K)
    if not chunks:
        emit(TokenEvent(text=NOT_FOUND))
        return {}
    messages = conversation(state, prompts.KNOWLEDGE, f"{passages(chunks)}\n\nQuestion: {state['message']}")
    answer = await stream_answer(runtime.context, "knowledge", messages)
    emit(CitationsEvent(citations=cited(answer, chunks)))
    return {}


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


def passages(chunks: list[RetrievedChunk]) -> str:
    return "\n".join(
        as_data(chunk.text, passage=number, document=chunk.document_id, page=chunk.page)
        for number, chunk in enumerate(chunks, 1)
    )


def cited(answer: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    """Only the passages that the answer refers to, such as [2] or [1, 3]."""
    groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer)
    numbers = sorted({int(n) for group in groups for n in group.split(",")})
    return [
        Citation(
            number=number,
            document_id=chunk.document_id,
            page=chunk.page,
            chunk_id=chunk.chunk_id,
            snippet=chunk.text[:SNIPPET_CHARS],
        )
        for number in numbers
        if 1 <= number <= len(chunks)
        for chunk in [chunks[number - 1]]
    ]
