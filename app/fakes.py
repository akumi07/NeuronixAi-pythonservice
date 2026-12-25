"""Stand-ins for paid services. Used by the tests, and by the app when FAKE_AI=true."""

from collections.abc import AsyncIterator, Sequence
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from app.contracts import RetrievedChunk
from app.llm import AiUnavailable, Role, T, usage_var
from app.web import SearchResult


class FakeDocuments:
    """Finds the same passages for every question, unless a test sets others."""

    def __init__(self) -> None:
        self.chunks = [
            RetrievedChunk(
                chunk_id=1, document_id=1, page=1, text="Employees get 25 vacation days.", score=0.8
            )
        ]
        self.queries: list[str] = []

    async def search(
        self, user_id: int, document_ids: list[int], query: str, top_k: int
    ) -> list[RetrievedChunk]:
        self.queries.append(query)
        return self.chunks[:top_k]


class FakeWeb:
    async def search(self, query: str) -> list[SearchResult]:
        return [
            SearchResult(f"Test result for {query}", "https://example.com/", "This is not a real result.")
        ]

    async def read(self, url: str) -> str:
        return f"Test page at {url}"


class FakeToolBox:
    def __init__(self) -> None:
        self.tools: list[BaseTool] = []

    async def load(self) -> list[BaseTool]:
        return self.tools


class FakeModels:
    """Repeats the question, unless a test sets another answer. An exception as an answer is raised."""

    def __init__(self) -> None:
        self.answers: dict[Role, str | Exception] = {}
        self.parsed: dict[type[BaseModel], BaseModel | Exception] = {}
        self.tool_answers: list[AIMessage] = []
        self.harmful = False
        self.calls: list[tuple[Role, list[AnyMessage]]] = []

    def _record(self, role: Role, messages: Sequence[AnyMessage]) -> None:
        self.calls.append((role, list(messages)))
        if usage := usage_var.get(None):
            usage.input_tokens += 10
            usage.output_tokens += 5

    def prompt(self, role: Role) -> str:
        """Everything the last call for this role sent to the model."""
        messages = next(m for r, m in reversed(self.calls) if r == role)
        return "\n".join(str(m.content) for m in messages)

    async def stream(self, role: Role, messages: Sequence[AnyMessage]) -> AsyncIterator[str]:
        self._record(role, messages)
        answer = self.answers.get(role, f"[test mode, {role} agent] {messages[-1].content}"[:500])
        if isinstance(answer, Exception):
            raise answer
        for word in answer.split(" "):
            yield word + " "

    async def parse(self, role: Role, messages: Sequence[AnyMessage], schema: type[T]) -> T:
        self._record(role, messages)
        answer: Any = self.parsed.get(schema, AiUnavailable("no canned answer"))
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def call_tools(
        self, role: Role, messages: Sequence[AnyMessage], tools: Sequence[BaseTool]
    ) -> AIMessage:
        self._record(role, messages)
        return self.tool_answers.pop(0) if self.tool_answers else AIMessage("")

    async def is_harmful(self, text: str) -> bool:
        return self.harmful
