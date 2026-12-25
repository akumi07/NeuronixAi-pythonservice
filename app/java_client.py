"""Finds passages in the user's documents. Java owns the documents and checks who may read them."""

from typing import Protocol

import httpx

from app.contracts import RetrievedChunk, RetrieveRequest, RetrieveResponse
from app.logging_setup import correlation_id_var
from app.middleware import HEADER

TIMEOUT_SECONDS = 20
ATTEMPTS = 2


class DocumentsUnavailable(Exception):
    """Java did not answer, or refused."""


class DocumentSearch(Protocol):
    async def search(
        self, user_id: int, document_ids: list[int], query: str, top_k: int
    ) -> list[RetrievedChunk]:
        """Best match first."""


class JavaDocumentSearch:
    def __init__(self, base_url: str, token: str, transport: httpx.AsyncBaseTransport | None = None):
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"X-Internal-Token": token},
            timeout=TIMEOUT_SECONDS,
            transport=transport,
        )

    async def search(
        self, user_id: int, document_ids: list[int], query: str, top_k: int
    ) -> list[RetrievedChunk]:
        body = RetrieveRequest(user_id=user_id, document_ids=document_ids, query=query, top_k=top_k)
        for attempt in range(1, ATTEMPTS + 1):
            try:
                response = await self._client.post(
                    "/internal/v1/rag/retrieve",
                    json=body.model_dump(by_alias=True),
                    headers={HEADER: correlation_id_var.get()},
                )
                response.raise_for_status()
                return RetrieveResponse.model_validate_json(response.content).chunks
            except httpx.HTTPStatusError as error:
                if error.response.status_code < 500 or attempt == ATTEMPTS:
                    raise DocumentsUnavailable(f"HTTP {error.response.status_code}") from error
            except httpx.TransportError as error:
                if attempt == ATTEMPTS:
                    raise DocumentsUnavailable(type(error).__name__) from error
        raise AssertionError("unreachable")

    async def close(self) -> None:
        await self._client.aclose()
