"""Java calls these endpoints for every chat message."""

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.contracts import ApiModel, ChatTurnRequest, ChatTurnResponse, ErrorEvent, event_name
from app.security import verify_internal_token
from app.turns import TurnRunner

router = APIRouter(
    prefix="/internal/v1/chat",
    tags=["chat"],
    dependencies=[Depends(verify_internal_token)],  # every route here needs the token
)


def get_runner(request: Request) -> TurnRunner:
    return request.app.state.runner


Runner = Annotated[TurnRunner, Depends(get_runner)]


@router.post("/stream")
async def chat_stream(request: ChatTurnRequest, runner: Runner) -> StreamingResponse:
    """Server-Sent Events: what happens while the agents work, then "done" or "error"."""
    return StreamingResponse(
        _as_sse(runner.run(request)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.post("/turn", response_model=ChatTurnResponse, response_model_by_alias=True)
async def chat_turn(request: ChatTurnRequest, runner: Runner) -> ChatTurnResponse:
    """The same turn in one answer, for tests and tools."""
    result = None
    async for event in runner.run(request):
        result = event
    if isinstance(result, ErrorEvent):
        raise HTTPException(503 if result.error == "AI_UNAVAILABLE" else 500, result.message)
    return result


@router.delete("/threads/{conversation_id}", status_code=204)
async def forget_thread(conversation_id: int, runner: Runner) -> None:
    """Deletes what is remembered about a conversation. Java calls this when the user deletes it."""
    await runner.forget(conversation_id)


async def _as_sse(events: AsyncIterator[ApiModel | None]) -> AsyncIterator[str]:
    async for event in events:
        if event is None:
            yield ": working\n\n"
        else:
            yield f"event: {event_name(event)}\ndata: {event.model_dump_json(by_alias=True)}\n\n"
