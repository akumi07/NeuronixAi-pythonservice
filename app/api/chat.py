"""POST /internal/v1/chat/turn - Java calls this for every chat message.

Day 3: returns a stub answer. Day 4 replaces the stub with the LangGraph supervisor.
"""

import logging

from fastapi import APIRouter, Depends

from app.contracts import AgentName, ChatTurnRequest, ChatTurnResponse
from app.security import verify_internal_token

log = logging.getLogger("app.chat")

router = APIRouter(
    prefix="/internal/v1/chat",
    tags=["chat"],
    dependencies=[Depends(verify_internal_token)],  # every route here needs the token
)


@router.post("/turn", response_model=ChatTurnResponse, response_model_by_alias=True)
def chat_turn(request: ChatTurnRequest) -> ChatTurnResponse:
    log.info(
        "chat turn user=%s conversation=%s selectedAgent=%s",
        request.user_id,
        request.conversation_id,
        request.selected_agent,
    )
    agent = request.selected_agent or AgentName.GENERAL
    return ChatTurnResponse(
        answer=f"[stub] You said: {request.message}",
        agent=agent,
        route_reason="user selected" if request.selected_agent else "stub default",
        thread_id=str(request.conversation_id),
        status="completed",
    )