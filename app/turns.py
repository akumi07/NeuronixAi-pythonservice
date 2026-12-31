"""Runs one chat turn and turns what happens into events."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Iterable

from langchain_core.runnables import RunnableConfig

from app.agents import team as team_agents
from app.continuation import Unfinished, reusable, unfinished_var, utf16_length
from app.contracts import (
    AgentName,
    ApiModel,
    ChatTurnRequest,
    ChatTurnResponse,
    Citation,
    CitationsEvent,
    ErrorEvent,
    ResumeEvent,
    RouteEvent,
    SourcesEvent,
    StageEvent,
    StepResult,
    TokenEvent,
    TokenUsage,
    ToolEvent,
    UsageEvent,
    WebSource,
)
from app.guardrails import OutputGuard
from app.java_client import DocumentsUnavailable
from app.llm import AiUnavailable, TurnLimitReached, Usage, usage_var
from app.metrics import FIRST_TEXT, GUARDRAILS, TOOLS, TURNS
from app.state import Services, TurnState

log = logging.getLogger("app.turns")

KEEP_ALIVE_SECONDS = 15
NOTHING_TO_CONTINUE = "I no longer have an unfinished task for this chat. Please send your request again."
_NOTHING = object()


def _new_state(request: ChatTurnRequest) -> TurnState:
    return {
        "task_id": request.request_id,
        "user_id": request.user_id,
        "message": request.message,
        "selected_agent": request.selected_agent.value if request.selected_agent else None,
        "document_ids": request.document_ids,
        "history": [m.model_dump() for m in request.history],
    }


class _Earlier(StepResult):
    """A step that was finished before the interruption."""


class TurnRunner:
    def __init__(
        self,
        graph,
        services: Services,
        timeout: float,
        own_secrets: Iterable[str] = (),
        max_calls: int = 20,
        max_tokens: int = 80_000,
    ):
        self._graph = graph
        self._services = services
        self._timeout = timeout
        self._own_secrets = list(own_secrets)
        self._limits = {"max_calls": max_calls, "max_tokens": max_tokens}

    async def forget(self, conversation_id: int) -> None:
        await self._graph.checkpointer.adelete_thread(str(conversation_id))

    async def run(self, request: ChatTurnRequest) -> AsyncIterator[ApiModel | None]:
        """Yields events. The last one is a ChatTurnResponse or an ErrorEvent. None means "still working"."""
        started = time.perf_counter()
        usage = Usage(**self._limits)
        usage_var.set(usage)
        unfinished_var.set(Unfinished())
        reported = None
        guard = OutputGuard(self._own_secrets)
        answer: list[str] = []
        citations: list[Citation] = []
        sources: list[WebSource] = []
        steps: list[StepResult] = []
        team: list[AgentName] = []
        agent, reason = request.selected_agent or AgentName.GENERAL, ""
        outcome = "stopped"
        events: asyncio.Queue[ApiModel | None] = asyncio.Queue()
        work = asyncio.create_task(self._work(request, events))
        try:
            finished = False
            while not finished:
                try:
                    event = await asyncio.wait_for(events.get(), KEEP_ALIVE_SECONDS)
                except TimeoutError:
                    yield None
                    continue
                spent = UsageEvent(
                    input_tokens=usage.input_tokens + usage.running_input, output_tokens=usage.output_tokens
                )
                if spent != reported and spent.input_tokens and not isinstance(event, RouteEvent):
                    reported = spent
                    yield spent
                finished = event is None
                is_text = isinstance(event, TokenEvent)
                if finished or is_text or isinstance(event, StageEvent):
                    # The text of a step must arrive before the news that the step is over.
                    text = guard.feed(event.text) if is_text else guard.flush()
                    if text:
                        if not answer:
                            FIRST_TEXT.labels(agent.value).observe(time.perf_counter() - started)
                        answer.append(text)
                        yield TokenEvent(text=text)
                    if finished or is_text:
                        continue
                if isinstance(event, CitationsEvent):
                    citations += event.citations
                    continue
                if isinstance(event, SourcesEvent):
                    sources += event.sources
                    continue
                if isinstance(event, RouteEvent):
                    agent, reason, team = event.agent, event.route_reason, event.team
                elif isinstance(event, _Earlier):
                    steps.append(event)
                    continue
                elif isinstance(event, StageEvent) and event.result:
                    steps.append(event.result)
                elif isinstance(event, ToolEvent) and event.status != "started":
                    TOOLS.labels(event.name, event.status).inc()
                yield event
            error = await self._outcome(work)
            # Finished stages are saved, so the user can continue after them.
            interrupted = error is not None and await self._can_continue(request)
            outcome = error.error if error else "completed"
            if error and not interrupted:
                yield error
                return
            yield ChatTurnResponse(
                answer="".join(answer),
                agent=agent,
                route_reason=reason,
                citations=citations,
                sources=sources,
                stages=[step.agent for step in steps if step.status == "completed"],
                team=team,
                steps=steps,
                thread_id=str(request.conversation_id),
                status="interrupted" if interrupted else "completed",
                usage=TokenUsage(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens),
            )
        finally:
            # Also runs when Java closes the connection. Then nobody needs the rest of the answer.
            work.cancel()
            seconds = time.perf_counter() - started
            TURNS.labels(agent.value, outcome).observe(seconds)
            if guard.removed:
                GUARDRAILS.labels("removed_from_answer").inc()
            log.info(
                "Turn %s",
                outcome,
                extra={
                    "agent": agent.value,
                    "outcome": outcome,
                    "inputTokens": usage.input_tokens,
                    "outputTokens": usage.output_tokens,
                    "turnMs": round(seconds * 1000),
                },
            )

    async def _work(self, request: ChatTurnRequest, events: asyncio.Queue) -> None:
        config = self._config(request)
        try:
            async with asyncio.timeout(self._timeout):
                if request.resume:
                    state = await self._resume(request, events)
                    if state is _NOTHING:
                        return
                    if state is not None:
                        await self.forget(request.conversation_id)
                else:
                    await self.forget(request.conversation_id)
                    state = _new_state(request)
                async for event in self._graph.astream(
                    state, config, stream_mode="custom", context=self._services, durability="sync"
                ):
                    events.put_nowait(event)
                await self.forget(request.conversation_id)  # finished, so there is nothing to continue
        finally:
            events.put_nowait(None)

    @staticmethod
    def _config(request: ChatTurnRequest) -> RunnableConfig:
        return {"configurable": {"thread_id": str(request.conversation_id)}}

    async def _saved(self, request: ChatTurnRequest) -> TurnState | None:
        """The unfinished task of this conversation, only if it belongs to this user."""
        saved = await self._graph.aget_state(self._config(request))
        if not saved.next or saved.values.get("user_id") != request.user_id:
            return None
        if "agent" in saved.values and "team" not in saved.values:
            return None  # saved by an older version, whose steps no longer exist
        return saved.values

    async def _resume(self, request: ChatTurnRequest, events: asyncio.Queue) -> object:
        """None tells LangGraph to go on with the saved task."""
        saved = await self._saved(request)
        if saved is None and request.partial_answer is not None:
            events.put_nowait(ResumeEvent(keep=0, restarted=True))
            return _new_state(request)
        if saved is None:
            events.put_nowait(
                RouteEvent(agent=AgentName.GENERAL, route_reason="There was nothing to continue.")
            )
            events.put_nowait(TokenEvent(text=NOTHING_TO_CONTINUE))
            return _NOTHING
        if saved.get("agent"):
            events.put_nowait(
                RouteEvent(agent=saved["agent"], route_reason=saved["route_reason"], team=saved["team"])
            )
        if request.partial_answer is not None:
            self._keep_what_there_is(request.partial_answer, saved, events)
        return None

    @staticmethod
    def _keep_what_there_is(partial: str, saved: TurnState, events: asyncio.Queue) -> None:
        """The answer in the chat goes on, so it also needs the sources and records of its finished steps."""
        heading, agent = "", AgentName(saved["agent"]) if saved.get("agent") else None
        if saved.get("team"):
            agent = team_agents.next_agent(saved)
            heading = team_agents.heading(saved, agent)
        kept = reusable(partial, agent, heading)
        unfinished_var.set(Unfinished(kept.removeprefix(heading)))
        events.put_nowait(ResumeEvent(keep=utf16_length(kept)))
        for step in saved.get("finished", []):
            events.put_nowait(CitationsEvent.model_validate({"citations": step["citations"]}))
            events.put_nowait(SourcesEvent.model_validate({"sources": step["sources"]}))
            events.put_nowait(_Earlier.model_validate(step["result"]))

    async def _can_continue(self, request: ChatTurnRequest) -> bool:
        """True if a stage has finished. A single answer is simply asked for again."""
        try:
            saved = await self._saved(request)
        except Exception:
            log.exception("Saved tasks cannot be read")
            return False
        return saved is not None and bool(saved.get("finished"))

    @staticmethod
    async def _outcome(work: asyncio.Task) -> ErrorEvent | None:
        try:
            await work
        except AiUnavailable as error:
            log.warning("The AI provider failed: %s", error)
            return ErrorEvent(error="AI_UNAVAILABLE", message="The AI service is not available right now")
        except DocumentsUnavailable as error:
            log.warning("Document search failed: %s", error)
            return ErrorEvent(
                error="DOCUMENTS_UNAVAILABLE", message="Your documents can't be searched right now"
            )
        except TurnLimitReached as error:
            log.warning("A turn reached its limit: %s", error)
            return ErrorEvent(
                error="TURN_LIMIT_REACHED",
                message="This task is too big for one message. Split it into parts",
            )
        except TimeoutError:
            return ErrorEvent(error="TURN_TIMEOUT", message="The answer took too long")
        except Exception:
            log.exception("Turn failed")
            return ErrorEvent(error="INTERNAL_SERVER_ERROR", message="Something went wrong")
        return None
