"""Makes plans, with the help of tools if some are set up."""

import asyncio
import logging

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.runtime import Runtime

from app import prompts
from app.contracts import ToolEvent
from app.guardrails import as_data
from app.metrics import GUARDRAILS
from app.state import Services, TurnState, conversation, emit, stream_answer
from app.tools import CALL_SECONDS, refusal_reason

log = logging.getLogger("app.planning")

MAX_ROUNDS = 3
MAX_CALLS_PER_ROUND = 3
RESULT_CHARS = 6000


async def planning(state: TurnState, runtime: Runtime[Services]) -> TurnState:
    services = runtime.context
    messages = conversation(state, prompts.PLANNING)
    if facts := await collect_facts(state, services):
        messages[-1] = HumanMessage("\n".join(facts) + f"\n\nThe user's request: {state['message']}")
    await stream_answer(services, "planning", messages)
    return {}


async def collect_facts(state: TurnState, services: Services) -> list[str]:
    """What the tools say about the request. Text from documents or websites is never given to a tool."""
    tools = await services.tools.load()
    return await _use_tools(services, conversation(state, prompts.PLANNING_TOOLS), tools) if tools else []


async def _use_tools(services: Services, messages: list[AnyMessage], tools: list[BaseTool]) -> list[str]:
    """Lets the model call tools until it has what it needs. Returns the results, marked as data."""
    by_name = {tool.name: tool for tool in tools}
    results: list[str] = []
    earlier: set[str] = set()
    for _ in range(MAX_ROUNDS):
        answer: AIMessage = await services.models.call_tools("planning", messages, tools)
        if not answer.tool_calls:
            break
        messages.append(answer)
        for number, call in enumerate(answer.tool_calls):
            if number < MAX_CALLS_PER_ROUND:
                result = await _call(by_name.get(call["name"]), call, earlier)
                results.append(result)
            else:
                result = "Not run: too many calls at once."
            messages.append(ToolMessage(result, tool_call_id=call["id"]))
    return results


async def _call(tool: BaseTool | None, call: dict, earlier: set[str]) -> str:
    if tool is None:  # the model made up a name
        return as_data("This tool does not exist.", tool="unknown")
    if reason := refusal_reason(call["args"], earlier, tool.name):
        GUARDRAILS.labels("tool_call_refused").inc()
        return as_data(reason, tool=tool.name)
    emit(ToolEvent(name=tool.name, status="started"))
    try:
        async with asyncio.timeout(CALL_SECONDS):
            result = await tool.ainvoke(call["args"])
    except Exception as error:  # noqa: BLE001 - a broken tool must not stop the plan
        log.warning("Tool %s failed: %s", tool.name, type(error).__name__)
        emit(ToolEvent(name=tool.name, status="failed"))
        return as_data("The tool failed.", tool=tool.name)
    emit(ToolEvent(name=tool.name, status="completed"))
    return as_data(_text(result)[:RESULT_CHARS], tool=tool.name)


def _text(result: object) -> str:
    """MCP results are a list of blocks; only their text is useful here."""
    if isinstance(result, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in result)
    return str(result)
