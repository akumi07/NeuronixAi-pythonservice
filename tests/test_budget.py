import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from app.llm import TurnLimitReached, Usage
from tests.test_continue import last, request


@tool
def look_up(word: str) -> str:
    """Looks up a word."""
    return word


def test_the_number_of_calls_and_tokens_is_limited():
    usage = Usage(max_calls=2, max_tokens=1000)
    message = [HumanMessage("x" * 400)]
    usage.start_call(message)
    usage.count(100, 50)
    with pytest.raises(TurnLimitReached):
        usage.start_call([HumanMessage("x" * 4000)])  # would go over the tokens
    usage.start_call(message)
    with pytest.raises(TurnLimitReached):
        usage.start_call(message)


def test_a_model_that_always_wants_another_tool_comes_to_an_end(ask, models, services):
    services.tools.tools = [look_up]
    models.tool_answers = [
        AIMessage("", tool_calls=[{"name": "look_up", "args": {"word": str(n)}, "id": str(n)}])
        for n in range(50)
    ]
    done = ask("Plan", selectedAgent="planning")[-1][1]
    assert done["status"] == "completed"
    assert len(models.calls) == 4  # three rounds and the plan


def test_an_expensive_turn_ends_with_an_error(client, models):
    client.app.state.runner._limits = {"max_calls": 1, "max_tokens": 80_000}

    async def scenario():
        return await last(client.app.state.runner.run(request(message="Write a script")))

    assert asyncio.run(scenario()).error == "TURN_LIMIT_REACHED"


def test_a_stopped_turn_has_already_reported_its_tokens(ask):
    events = ask("Hi", selectedAgent="general")
    names = [name for name, _ in events]
    assert names.index("usage") < names.index("token")
    usage = [data for name, data in events if name == "usage"][-1]
    assert usage == {"inputTokens": 10, "outputTokens": 5}
    assert events[-1][1]["usage"] == usage
