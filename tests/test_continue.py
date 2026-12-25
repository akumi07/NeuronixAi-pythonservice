import asyncio
import os
import sys

import pytest

from app.__main__ import new_event_loop
from app.checkpoints import open_checkpoints
from app.contracts import AgentName, ChatTurnRequest, ChatTurnResponse, StageEvent
from app.fakes import FakeDocuments, FakeModels, FakeToolBox, FakeWeb
from app.graph import build_graph
from app.llm import AiUnavailable
from app.routing import Route
from app.state import Services
from app.turns import TurnRunner
from tests.conftest import turn_body


@pytest.fixture
def build_task(models):
    models.parsed[Route] = Route(agent=AgentName.CODING, reason="Build it.", build_from_documents=True)
    models.answers |= {"knowledge": "A todo app [1].", "planning": "One file.", "coding": "print()"}
    return models


def test_a_failed_stage_can_be_continued(ask, build_task):
    build_task.answers["coding"] = AiUnavailable("down")
    stopped = ask("Build it", documentIds=[1])[-1]
    assert stopped[0] == "done"
    assert stopped[1]["status"] == "interrupted"
    assert stopped[1]["stages"] == ["knowledge", "planning"]
    assert "One file." in stopped[1]["answer"]

    build_task.answers["coding"] = "print()"
    build_task.calls.clear()
    done = ask("continue", resume=True)[-1][1]
    assert (done["status"], done["stages"], done["agent"]) == ("completed", ["coding"], "coding")
    assert "print()" in done["answer"]
    assert "Requirements" not in done["answer"]
    assert [role for role, _ in build_task.calls] == ["coding"]  # earlier stages are not paid again

    assert "no longer have" in ask("continue", resume=True)[-1][1]["answer"]


def test_another_user_cannot_continue_the_task(ask, build_task):
    build_task.answers["coding"] = AiUnavailable("down")
    ask("Build it", documentIds=[1])
    build_task.answers["coding"] = "print()"

    assert "no longer have" in ask("continue", resume=True, userId=8)[-1][1]["answer"]
    assert ask("continue", resume=True)[-1][1]["stages"] == ["coding"]


def test_a_new_message_or_deleting_the_chat_forgets_the_task(ask, build_task, client, auth_headers):
    url = "/internal/v1/chat/threads/42"
    for forget in (
        lambda: ask("Hello", selectedAgent="general"),
        lambda: client.delete(url, headers=auth_headers),
    ):
        build_task.answers["coding"] = AiUnavailable("down")
        ask("Build it", documentIds=[1])
        forget()
        assert "no longer have" in ask("continue", resume=True)[-1][1]["answer"]
    assert client.delete(url).status_code == 401


def test_a_failure_in_the_first_stage_is_an_error(ask, build_task):
    build_task.answers["knowledge"] = AiUnavailable("down")
    assert ask("Build it", documentIds=[1])[-1][0] == "error"


def new_runner(checkpoints, models, timeout=30.0) -> TurnRunner:
    return TurnRunner(
        build_graph(checkpoints), Services(models, FakeDocuments(), FakeToolBox(), FakeWeb()), timeout
    )


def request(**fields) -> ChatTurnRequest:
    return ChatTurnRequest.model_validate(turn_body(documentIds=[1]) | fields)


async def stop_after_planning(runner: TurnRunner) -> None:
    """Closes the stream, as happens when Java disconnects."""
    events = runner.run(request())
    async for event in events:
        if event == StageEvent(agent=AgentName.CODING, status="started"):
            break
    await events.aclose()
    await asyncio.sleep(0.05)


class SlowCoder(FakeModels):
    async def stream(self, role, messages):
        if role == "coding":
            await asyncio.sleep(60)
        async for text in super().stream(role, messages):
            yield text


def slow(models: FakeModels) -> SlowCoder:
    slow_models = SlowCoder()
    slow_models.parsed, slow_models.answers = models.parsed, models.answers
    return slow_models


async def last(events) -> ChatTurnResponse:
    result = None
    async for event in events:
        result = event
    return result


def test_running_out_of_time_can_be_continued(build_task):
    async def scenario():
        async with open_checkpoints(None) as checkpoints:
            stopped = await last(new_runner(checkpoints, slow(build_task), timeout=1).run(request()))
            assert stopped.status == "interrupted"
            done = await last(new_runner(checkpoints, build_task).run(request(resume=True)))
            assert done.stages == [AgentName.CODING]

    asyncio.run(scenario())


@pytest.mark.skipif(not os.environ.get("TEST_DB_URL"), reason="needs PostgreSQL")
def test_a_stopped_task_survives_a_restart(build_task):
    async def scenario():
        url = os.environ["TEST_DB_URL"]
        async with open_checkpoints(url) as checkpoints:
            await stop_after_planning(new_runner(checkpoints, slow(build_task)))
        async with open_checkpoints(url) as checkpoints:  # a new connection, as after a restart
            done = await last(new_runner(checkpoints, build_task).run(request(resume=True)))
            assert (done.status, done.stages) == ("completed", [AgentName.CODING])
            async with checkpoints.conn.connection() as connection:
                rows = await connection.execute("SELECT count(*) AS n FROM ai_checkpoints.checkpoints")
                assert (await rows.fetchone())["n"] == 0  # nothing is kept after the end

    with asyncio.Runner(loop_factory=new_event_loop if sys.platform == "win32" else None) as runner:
        runner.run(scenario())
