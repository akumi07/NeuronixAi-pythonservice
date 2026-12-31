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
from app.routing import RouterAnswer
from app.state import Services
from app.turns import TurnRunner
from tests.conftest import routed, turn_body


@pytest.fixture
def build_task(models):
    models.parsed[RouterAnswer] = routed("knowledge", "coding", needs_documents=True)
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


def test_the_text_of_a_step_arrives_before_its_end(ask, build_task):
    """Java remembers how much text there is when a step ends, to go on from there."""
    build_task.answers["coding"] = AiUnavailable("down")
    text = ""
    for name, data in ask("Build it", documentIds=[1]):
        if name == "token":
            text += data["text"]
        elif name == "stage" and (data["agent"], data["status"]) == ("planning", "completed"):
            assert text.endswith("## Plan\n\nOne file. \n\n")
            return
    raise AssertionError("the step never ended")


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


LINES = "".join(f"Line {n} of the answer, with an emoji 🙂.\n" for n in range(12))


def resumed(events) -> dict:
    return next(data for name, data in events if name == "resume")


def test_a_single_answer_goes_on_where_it_stopped(ask, models):
    models.answers["general"] = RuntimeError("the connection broke")
    question = {"message": "Tell me a long story", "selectedAgent": "general"}
    ask(**question)
    models.answers["general"] = "The end."
    events = ask(**question, resume=True, partialAnswer=LINES + "Line 12 was cut o")

    kept = resumed(events)
    assert kept == {"keep": len(LINES.encode("utf-16-le")) // 2, "restarted": False}
    assert events[-1][1]["answer"].strip() == "The end."
    prompt = models.prompt("general")
    assert "Line 11 of the answer" in prompt and "cut o" not in prompt
    assert "Write only what comes next" in prompt
    assert [role for role, _ in models.calls] == ["general", "general"]


def test_the_unfinished_step_of_a_team_goes_on(ask, build_task):
    build_task.answers["coding"] = RuntimeError("broken")
    ask("Build it", documentIds=[1])
    build_task.answers["coding"] = "last_line()"
    done = ask("Build it", documentIds=[1], resume=True, partialAnswer="## Code\n\n" + LINES)
    kept, answer = resumed(done), done[-1][1]

    assert kept["keep"] == len(("## Code\n\n" + LINES).encode("utf-16-le")) // 2
    assert "## Code" not in answer["answer"]  # it is already there
    # The answer in the chat stays one answer, so it has the steps and sources from before, too.
    assert answer["stages"] == ["knowledge", "planning", "coding"]
    assert [c["chunkId"] for c in answer["citations"]] == [1]
    assert "Line 3 of the answer" in build_task.prompt("coding")


@pytest.mark.parametrize("partial", ["", "Too short to keep\n", "## Something else\n" + LINES])
def test_a_step_starts_again_if_there_is_nothing_to_go_on_from(ask, build_task, partial):
    build_task.answers["coding"] = RuntimeError("broken")
    ask("Build it", documentIds=[1])
    build_task.answers["coding"] = "print()"
    events = ask("Build it", documentIds=[1], resume=True, partialAnswer=partial)

    assert resumed(events) == {"keep": 0, "restarted": False}
    assert events[-1][1]["answer"].startswith("## Code")


def test_answers_with_sources_start_again(ask, models):
    """The passages are looked up again, so the numbers of the old text could be wrong."""
    models.answers["knowledge"] = RuntimeError("broken")
    question = {"message": "Vacation?", "selectedAgent": "knowledge", "documentIds": [1]}
    ask(**question)
    models.answers["knowledge"] = "25 days [1]."
    events = ask(**question, resume=True, partialAnswer=LINES)

    assert resumed(events) == {"keep": 0, "restarted": False}
    assert len(events[-1][1]["citations"]) == 1


def test_without_a_saved_task_the_question_is_answered_again(ask, models):
    events = ask("Tell me a story", selectedAgent="general", resume=True, partialAnswer=LINES)
    assert resumed(events) == {"keep": 0, "restarted": True}
    assert "Tell me a story" in events[-1][1]["answer"]


def test_a_second_failure_can_be_continued_too(ask, build_task):
    build_task.answers["coding"] = AiUnavailable("down")
    ask("Build it", documentIds=[1])
    again = ask("Build it", documentIds=[1], resume=True, partialAnswer="## Code\n\n")[-1][1]
    assert (again["status"], again["stages"]) == ("interrupted", ["knowledge", "planning"])
    build_task.answers["coding"] = "print()"
    done = ask("Build it", documentIds=[1], resume=True, partialAnswer="## Code\n\n")[-1][1]
    assert (done["status"], done["stages"]) == ("completed", ["knowledge", "planning", "coding"])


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
