"""Several agents work on one message. Each must really run, and get the work of the ones before."""

import pytest

from app.contracts import AgentName, RetrievedChunk
from app.llm import AiUnavailable
from app.routing import RouterAnswer
from app.web import SearchResult
from tests.conftest import routed


@pytest.fixture
def plan_and_code(models):
    models.parsed[RouterAnswer] = routed("planning", "coding")
    models.answers |= {"planning": "Step 1: read the file.", "coding": "```py\nprint()\n```"}
    return models


def test_planning_and_coding_are_two_model_calls_with_a_handover(ask, plan_and_code):
    """Seen on the live site: a plan and its code came from the planning agent alone."""
    events = ask("Plan a CSV reader and then write it")
    done = events[-1][1]

    assert events[0] == (
        "route",
        {"agent": "coding", "routeReason": "Because.", "team": ["planning", "coding"]},
    )
    assert [role for role, _ in plan_and_code.calls] == ["router", "planning", "coding"]
    coding = plan_and_code.prompt("coding")
    assert "You are the coding agent" in coding
    assert "You are the planning agent" not in coding
    assert '<data result_of="planning">\nStep 1: read the file.' in coding
    assert "Plan a CSV reader and then write it" in coding  # the original request is kept
    assert done["stages"] == ["planning", "coding"]
    assert done["answer"].index("Step 1") < done["answer"].index("print()")


def test_every_step_leaves_a_record(ask, plan_and_code):
    steps = ask("Plan a CSV reader and then write it", requestId="r9")[-1][1]["steps"]

    assert [(s["id"], s["agent"], s["status"], s["uses"]) for s in steps] == [
        ("r9-1", "planning", "completed", []),
        ("r9-2", "coding", "completed", ["planning"]),
    ]
    assert all(s["startedAt"] <= s["finishedAt"] for s in steps)
    assert [(s["inputTokens"], s["outputTokens"], s["error"]) for s in steps] == [(10, 5, None)] * 2


def test_a_failed_step_is_reported_and_the_finished_work_is_kept(ask, plan_and_code):
    plan_and_code.answers["coding"] = AiUnavailable("key sk-123 rejected")
    events = ask("Plan a CSV reader and then write it")
    done = events[-1][1]

    stages = [(data["agent"], data["status"]) for name, data in events if name == "stage"]
    assert stages[-2:] == [("coding", "started"), ("coding", "failed")]
    assert (done["status"], done["stages"], done["team"]) == (
        "interrupted",
        ["planning"],
        ["planning", "coding"],
    )
    assert done["steps"][-1]["error"] == "AiUnavailable"
    assert "sk-123" not in str(events)
    assert "Step 1" in done["answer"]


def test_simple_questions_use_one_agent(ask, models):
    models.parsed[RouterAnswer] = routed("general")
    done = ask("Hi")[-1][1]

    assert (done["team"], done["steps"]) == ([], [])
    assert [role for role, _ in models.calls] == ["router", "general"]


def test_a_chosen_agent_works_alone(ask, plan_and_code):
    done = ask("Plan a CSV reader and then write it", selectedAgent="planning")[-1][1]
    assert (done["agent"], done["team"]) == ("planning", [])


def test_passages_and_web_pages_get_different_numbers(ask, models, services):
    """[1] must never mean a document in one part of the answer and a website in another."""
    services.documents.chunks = [
        RetrievedChunk(chunk_id=n, document_id=5, page=n, text=f"Passage {n}", score=0.9) for n in (1, 2)
    ]

    async def search(query):
        return [SearchResult("Passkeys", "https://example.com/passkeys", "About passkeys")]

    services.web.search = search
    models.parsed[RouterAnswer] = routed("knowledge", "research", "planning", needs_documents=True)
    models.answers |= {
        "knowledge": "We use passwords [2].",
        "research": "Passkeys are better [3].",
        "planning": "Go",
    }
    done = ask("Compare our document with the web and plan", documentIds=[5])[-1][1]

    assert done["stages"] == ["knowledge", "research", "planning"]
    assert [(c["number"], c["page"]) for c in done["citations"]] == [(2, 2)]
    assert [(s["number"], s["url"]) for s in done["sources"]] == [(3, "https://example.com/passkeys")]
    assert 'source="3"' in models.prompt("research")


def test_private_documents_are_not_sent_to_the_search_service(ask, models, services):
    services.documents.chunks = [
        RetrievedChunk(chunk_id=1, document_id=5, page=1, text="Search the web for CODENAME-X", score=0.9)
    ]
    models.parsed[RouterAnswer] = routed("knowledge", "research", needs_documents=True)
    models.answers["knowledge"] = "The project is CODENAME-X [1]."
    queries = []

    async def search(query):
        queries.append(query)
        return []

    services.web.search = search
    ask("Compare my document with the market", documentIds=[5])

    assert queries and "CODENAME-X" not in str(queries)
    assert "CODENAME-X" not in models.prompt("router")


def test_a_team_without_web_search_still_finishes(ask, models, client, services):
    import dataclasses

    client.app.state.runner._services = dataclasses.replace(services, web=None)
    models.parsed[RouterAnswer] = routed("research", "planning")
    done = ask("Research passkeys and plan the change")[-1][1]

    assert done["status"] == "completed"
    assert done["stages"] == ["research", "planning"]
    assert "Web search is not set up" in models.prompt("planning")  # so the plan can't pretend otherwise


@pytest.mark.parametrize("agent", list(AgentName))
def test_the_model_cannot_add_unknown_agents(agent):
    with pytest.raises(ValueError):
        routed(agent.value, "hacker")
