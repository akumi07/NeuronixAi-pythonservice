from app.llm import AiUnavailable
from tests.conftest import TURN, turn_body


def test_health_needs_no_token(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_valid_request_returns_contract_shape(client, auth_headers):
    resp = client.post(TURN, json=turn_body(), headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert set(data) == {
        "answer", "agent", "routeReason", "citations", "sources", "stages", "team", "steps",
        "threadId", "status", "usage",
    }  # fmt: skip
    assert data["agent"] == "general"
    assert data["threadId"] == "42"
    assert data["status"] == "completed"
    assert data["usage"]["outputTokens"] > 0


def test_missing_token_returns_401_in_error_shape(client):
    resp = client.post(TURN, json=turn_body())
    assert resp.status_code == 401
    body = resp.json()
    assert body["status"] == 401
    assert body["error"] == "UNAUTHORIZED"
    assert body["path"] == TURN


def test_wrong_token_returns_401(client):
    resp = client.post(TURN, json=turn_body(), headers={"X-Internal-Token": "wrong"})
    assert resp.status_code == 401


def test_invalid_body_returns_400_with_field_errors(client, auth_headers):
    resp = client.post(TURN, json=turn_body(message="", selectedAgent="hacker"), headers=auth_headers)
    assert resp.status_code == 400
    field_errors = resp.json()["fieldErrors"]
    assert "message" in field_errors
    assert "selectedAgent" in field_errors


def test_correlation_id_is_echoed_unless_unsafe(client, auth_headers):
    def returned(sent):
        headers = auth_headers | {"X-Correlation-Id": sent}
        return client.post(TURN, json=turn_body(), headers=headers).headers["X-Correlation-Id"]

    assert returned("abc-123") == "abc-123"
    assert len(returned('x" forged')) == 36  # a new UUID


def test_answer_is_streamed_in_pieces(ask, models):
    models.answers["general"] = "one two three " * 40
    events = ask()

    names = [name for name, _ in events]
    assert names[0] == "route"
    assert names[-1] == "done"
    assert names.count("token") > 10
    text = "".join(data["text"] for name, data in events if name == "token")
    assert text == events[-1][1]["answer"]
    assert text.split() == ["one", "two", "three"] * 40


def test_the_selected_agent_answers(ask):
    for agent in ("planning", "coding", "general"):
        done = ask("Tell me a joke", selectedAgent=agent)[-1][1]
        assert (done["agent"], done["routeReason"]) == (agent, "You chose this agent.")
        assert f"{agent} agent" in done["answer"]


def test_history_is_sent_but_only_what_fits(ask, models):
    old = {"role": "user", "content": "x" * 23_000}
    ask("And then?", history=[old, old, {"role": "assistant", "content": "recent answer"}])

    prompt = models.prompt("general")
    assert "recent answer" in prompt
    assert prompt.count("x" * 23_000) == 1


def test_failures_end_with_a_safe_error(ask, client, auth_headers, models):
    models.answers["general"] = AiUnavailable("key sk-123 rejected")
    assert ask()[-1] == (
        "error",
        {"error": "AI_UNAVAILABLE", "message": "The AI service is not available right now"},
    )
    assert client.post(TURN, json=turn_body(), headers=auth_headers).status_code == 503

    models.answers["general"] = RuntimeError("secret detail")
    name, data = ask()[-1]
    assert (name, data["error"]) == ("error", "INTERNAL_SERVER_ERROR")
    assert "secret detail" not in str(data)
