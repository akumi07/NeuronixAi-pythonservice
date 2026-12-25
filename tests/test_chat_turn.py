URL = "/internal/v1/chat/turn"


def turn_body(**overrides) -> dict:
    body = {
        "requestId": "req-1",
        "userId": 7,
        "conversationId": 42,
        "message": "Plan my week",
    }
    return body | overrides


def test_health_needs_no_token(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_valid_request_returns_contract_shape(client, auth_headers):
    resp = client.post(URL, json=turn_body(), headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert {"answer", "agent", "routeReason", "citations", "threadId", "status"} <= set(data)
    assert data["agent"] == "general"
    assert data["threadId"] == "42"
    assert data["status"] == "completed"


def test_selected_agent_is_echoed_by_stub(client, auth_headers):
    resp = client.post(URL, json=turn_body(selectedAgent="planning"), headers=auth_headers)
    assert resp.json()["agent"] == "planning"
    assert resp.json()["routeReason"] == "user selected"


def test_missing_token_returns_401_in_error_shape(client):
    resp = client.post(URL, json=turn_body())
    assert resp.status_code == 401
    body = resp.json()
    assert body["status"] == 401
    assert body["error"] == "UNAUTHORIZED"
    assert body["path"] == URL


def test_wrong_token_returns_401(client):
    resp = client.post(URL, json=turn_body(), headers={"X-Internal-Token": "wrong"})
    assert resp.status_code == 401


def test_invalid_body_returns_400_with_field_errors(client, auth_headers):
    resp = client.post(URL, json=turn_body(message="", selectedAgent="hacker"), headers=auth_headers)
    assert resp.status_code == 400
    field_errors = resp.json()["fieldErrors"]
    assert "message" in field_errors
    assert "selectedAgent" in field_errors


def test_correlation_id_is_echoed(client, auth_headers):
    headers = auth_headers | {"X-Correlation-Id": "abc-123"}
    resp = client.post(URL, json=turn_body(), headers=headers)
    assert resp.headers["X-Correlation-Id"] == "abc-123"


def test_correlation_id_is_generated_when_missing(client, auth_headers):
    resp = client.post(URL, json=turn_body(), headers=auth_headers)
    assert len(resp.headers["X-Correlation-Id"]) == 36  # a UUID