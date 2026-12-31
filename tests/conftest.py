import json

import pytest
from fastapi.testclient import TestClient

from app.fakes import FakeModels
from app.routing import RouterAnswer

TEST_TOKEN = "test-internal-token"
STREAM = "/internal/v1/chat/stream"
TURN = "/internal/v1/chat/turn"


@pytest.fixture
def client(monkeypatch):
    # Set env BEFORE the app is built, and clear the cached settings.
    monkeypatch.setenv("INTERNAL_TOKEN", TEST_TOKEN)
    monkeypatch.setenv("FAKE_AI", "true")
    monkeypatch.setenv("FAKE_JAVA", "true")
    from app.config import get_settings

    get_settings.cache_clear()
    from app.main import create_app

    with TestClient(create_app()) as c:
        yield c
    get_settings.cache_clear()


@pytest.fixture
def services(client):
    return client.app.state.runner._services


@pytest.fixture
def models(services) -> FakeModels:
    return services.models


@pytest.fixture
def auth_headers():
    return {"X-Internal-Token": TEST_TOKEN}


@pytest.fixture
def ask(client, auth_headers):
    """Streams one turn and returns its events as (name, data)."""

    def send(message="Hello", **fields) -> list[tuple[str, dict]]:
        response = client.post(STREAM, json=turn_body(message=message, **fields), headers=auth_headers)
        assert response.status_code == 200, response.text
        events = []
        for block in response.text.strip().split("\n\n"):
            name, data = block.split("\n", 1)
            events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
        return events

    return send


def routed(*agents: str, reason="Because.", sure=True, needs_documents=False) -> RouterAnswer:
    """What the router model answers."""
    return RouterAnswer(agents=list(agents), reason=reason, sure=sure, needs_documents=needs_documents)


def turn_body(**overrides) -> dict:
    return {
        "requestId": "req-1",
        "userId": 7,
        "conversationId": 42,
        "message": "Good morning",
    } | overrides
