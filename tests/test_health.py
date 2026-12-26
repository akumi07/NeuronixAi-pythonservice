from fastapi.testclient import TestClient

from app.config import get_settings


def test_health_returns_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_is_ready_only_with_a_model(client, monkeypatch):
    from app.main import create_app

    assert client.get("/health/ready").json() == {"status": "ready"}

    monkeypatch.setenv("FAKE_AI", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()
    with TestClient(create_app()) as without_key:
        assert without_key.get("/health").status_code == 200
        assert without_key.get("/health/ready").status_code == 503
