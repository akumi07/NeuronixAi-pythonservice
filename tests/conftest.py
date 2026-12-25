import pytest
from fastapi.testclient import TestClient

TEST_TOKEN = "test-internal-token"


@pytest.fixture
def client(monkeypatch):
    # Set env BEFORE the app is built, and clear the cached settings.
    monkeypatch.setenv("INTERNAL_TOKEN", TEST_TOKEN)
    from app.config import get_settings

    get_settings.cache_clear()
    from app.main import create_app

    with TestClient(create_app()) as c:
        yield c
    get_settings.cache_clear()


@pytest.fixture
def auth_headers():
    return {"X-Internal-Token": TEST_TOKEN}