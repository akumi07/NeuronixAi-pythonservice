"""FastAPI application entry point: uv run uvicorn app.main:app --port 8001"""

import logging

from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.config import Settings, get_settings
from app.errors import register_error_handlers
from app.fakes import FakeModels
from app.graph import build_graph
from app.llm import OpenAiModels
from app.logging_setup import setup_logging
from app.middleware import CorrelationIdMiddleware
from app.state import Services
from app.turns import TurnRunner

log = logging.getLogger("app.main")


def create_services(settings: Settings) -> Services:
    if settings.fake_ai:
        log.warning("FAKE_AI is on: answers are canned")
        return Services(models=FakeModels())
    return Services(models=OpenAiModels(settings))


def create_app() -> FastAPI:
    settings = get_settings()  # fails fast at startup if INTERNAL_TOKEN is missing
    setup_logging(settings.log_level)

    app = FastAPI(title="NeuronixAI ai-service", version="0.1.0")
    app.add_middleware(CorrelationIdMiddleware)
    register_error_handlers(app)
    secrets = [settings.internal_token, settings.openai_api_key]
    app.state.runner = TurnRunner(
        build_graph(),
        create_services(settings),
        settings.turn_timeout_seconds,
        [secret.get_secret_value() for secret in secrets if secret],
    )
    app.include_router(chat_router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
