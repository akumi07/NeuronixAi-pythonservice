"""FastAPI application entry point: uv run uvicorn app.main:app --port 8001"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response

from app.api.chat import router as chat_router
from app.checkpoints import open_checkpoints
from app.config import Settings, get_settings
from app.errors import register_error_handlers
from app.fakes import FakeDocuments, FakeModels, FakeToolBox, FakeWeb
from app.graph import build_graph
from app.java_client import JavaDocumentSearch
from app.llm import OpenAiModels
from app.logging_setup import setup_logging
from app.metrics import router as metrics_router
from app.middleware import CorrelationIdMiddleware
from app.state import Services
from app.tools import McpToolBox
from app.turns import TurnRunner
from app.web import TavilySearch, WebSearch

log = logging.getLogger("app.main")


def create_web(settings: Settings) -> WebSearch | None:
    if settings.fake_ai:
        return FakeWeb()
    if settings.tavily_api_key is None:
        return None
    return TavilySearch(settings.tavily_api_key.get_secret_value(), settings.research_allowed_domains)


def create_services(settings: Settings) -> Services:
    if settings.fake_ai or settings.fake_java:
        log.warning("Test mode: FAKE_AI=%s, FAKE_JAVA=%s", settings.fake_ai, settings.fake_java)
    return Services(
        models=FakeModels() if settings.fake_ai else OpenAiModels(settings),
        documents=FakeDocuments()
        if settings.fake_java
        else JavaDocumentSearch(settings.java_base_url, settings.internal_token.get_secret_value()),
        tools=FakeToolBox() if settings.fake_ai else McpToolBox(settings.mcp_servers),
        web=create_web(settings),
    )


def create_app() -> FastAPI:
    settings = get_settings()  # fails fast at startup if INTERNAL_TOKEN is missing
    setup_logging(settings.log_level)
    secrets = [
        settings.internal_token,
        settings.openai_api_key,
        settings.tavily_api_key,
        settings.checkpoint_db_url,
        settings.metrics_token,
        *(server.token for server in settings.mcp_servers),
    ]

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        url = settings.checkpoint_db_url
        async with open_checkpoints(url.get_secret_value() if url else None) as checkpoints:
            app.state.runner = TurnRunner(
                build_graph(checkpoints),
                create_services(settings),
                settings.turn_timeout_seconds,
                [secret.get_secret_value() for secret in secrets if secret],
                settings.max_model_calls_per_turn,
                settings.max_tokens_per_turn,
            )
            yield

    app = FastAPI(title="NeuronixAI ai-service", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CorrelationIdMiddleware)
    register_error_handlers(app)
    app.include_router(chat_router)
    app.include_router(metrics_router)

    @app.get("/health")
    def health() -> dict[str, str]:
        """The process works."""
        return {"status": "ok"}

    @app.get("/health/ready")
    def ready(response: Response) -> dict[str, str]:
        """It can also answer chat messages. Does not call OpenAI or the database, so a sleeping database sleeps on."""
        if settings.fake_ai or settings.openai_api_key:
            return {"status": "ready"}
        response.status_code = 503
        return {"status": "not ready"}

    return app


app = create_app()
