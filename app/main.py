"""FastAPI application entry point: uv run uvicorn app.main:app --port 8001"""

from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.config import get_settings
from app.errors import register_error_handlers
from app.logging_setup import setup_logging
from app.middleware import CorrelationIdMiddleware


def create_app() -> FastAPI:
    settings = get_settings()  # fails fast at startup if INTERNAL_TOKEN is missing
    setup_logging(settings.log_level)

    app = FastAPI(title="NeuronixAI ai-service", version="0.1.0")
    app.add_middleware(CorrelationIdMiddleware)
    register_error_handlers(app)
    app.include_router(chat_router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()