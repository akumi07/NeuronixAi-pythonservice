"""JSON logs that always include the current request's correlation id."""

import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime

# Holds the correlation id for the request currently being handled.
# Like Spring's MDC (Mapped Diagnostic Context), but safe for async code.
correlation_id_var: ContextVar[str] = ContextVar("correlation_id", default="-")


# Values that log calls may add with extra={...}, for counting and charts.
EXTRA_FIELDS = (
    "agent",
    "routedBy",
    "buildFromDocuments",
    "routingMs",
    "outcome",
    "inputTokens",
    "outputTokens",
    "turnMs",
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "correlationId": correlation_id_var.get(),
            "message": record.getMessage(),
        }
        entry |= {key: getattr(record, key) for key in EXTRA_FIELDS if hasattr(record, key)}
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    # These log every request to OpenAI and others, including addresses.
    for name in ("httpx", "httpx2", "httpcore", "openai", "mcp"):
        logging.getLogger(name).setLevel(logging.WARNING)
