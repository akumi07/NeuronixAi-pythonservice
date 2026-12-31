"""Numbers for Prometheus: which agents are used, how fast they are, what they cost and what goes wrong.

Labels have few possible values. User ids, chat ids and texts never belong in them.
"""

import logging
import secrets
from collections.abc import Mapping
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from app.config import ModelPrice, Settings, get_settings

log = logging.getLogger("app.metrics")

TURNS = Histogram(
    "neuronix_ai_turn_seconds",
    "Time for a whole answer",
    ["agent", "outcome"],
    buckets=(0.5, 1, 2, 4, 8, 15, 30, 60, 120, 240),
)
FIRST_TEXT = Histogram(
    "neuronix_ai_first_text_seconds",
    "Time until the first text of an answer",
    ["agent"],
    buckets=(0.25, 0.5, 1, 2, 3, 5, 8, 15, 30, 60),
)
STEPS = Histogram(
    "neuronix_ai_step_seconds",
    "Time for one agent's part of a team task",
    ["agent", "status"],
    buckets=(1, 2, 4, 8, 15, 30, 60, 120),
)
ROUTES = Counter("neuronix_ai_routes", "Messages per agent, and who chose it", ["agent", "routed_by"])
ROUTING = Histogram(
    "neuronix_ai_routing_seconds",
    "Time to choose an agent",
    buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 15),
)
TOKENS = Counter("neuronix_ai_tokens", "Tokens used", ["role", "model", "direction"])
COST = Counter(
    "neuronix_ai_cost_dollars", "Estimated cost, from the prices in the settings", ["role", "model"]
)
MODEL_ERRORS = Counter("neuronix_ai_model_errors", "Failed calls to the model provider", ["role", "error"])
TOOLS = Counter("neuronix_ai_tool_calls", "Finished tool calls", ["tool", "status"])
GUARDRAILS = Counter("neuronix_ai_guardrails", "Times a guardrail stepped in", ["guardrail"])


class CostEstimate:
    def __init__(self, prices: Mapping[str, ModelPrice]):
        self._prices = prices
        self._unknown: set[str] = set()

    def add(self, role: str, model: str, input_tokens: int, output_tokens: int) -> None:
        TOKENS.labels(role, model, "input").inc(input_tokens)
        TOKENS.labels(role, model, "output").inc(output_tokens)
        price = self._prices.get(model)
        if price:
            COST.labels(role, model).inc((input_tokens * price.input + output_tokens * price.output) / 1e6)
        elif model not in self._unknown:
            self._unknown.add(model)
            log.warning("No price for %s in MODEL_PRICES, so its cost is not counted", model)


router = APIRouter()


@router.get("/metrics")
def metrics(
    settings: Annotated[Settings, Depends(get_settings)],
    authorization: Annotated[str, Header()] = "",
) -> Response:
    """Prometheus reads this. Closed while METRICS_TOKEN is not set."""
    token = settings.metrics_token
    expected = f"Bearer {token.get_secret_value()}" if token else None
    if expected is None or not secrets.compare_digest(authorization.encode(), expected.encode()):
        raise HTTPException(401, "Missing or invalid metrics token")
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
