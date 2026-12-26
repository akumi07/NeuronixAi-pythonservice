# NeuronixAI AI service

Runs the AI agents of NeuronixAI. Built with Python 3.12, FastAPI and LangGraph. Only the
[Java backend](https://github.com/akumi07/NeuronixAI) calls it; browsers never do.

## Run
You need [uv](https://docs.astral.sh/uv/). Copy `.env.example` to `.env` and set `INTERNAL_TOKEN` to the same value as in
the backend (at least 32 characters). Set `OPENAI_API_KEY`, or `FAKE_AI=true` to try the app without paying for AI.
```
uv sync
uv run python -m app
```
Check it with `GET http://localhost:8001/health`. `/health/ready` also needs a model: an `OPENAI_API_KEY` or `FAKE_AI=true`.

## How a chat turn works
1. **Guard** (`app/guardrails.py`): refuses harmful requests and attempts to read or change the instructions.
2. **Route** (`app/routing.py`): the user's choice wins. Otherwise a small model picks the agent, or keywords if that
   model fails.
3. **Agent** (`app/agents/`): streams its answer.
   - *General, Coding* answer with one model call.
   - *Planning* can first call tools on the MCP servers listed in `MCP_SERVERS`.
   - *Research* searches the web with Tavily, reads the best pages and names its sources. It needs `TAVILY_API_KEY`.
   - *Knowledge* asks the backend for passages from the attached documents and answers only from them, with sources.
   - "Build this from my PDF" runs three stages: requirements, plan, code.
4. **Output guard**: removes keys and our own instructions from the answer before it is sent.

`POST /internal/v1/chat/stream` sends events (`route`, `stage`, `tool`, `token`, then `done` or `error`).
`POST /internal/v1/chat/turn` returns the same turn as one JSON answer.
`DELETE /internal/v1/chat/threads/{conversationId}` forgets an unfinished task. All are described in the backend repo in
`docs/contracts/ai-service.yaml`; change that file and `app/contracts.py` together.

## Pause and continue
The three-stage task saves its progress after each stage. If it stops (the user stops it, OpenAI fails, time runs out or
a service restarts), a request with `resume: true` goes on with the next stage. Progress is deleted when a task is
finished. Set `CHECKPOINT_DB_URL` to keep it in PostgreSQL; otherwise it is kept in memory. Tasks that are never
continued stay until the next message in that chat or until the chat is deleted.

## Metrics
`GET /metrics` has numbers for Prometheus: routes, time per answer, tokens, estimated cost, model errors, tool calls and
guardrails (`app/metrics.py`). Set `METRICS_TOKEN`, and let Prometheus send it as a bearer token. While it is blank, the
address is closed. The cost uses `MODEL_PRICES`; add your model there if it is not `gpt-4o-mini`. The Grafana dashboard
is in the backend repo in `docker/monitoring`.

## Deployment
`docker build -t neuronix-ai-service .` makes the container. It listens on `PORT` (default 8001). `ENV_FILE` can name a
mounted file with the settings, so that a hosting platform needs only one secret. `.github/workflows/deploy.yml` puts
every merge into `main` on Google Cloud Run once the repository variables are set. All steps are in `DEPLOYMENT.md` in the
backend repo.

## Test
```
uv run pytest -q
uv run ruff check .
uv run python -m evals.routing            # how often keywords pick the right agent
uv run python -m evals.routing --model    # the same for the real model; needs OPENAI_API_KEY
```
Tests never call OpenAI or other services. The PostgreSQL test needs `TEST_DB_URL`; without it, it is skipped.

## Rules
- Add dependencies only with `uv add` (dev: `uv add --dev`); commit `pyproject.toml` and `uv.lock` together.
- Never commit `.venv/` or `.env`.
- Python never searches documents itself; it asks the Java backend.
