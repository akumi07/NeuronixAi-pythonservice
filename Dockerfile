# docker build -t neuronix-ai-service .
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS build
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY app app

FROM python:3.12-slim-bookworm
WORKDIR /app
# Not root, so a break-in can do less.
RUN useradd --system --no-create-home app
COPY --from=build /app /app
USER app
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 HOST=0.0.0.0
EXPOSE 8001
CMD ["python", "-m", "app"]
