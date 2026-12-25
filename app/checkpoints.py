"""Remembers unfinished tasks, so that a user can say "continue" later, also after a restart."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

log = logging.getLogger("app.checkpoints")

SCHEMA = "ai_checkpoints"  # apart from the tables of the Java backend
IDLE_SECONDS = 60  # then the connection closes, so that a serverless database can sleep


@asynccontextmanager
async def open_checkpoints(url: str | None) -> AsyncIterator[BaseCheckpointSaver]:
    if url is None:
        log.info("CHECKPOINT_DB_URL is not set: unfinished tasks are lost when this service restarts")
        yield InMemorySaver()
        return

    async def use_schema(connection: AsyncConnection) -> None:
        await connection.execute(f"SET search_path TO {SCHEMA}")

    async with await AsyncConnection.connect(url, autocommit=True) as connection:
        await connection.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
    async with AsyncConnectionPool(
        url,
        min_size=0,
        max_size=5,
        max_idle=IDLE_SECONDS,
        timeout=10,
        configure=use_schema,
        check=AsyncConnectionPool.check_connection,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=False,
    ) as pool:
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
        yield saver
