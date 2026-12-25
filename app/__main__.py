"""Starts the service: uv run python -m app"""

import asyncio
import os
import sys

import uvicorn


def new_event_loop() -> asyncio.AbstractEventLoop:
    # The database driver does not work with the default event loop of Windows.
    return asyncio.SelectorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8001")),
        loop="app.__main__:new_event_loop",
        access_log=False,  # the middleware writes one line per request
    )
