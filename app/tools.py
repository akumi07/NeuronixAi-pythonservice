"""Tools of the planning agent. They run on MCP servers that an administrator has listed in MCP_SERVERS."""

import asyncio
import logging
import time
from collections.abc import Sequence
from typing import Protocol

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel, Field, SecretStr

log = logging.getLogger("app.tools")

CONNECT_SECONDS = 10
CALL_SECONDS = 30
KEEP_SECONDS = 600


class McpServer(BaseModel):
    """Only tools named here can be used, whatever else the server offers."""

    name: str = Field(pattern=r"^[a-zA-Z0-9-]{1,20}$")
    url: str = Field(pattern=r"^https?://")
    tools: list[str] = Field(min_length=1)
    token: SecretStr | None = None


class ToolBox(Protocol):
    async def load(self) -> list[BaseTool]: ...


class McpToolBox:
    def __init__(self, servers: Sequence[McpServer]):
        self._servers = servers
        self._tools: list[BaseTool] = []
        self._loaded_at: float | None = None

    async def load(self) -> list[BaseTool]:
        """Asks the servers again every few minutes. A server that does not answer is left out."""
        if self._loaded_at is None or time.monotonic() - self._loaded_at > KEEP_SECONDS:
            loaded = await asyncio.gather(*(self._load(server) for server in self._servers))
            self._tools = [tool for tools in loaded for tool in tools]
            self._loaded_at = time.monotonic()
        return self._tools

    @staticmethod
    async def _load(server: McpServer) -> list[BaseTool]:
        headers = {"Authorization": f"Bearer {server.token.get_secret_value()}"} if server.token else {}
        client = MultiServerMCPClient(
            {
                server.name: {
                    "transport": "streamable_http",
                    "url": server.url,
                    "headers": headers,
                    "timeout": CONNECT_SECONDS,
                    "sse_read_timeout": CALL_SECONDS,
                }
            }
        )
        try:
            async with asyncio.timeout(CONNECT_SECONDS):
                offered = await client.get_tools()
        except Exception as error:  # noqa: BLE001 - the library raises many types, also groups
            log.warning("MCP server %s is not available: %s", server.name, type(error).__name__)
            return []
        return [tool for tool in offered if tool.name in server.tools]
