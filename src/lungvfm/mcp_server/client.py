"""Synchronous in-process MCP client: the agents use the real protocol without a subprocess."""

import asyncio
import json

from mcp import Client
from mcp.server import MCPServer


class ToolCallError(RuntimeError):
    """The server rejected the call (bad arguments, unknown case)."""


class ToolClient:
    def __init__(self, server: MCPServer):
        self.server = server

    async def _call(self, name: str, arguments: dict):
        async with Client(self.server) as client:
            return await client.call_tool(name, arguments)

    async def _list(self):
        async with Client(self.server) as client:
            return await client.list_tools()

    def call(self, name: str, **arguments) -> dict:
        result = asyncio.run(self._call(name, arguments))
        if result.is_error:
            # The message is not passed on: it may quote paths
            raise ToolCallError(f"tool {name} rejected the call")
        # A tool that returns a dict sends it as one JSON text block
        return json.loads(result.content[0].text)

    def tools(self) -> dict[str, str]:
        """{name: description}"""
        return {t.name: t.description or "" for t in asyncio.run(self._list()).tools}
