"""A small MCP server for the course: it serves tool definitions from a JSON file and logs every call it receives.

    python agents30/mcp_server.py <server name> <tools.json> <calls.jsonl>

The tools do no work: each call is written to the log with its arguments and acknowledged. That is all a
function-calling test needs, since the call itself is what gets scored. The script imports only the MCP package,
so it runs as its own process with nothing from the course on its path.
"""

from __future__ import annotations

import asyncio
import json
import sys

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server


def main() -> None:
    name, tools_path, log_path = sys.argv[1:4]
    with open(tools_path, encoding="utf-8") as f:
        defs = json.load(f)
    tools = [types.Tool(name=d["name"], description=d["description"], input_schema=d["input_schema"]) for d in defs]
    known = {t.name for t in tools}

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=tools)

    async def call_tool(ctx, params):
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(json.dumps({"server": name, "tool": params.name, "arguments": params.arguments}) + "\n")
        if params.name not in known:
            return types.CallToolResult(content=[types.TextContent(type="text", text=f"unknown tool {params.name}")],
                                        is_error=True)
        text = json.dumps({"status": "received", "server": name, "tool": params.name})
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)])

    server = Server(name, on_list_tools=list_tools, on_call_tool=call_tool)

    async def run() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    asyncio.run(run())


if __name__ == "__main__":
    main()
