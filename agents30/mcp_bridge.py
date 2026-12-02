"""Local MCP servers, started as subprocesses and reached over stdio, behind a plain synchronous interface.

An agent loop here is ordinary Python, while the MCP client is asynchronous. The bridge runs one event loop in a
background thread: a single task starts every server, keeps their sessions open and waits for the signal to close
them, and each list or call is sent to that loop and waited for.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).resolve().parent / "mcp_server.py"


class Servers:
    """MCP servers by name; each serves the tool definitions in its JSON file and logs calls to `log`."""

    def __init__(self, specs: dict[str, Path], log: Path, timeout_s: float = 60.0):
        self.timeout_s = timeout_s
        self.sessions: dict[str, ClientSession] = {}
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._error: BaseException | None = None
        self._main = asyncio.run_coroutine_threadsafe(self._serve(specs, log, ready), self.loop)
        if not ready.wait(timeout_s):
            raise TimeoutError("the MCP servers did not start in time")
        if self._error is not None:
            raise RuntimeError(f"the MCP servers did not start: {self._error!r}") from self._error

    async def _serve(self, specs: dict[str, Path], log: Path, ready: threading.Event) -> None:
        self._stop = asyncio.Event()
        try:
            async with AsyncExitStack() as stack:
                # the servers' own error output goes to a file: inside a notebook, sys.stderr has no file handle
                errlog = stack.enter_context(open(log.with_suffix(".stderr.log"), "a", encoding="utf-8"))
                for name, path in specs.items():
                    params = StdioServerParameters(command=sys.executable, args=[str(SERVER), name, str(path), str(log)])
                    read, write = await stack.enter_async_context(stdio_client(params, errlog=errlog))
                    session = await stack.enter_async_context(ClientSession(read, write))
                    await session.initialize()
                    self.sessions[name] = session
                ready.set()
                await self._stop.wait()
        except BaseException as e:
            self._error = e
            raise
        finally:
            ready.set()

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(self.timeout_s)

    def list_tools(self) -> dict[str, list[dict]]:
        """Every server's tools, as {server: [{"name", "description", "input_schema"}]}."""
        out = {}
        for name, session in self.sessions.items():
            res = self._run(session.list_tools())
            out[name] = [{"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
                         for t in res.tools]
        return out

    def call(self, server: str, tool: str, arguments: dict) -> tuple[str, bool]:
        """Call one tool on one server; returns (text, is_error)."""
        res = self._run(self.sessions[server].call_tool(tool, arguments))
        text = "".join(getattr(c, "text", "") for c in res.content)
        return text, bool(res.is_error)

    def close(self) -> None:
        if self._stop is not None:
            self.loop.call_soon_threadsafe(self._stop.set)
        try:
            self._main.result(self.timeout_s)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(self.timeout_s)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
