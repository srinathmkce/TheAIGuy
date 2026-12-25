"""Load MCP tools into LangChain.

If MCP_URL is set we connect to that server. Otherwise we start our career-tracker server once as a background
streamable-HTTP process (works in Jupyter, uvicorn and tests, unlike stdio which needs a real stderr).
"""
from __future__ import annotations

import atexit
import os
import socket
import subprocess
import sys
import time

from langchain_mcp_adapters.client import MultiServerMCPClient

PORT = int(os.getenv("MCP_PORT", "8766"))
_proc: subprocess.Popen | None = None


def _listening(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def ensure_server() -> str:
    """Return the MCP URL, starting the local career-tracker server if nothing is listening yet."""
    global _proc
    url = os.getenv("MCP_URL")
    if url:
        return url
    if not _listening(PORT):
        _proc = subprocess.Popen([sys.executable, "-m", "career_pilot.mcp.server", "--http", str(PORT)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        atexit.register(lambda: _proc and _proc.terminate())
        for _ in range(60):
            if _listening(PORT):
                break
            time.sleep(0.5)
    return f"http://127.0.0.1:{PORT}/mcp"


def client() -> MultiServerMCPClient:
    return MultiServerMCPClient({"career-tracker": {"transport": "streamable_http", "url": ensure_server()}},
                                tool_name_prefix=True)


async def load_mcp_tools() -> dict:
    tools = await client().get_tools()
    # prefixed names (career-tracker_save_roadmap) keep MCP-internal tool events distinct from the agent-facing wrappers
    return {t.name.split("_", 1)[1]: t for t in tools}
