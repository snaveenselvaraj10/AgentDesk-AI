import asyncio
import json
import logging
import sys
import time
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import database
from mcp.client.stdio import StdioServerParameters

from google.adk.tools.mcp_tool.mcp_session_manager import (
    StdioConnectionParams,
)
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset

logger = logging.getLogger("agentdesk.mcp")
PROJECT_ROOT = Path(__file__).resolve().parent
MCP_SERVER_PATH = (PROJECT_ROOT / "mcp_server.py").resolve()
MCP_TIMEOUT_SECONDS = 60.0
RETRIEVAL_TIMEOUT_SECONDS = 120.0
READ_ONLY_MCP_TOOLS = [
    "retrieve_knowledge",
    "check_vpn_status",
    "check_service_status",
    "get_ticket_status",
    "list_tickets",
]


async def initialize_mcp_connections(toolset: McpToolset) -> bool:
    """Discover MCP tools once before parallel workflow execution."""
    try:
        tools = await asyncio.wait_for(
            toolset.get_tools(),
            timeout=MCP_TIMEOUT_SECONDS,
        )
        logger.debug("MCP initialized with %d read-only tools.", len(tools))
        print("[trace] MCP server ready")
        return True
    except Exception as error:
        logger.debug(
            "MCP startup failed: %s",
            error,
            exc_info=True,
        )
        print("[trace] MCP server startup failed")
        return False


def create_mcp_toolset() -> McpToolset:
    database_path = Path(database.DATABASE_PATH).resolve()
    server_env = {
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONPATH": str(PROJECT_ROOT),
        "HF_HOME": str((PROJECT_ROOT / ".model_cache").resolve()),
        "AGENTDESK_DATABASE_PATH": str(database_path),
        "SENTENCE_TRANSFORMERS_HOME": str(
            (PROJECT_ROOT / ".model_cache").resolve()
        ),
    }
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable,
                args=[str(MCP_SERVER_PATH)],
                cwd=PROJECT_ROOT,
                env=server_env,
            ),
            # ADK uses this for STDIO reads as well as connection setup.
            timeout=RETRIEVAL_TIMEOUT_SECONDS,
        ),
        tool_filter=READ_ONLY_MCP_TOOLS,
        errlog=sys.stderr,
    )


_active_toolset = ContextVar("active_toolset", default=None)
_observer = ContextVar("tool_observer", default=None)
_retrievals = ContextVar("retrievals", default=None)


@asynccontextmanager
async def mcp_connection(toolset: McpToolset):
    """Share ADK's local session with terminal reads on the same event loop."""
    params = toolset.connection_params.server_params
    params.env["AGENTDESK_DATABASE_PATH"] = str(Path(database.DATABASE_PATH).resolve())
    token = _active_toolset.set(toolset)
    try:
        ready = await initialize_mcp_connections(toolset)
        yield ready
    finally:
        _active_toolset.reset(token)
        await toolset.close()


@contextmanager
def mcp_request():
    """Parallel ADK tasks inherit one cache, discarded after this turn."""
    token = _retrievals.set((asyncio.Lock(), {}))
    try:
        yield
    finally:
        _retrievals.reset(token)


@contextmanager
def observe_tools(callback):
    """Observe actual tool executions in one request, excluding cache hits."""
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


async def _invoke(tool, arguments, context=None) -> dict[str, Any]:
    started = time.perf_counter()
    result = await _read_tool(tool, arguments, context)
    observer = _observer.get()
    if observer is not None:
        observer(tool.name, result, (time.perf_counter() - started) * 1000)
    return result


async def _read_tool(tool, arguments, context) -> dict[str, Any]:
    try:
        timeout = (
            RETRIEVAL_TIMEOUT_SECONDS
            if tool.name == "retrieve_knowledge"
            else MCP_TIMEOUT_SECONDS
        )
        async with asyncio.timeout(timeout):
            result = await tool.run_async(args=arguments, tool_context=context)
        if not result.get("isError"):
            parsed = result.get("structuredContent")
            if parsed is None and result.get("content"):
                parsed = json.loads(result["content"][0]["text"])
            if isinstance(parsed, dict):
                return parsed
    except TimeoutError:
        return {"ok": False, "status": "timeout", "error": f"MCP {tool.name} timed out."}
    except Exception:
        logger.debug("MCP %s failed", tool.name, exc_info=True)
    return {"ok": False, "status": "mcp_error", "error": f"MCP {tool.name} execution failed."}


async def run_workflow_tool(tool, args, tool_context):
    """ADK before-tool callback. Returning a result skips default execution."""
    if tool.name not in READ_ONLY_MCP_TOOLS:
        return None
    cache = _retrievals.get()
    if tool.name != "retrieve_knowledge" or cache is None:
        return await _invoke(tool, args, tool_context)
    lock, results = cache
    key = json.dumps({"top_k": 3, **args}, sort_keys=True)
    async with lock:
        if key not in results:
            results[key] = await _invoke(tool, args, tool_context)
        else:
            print("[trace] Reused retrieval within this request")
        return dict(results[key])


async def call_mcp_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Use the chat connection or own a short-lived standalone toolset."""
    if tool_name not in READ_ONLY_MCP_TOOLS:
        return {"ok": False, "error": "This MCP tool is not allowed."}

    started = time.perf_counter()
    shared = _active_toolset.get()
    toolset = shared or create_mcp_toolset()
    try:
        for attempt in range(2):
            try:
                async with asyncio.timeout(MCP_TIMEOUT_SECONDS):
                    tools = await toolset.get_tools()
                tool = next(item for item in tools if item.name == tool_name)
                result = await run_workflow_tool(tool, arguments, None)
                break
            except Exception as error:
                logger.debug("MCP discovery failed", exc_info=True)
                if attempt == 0:
                    await toolset.close()
                    continue
                status = "timeout" if isinstance(error, TimeoutError) else "mcp_error"
                result = {"ok": False, "status": status, "error": f"MCP {tool_name} failed ({status})."}
    finally:
        if shared is None:
            await toolset.close()

    elapsed = max(1, int((time.perf_counter() - started) * 1000))
    outcome = "failed" if result.get("ok") is False or result.get("error") else "completed"
    print(f"[trace] MCP -> {tool_name} {outcome} in {elapsed} ms (retry={attempt})")
    return result
