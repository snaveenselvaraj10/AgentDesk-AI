import asyncio
import logging
import os
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

import database
from rag import retrieve_knowledge as existing_retrieve_knowledge
from tools.diagnostic_tools import (
    check_service_status as existing_check_service_status,
)
from tools.diagnostic_tools import (
    check_vpn_status as existing_check_vpn_status,
)
from tools.ticket_tools import (
    get_ticket_status as existing_get_ticket_status,
)
from tools.ticket_tools import (
    list_tickets as existing_list_tickets,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE_PATH = Path(
    os.getenv(
        "AGENTDESK_DATABASE_PATH",
        str(PROJECT_ROOT / "data" / "tickets.db"),
    )
).resolve()
database.DATABASE_PATH = DATABASE_PATH

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    stream=sys.stderr,
)

mcp = FastMCP(
    "agentdesk-it-support",
    instructions="Read-only AgentDesk IT support tools. No ticket writes are exposed.",
)


@mcp.tool()
async def retrieve_knowledge(query: str, top_k: int = 3) -> dict:
    """Retrieve relevant fictional IT support documentation."""
    result = await asyncio.to_thread(existing_retrieve_knowledge, query, top_k)
    if result.get("error") is not None:
        result["retrieval_status"] = "failure"
    elif not result.get("results"):
        result["retrieval_status"] = "empty"
    else:
        result["retrieval_status"] = "success"
    return result


@mcp.tool()
def check_vpn_status() -> dict:
    """Return an explicitly labeled simulated VPN diagnostic."""
    return existing_check_vpn_status()


@mcp.tool()
def check_service_status(service_name: str) -> dict:
    """Return an explicitly labeled simulated service diagnostic."""
    return existing_check_service_status(service_name)


@mcp.tool()
def get_ticket_status(ticket_id: str) -> dict:
    """Read one local ticket record without changing it."""
    return existing_get_ticket_status(ticket_id)


@mcp.tool()
def list_tickets(limit: int = 25) -> dict:
    """Read a bounded list of local tickets without changing them."""
    return existing_list_tickets(limit)


if __name__ == "__main__":
    if sys.platform == "win32":
        # Native NumPy/SciPy initialization can block behind the STDIO reader.
        # Load BLAS before opening the pipe, leaving the embedding model lazy.
        from importlib import import_module

        import_module("scipy.linalg")
    mcp.run(transport="stdio")
