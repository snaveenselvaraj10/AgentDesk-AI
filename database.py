import re
import sqlite3
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_ROOT / "data" / "tickets.db"
PRIORITIES = {"low", "medium", "high", "critical"}
STATUSES = {"open", "in_progress", "pending", "resolved", "closed"}
TICKET_ID_PATTERN = re.compile(r"TKT-[0-9A-F]{32}\Z")

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    summary TEXT NOT NULL,
    description TEXT NOT NULL,
    priority TEXT NOT NULL CHECK (priority IN ('low', 'medium', 'high', 'critical')),
    status TEXT NOT NULL CHECK (status IN ('open', 'in_progress', 'pending', 'resolved', 'closed')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""

_CREATE_MEMORY_TABLE = """
CREATE TABLE IF NOT EXISTS conversation_memory (
    user_id TEXT PRIMARY KEY,
    issue_summary TEXT,
    last_ticket_id TEXT,
    updated_at TEXT NOT NULL
)
"""
MEMORY_ISSUE_SUMMARIES = {
    "Laptop hardware support",
    "VPN support",
    "Windows support",
    "Outlook support",
    "Network connectivity support",
    "Password and MFA support",
    "Software installation support",
    "GitHub access support",
    "IT incident escalation support",
    "General IT support",
}


@contextmanager
def _connection(
    database_path: str | Path | None = None,
) -> Generator[sqlite3.Connection, None, None]:
    path = Path(database_path) if database_path is not None else DATABASE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=5)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            connection.execute(_CREATE_TABLE)
            connection.execute(_CREATE_MEMORY_TABLE)
            yield connection
    finally:
        connection.close()


def _required_text(value: object, field: str, max_length: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} is required.")
    normalized = value.strip()
    if len(normalized) > max_length:
        raise ValueError(f"{field} must be {max_length} characters or fewer.")
    return normalized


def _choice(value: object, field: str, allowed_values: set[str]) -> str:
    if not isinstance(value, str) or value.strip().lower() not in allowed_values:
        options = ", ".join(sorted(allowed_values))
        raise ValueError(f"{field} must be one of: {options}.")
    return value.strip().lower()


def _ticket_id(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("ticket_id must be a TKT- ID.")
    normalized = value.strip().upper()
    if not TICKET_ID_PATTERN.fullmatch(normalized):
        raise ValueError("ticket_id must be TKT- followed by 32 hexadecimal characters.")
    return normalized


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def initialize_database(database_path: str | Path | None = None) -> None:
    """Create the ticket and minimal conversation-memory tables if needed."""
    with _connection(database_path):
        pass


def get_conversation_memory(
    user_id: str,
    *,
    database_path: str | Path | None = None,
) -> dict[str, str | None]:
    """Return one user's minimal issue and ticket context."""
    normalized_user_id = _required_text(user_id, "user_id", 120)
    with _connection(database_path) as connection:
        row = connection.execute(
            "SELECT issue_summary, last_ticket_id FROM conversation_memory "
            "WHERE user_id = ?",
            (normalized_user_id,),
        ).fetchone()
    if row is None:
        return {"issue_summary": None, "last_ticket_id": None}
    return {
        "issue_summary": row["issue_summary"],
        "last_ticket_id": row["last_ticket_id"],
    }


def save_conversation_memory(
    user_id: str,
    *,
    issue_summary: str | None = None,
    last_ticket_id: str | None = None,
    database_path: str | Path | None = None,
) -> None:
    """Persist only an allow-listed issue summary and/or validated ticket ID."""
    normalized_user_id = _required_text(user_id, "user_id", 120)
    if issue_summary is not None and issue_summary not in MEMORY_ISSUE_SUMMARIES:
        raise ValueError("issue_summary must be a supported, non-sensitive category.")
    normalized_ticket_id = _ticket_id(last_ticket_id) if last_ticket_id else None
    if issue_summary is None and normalized_ticket_id is None:
        raise ValueError("Provide an issue_summary or last_ticket_id.")

    now = _timestamp()
    with _connection(database_path) as connection:
        connection.execute(
            """
            INSERT INTO conversation_memory (
                user_id, issue_summary, last_ticket_id, updated_at
            ) VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                issue_summary = COALESCE(excluded.issue_summary, issue_summary),
                last_ticket_id = COALESCE(excluded.last_ticket_id, last_ticket_id),
                updated_at = excluded.updated_at
            """,
            (
                normalized_user_id,
                issue_summary,
                normalized_ticket_id,
                now,
            ),
        )


def clear_issue_summary(
    user_id: str,
    *,
    database_path: str | Path | None = None,
) -> None:
    """Clear the durable issue category while retaining ticket references."""
    normalized_user_id = _required_text(user_id, "user_id", 120)
    with _connection(database_path) as connection:
        connection.execute(
            "UPDATE conversation_memory SET issue_summary = NULL, updated_at = ? "
            "WHERE user_id = ?",
            (_timestamp(), normalized_user_id),
        )


def create_ticket(
    summary: str,
    description: str,
    priority: str = "medium",
    *,
    confirmed: bool = False,
    database_path: str | Path | None = None,
) -> dict[str, str]:
    """Persist a ticket after the application confirms the user's request."""
    if confirmed is not True:
        raise PermissionError("Explicit user confirmation is required before creating a ticket.")

    normalized_summary = _required_text(summary, "summary", 120)
    normalized_description = _required_text(description, "description", 2000)
    normalized_priority = _choice(priority, "priority", PRIORITIES)
    ticket_id = f"TKT-{uuid.uuid4().hex.upper()}"
    now = _timestamp()

    with _connection(database_path) as connection:
        connection.execute(
            """
            INSERT INTO tickets (
                ticket_id, summary, description, priority, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_id,
                normalized_summary,
                normalized_description,
                normalized_priority,
                "open",
                now,
                now,
            ),
        )
        row = connection.execute(
            "SELECT * FROM tickets WHERE ticket_id = ?",
            (ticket_id,),
        ).fetchone()
    return dict(row)


def get_ticket_status(
    ticket_id: str,
    *,
    database_path: str | Path | None = None,
) -> dict[str, str] | None:
    """Return one ticket by ID, or None when it does not exist."""
    normalized_id = _ticket_id(ticket_id)
    with _connection(database_path) as connection:
        row = connection.execute(
            "SELECT * FROM tickets WHERE ticket_id = ?",
            (normalized_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def update_ticket(
    ticket_id: str,
    status: str | None = None,
    priority: str | None = None,
    *,
    confirmed: bool = False,
    database_path: str | Path | None = None,
) -> dict[str, str] | None:
    """Update a ticket's status or priority after explicit confirmation."""
    if confirmed is not True:
        raise PermissionError("Explicit user confirmation is required before updating a ticket.")

    normalized_id = _ticket_id(ticket_id)
    normalized_status = _choice(status, "status", STATUSES) if status is not None else None
    normalized_priority = _choice(priority, "priority", PRIORITIES) if priority is not None else None
    if normalized_status is None and normalized_priority is None:
        raise ValueError("Provide a status or priority to update.")

    assignments = []
    values: list[str] = []
    if normalized_status is not None:
        assignments.append("status = ?")
        values.append(normalized_status)
    if normalized_priority is not None:
        assignments.append("priority = ?")
        values.append(normalized_priority)
    assignments.append("updated_at = ?")
    values.extend([_timestamp(), normalized_id])

    with _connection(database_path) as connection:
        cursor = connection.execute(
            f"UPDATE tickets SET {', '.join(assignments)} WHERE ticket_id = ?",
            values,
        )
        if cursor.rowcount == 0:
            return None
        row = connection.execute(
            "SELECT * FROM tickets WHERE ticket_id = ?",
            (normalized_id,),
        ).fetchone()
    return dict(row)


def list_tickets(
    limit: int = 25,
    *,
    database_path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Return the newest tickets up to the requested bounded limit."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer from 1 to 100.")
    with _connection(database_path) as connection:
        rows = connection.execute(
            "SELECT * FROM tickets ORDER BY created_at DESC, ticket_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def find_tickets_by_status(
    status: str,
    *,
    database_path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Return all tickets with one status for unambiguous context lookups."""
    normalized_status = _choice(status, "status", STATUSES)
    with _connection(database_path) as connection:
        rows = connection.execute(
            "SELECT * FROM tickets WHERE status = ? "
            "ORDER BY created_at DESC, ticket_id DESC",
            (normalized_status,),
        ).fetchall()
    return [dict(row) for row in rows]
