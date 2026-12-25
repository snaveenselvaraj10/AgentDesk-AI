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
    """Create the persistent tickets table if it does not exist."""
    with _connection(database_path):
        pass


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
