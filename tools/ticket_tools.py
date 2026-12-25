import sqlite3

import database


def _confirmation_required(action: str) -> dict[str, object]:
    return {
        "ok": False,
        "error": f"Explicit user confirmation is required before {action}; no database changes were made.",
    }


def create_ticket(
    summary: str,
    description: str,
    priority: str = "medium",
    *,
    confirmed: bool = False,
) -> dict[str, object]:
    """Create one ticket only when application code supplies confirmation."""
    if confirmed is not True:
        return _confirmation_required("creating a ticket")
    try:
        ticket = database.create_ticket(
            summary,
            description,
            priority,
            confirmed=True,
        )
    except ValueError as error:
        return {"ok": False, "error": str(error)}
    except sqlite3.Error as error:
        return {"ok": False, "error": f"Ticket database operation failed: {error}"}
    return {"ok": True, "action": "created", "ticket": ticket}


def get_ticket_status(ticket_id: str) -> dict[str, object]:
    """Return the stored record for one ticket ID."""
    try:
        ticket = database.get_ticket_status(ticket_id)
    except ValueError as error:
        return {"ok": False, "error": str(error)}
    except sqlite3.Error as error:
        return {"ok": False, "error": f"Ticket database operation failed: {error}"}
    if ticket is None:
        return {"ok": False, "error": "Ticket not found."}
    return {"ok": True, "ticket": ticket}


def update_ticket(
    ticket_id: str,
    status: str | None = None,
    priority: str | None = None,
    *,
    confirmed: bool = False,
) -> dict[str, object]:
    """Update or close a ticket only after application confirmation."""
    if confirmed is not True:
        return _confirmation_required("updating or closing a ticket")
    try:
        ticket = database.update_ticket(
            ticket_id,
            status,
            priority,
            confirmed=True,
        )
    except ValueError as error:
        return {"ok": False, "error": str(error)}
    except sqlite3.Error as error:
        return {"ok": False, "error": f"Ticket database operation failed: {error}"}
    if ticket is None:
        return {"ok": False, "error": "Ticket not found."}
    return {"ok": True, "action": "updated", "ticket": ticket}


def list_tickets(limit: int = 25) -> dict[str, object]:
    """List a bounded number of recent local tickets."""
    try:
        tickets = database.list_tickets(limit)
    except ValueError as error:
        return {"ok": False, "error": str(error)}
    except sqlite3.Error as error:
        return {"ok": False, "error": f"Ticket database operation failed: {error}"}
    return {"ok": True, "tickets": tickets, "count": len(tickets)}
