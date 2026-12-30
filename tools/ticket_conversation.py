import re
import uuid
from typing import Any

from google.adk.events import Event, EventActions
from google.adk.sessions import InMemorySessionService
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.genai import types

import database
from agents.workflow import SESSION_EVENT_AUTHOR
from mcp_integration import call_mcp_tool
from tools.ticket_tools import (
    create_ticket,
    update_ticket,
)

PENDING_TICKET_ACTION_KEY = "pending_ticket_action"
LAST_REFERENCED_TICKET_KEY = "last_referenced_ticket_id"
TICKET_ID_PATTERN = re.compile(r"\bTKT-[0-9A-F]{32}\b", re.IGNORECASE)
OPEN_TICKET_REFERENCE_PATTERN = re.compile(
    r"\b(?:my|an?|the)\s+open\s+ticket\b",
    re.IGNORECASE,
)
CREATE_PATTERN = re.compile(
    r"\b(?:create|open|raise|submit)\s+(?:(?:me|a|an|new)\s+)*ticket\b",
    re.IGNORECASE,
)
UPDATE_PATTERN = re.compile(
    r"\b(?:update|change|modify|set|close|resolve)\b",
    re.IGNORECASE,
)
STATUS_QUERY_PATTERN = re.compile(
    r"\b(?:status|progress|check|look up|find)\b",
    re.IGNORECASE,
)
LIST_QUERY_PATTERN = re.compile(r"\b(?:list|show|display)\b", re.IGNORECASE)
PRIORITY_PATTERN = re.compile(
    r"\b(?:priority\s*(?:to|is|=)?\s*(low|medium|high|critical)|"
    r"(low|medium|high|critical)\s+priority)\b",
    re.IGNORECASE,
)
AFFIRMATIVE_RESPONSES = {
    "yes",
    "yes please",
    "yes create it",
    "yes create it please",
    "yes update it",
    "yes update it please",
    "yes close it",
    "yes close it please",
    "confirm",
    "confirmed",
}
CANCELLATION_PATTERN = re.compile(r"^(?:no\b|cancel\b|stop\b)", re.IGNORECASE)


def _ticket_id(text: str) -> str | None:
    match = TICKET_ID_PATTERN.search(text)
    return match.group(0).upper() if match else None


def _priority(text: str) -> str | None:
    match = PRIORITY_PATTERN.search(text)
    if match is None:
        return None
    return (match.group(1) or match.group(2)).lower()


def _status(text: str) -> str | None:
    if re.search(r"\b(?:solved|solve|resolve)\b", text, re.IGNORECASE):
        return "resolved"
    status_pattern = r"(open|pending|resolved|closed|in[\s_-]+progress)"
    normalized = re.sub(r"[\s_-]+", " ", text.strip().lower())
    if normalized in {"open", "pending", "resolved", "closed", "in progress"}:
        return normalized.replace(" ", "_")
    match = re.search(
        rf"\bstatus\s*(?:to|is|=|:)?\s*{status_pattern}\b"
        rf"|\b(?:set|change|update)\b.*?\bto\s+{status_pattern}\b",
        text,
        re.IGNORECASE,
    )
    if match is None:
        return None
    value = match.group(1) or match.group(2) or match.group(3)
    return re.sub(r"[\s-]+", "_", value.lower())


def _create_summary(text: str) -> str | None:
    match = re.search(
        r"\b(?:for|about|regarding)\s+(?:(?:my|the|a|an|this)\s+)?(.+)",
        text,
        re.IGNORECASE,
    )
    if match is None:
        match = re.search(r"\bticket\s*[:,-]\s*(.+)", text, re.IGNORECASE)
    if match is None:
        return None
    summary = PRIORITY_PATTERN.sub("", match.group(1)).strip(" \t,.;:!?")
    if len(summary) > 120:
        return None
    return summary or None


def _new_action(
    text: str,
    last_ticket_id: str | None = None,
) -> dict[str, Any] | None:
    identifier = _ticket_id(text)
    refers_to_previous_ticket = bool(
        last_ticket_id
        and re.search(r"\b(?:this|that|it|same)\b", text, re.IGNORECASE)
    )
    if (
        UPDATE_PATTERN.search(text)
        and ("ticket" in text.lower() or identifier or refers_to_previous_ticket)
    ):
        status = _status(text)
        if status is None and re.search(r"\bclose\b", text, re.IGNORECASE):
            status = "closed"
        action: dict[str, Any] = {
            "action": "update",
            "ticket_id": identifier or (
                last_ticket_id if refers_to_previous_ticket else None
            ),
            "status": status,
            "priority": _priority(text),
        }
        action["phase"] = (
            "collect_ticket_id"
            if action["ticket_id"] is None
            else "awaiting_confirmation"
            if action["status"] is not None or action["priority"] is not None
            else "collect_update"
        )
        return action

    if LIST_QUERY_PATTERN.search(text) and re.search(
        r"\btickets\b", text, re.IGNORECASE
    ):
        return {"action": "list"}

    if TICKET_ID_PATTERN.fullmatch(text.strip()) or (
        STATUS_QUERY_PATTERN.search(text)
        and ("ticket" in text.lower() or identifier or refers_to_previous_ticket)
    ):
        ticket_id = identifier or (
            last_ticket_id if refers_to_previous_ticket else None
        )
        return {
            "action": "status",
            "ticket_id": ticket_id,
            "phase": "collect_ticket_id" if ticket_id is None else "execute",
        }

    if CREATE_PATTERN.search(text):
        summary = _create_summary(text)
        return {
            "action": "create",
            "summary": summary,
            "description": None,
            "priority": _priority(text) or "medium",
            "phase": "collect_description" if summary else "collect_summary",
        }
    return None


def _confirmation_prompt(action: dict[str, Any]) -> str:
    if action["action"] == "create":
        return (
            f"Ready to create a ticket: {action['summary']} "
            f"(priority: {action['priority']}). "
            "Type YES, 'Yes, create it', or NO. Do not include passwords or secrets."
        )
    changes = []
    if action.get("status") is not None:
        changes.append(f"status to {action['status']}")
    if action.get("priority") is not None:
        changes.append(f"priority to {action['priority']}")
    return (
        f"Ready to update ticket {action['ticket_id']} "
        f"({', '.join(changes)}). Type YES, 'Yes, update it', or NO."
    )


def _action_parameters(action: dict[str, Any]) -> dict[str, object]:
    keys = ("action", "ticket_id", "summary", "description", "priority", "status")
    return {key: action[key] for key in keys if key in action}


def _store_confirmation(action: dict[str, Any]) -> None:
    action["confirmation"] = ToolConfirmation(
        hint=_confirmation_prompt(action),
        payload=_action_parameters(action),
    ).model_dump()


def _approved_confirmation(
    action: dict[str, Any],
) -> ToolConfirmation | None:
    try:
        requested = ToolConfirmation.model_validate(action.get("confirmation"))
    except (TypeError, ValueError):
        return None
    expected_payload = _action_parameters(action)
    if requested.payload != expected_payload:
        return None
    return ToolConfirmation(
        hint=requested.hint,
        confirmed=True,
        payload=requested.payload,
    )


def _is_affirmative(text: str) -> bool:
    normalized = re.sub(r"[,.!?]+", "", text.strip().lower())
    return normalized in AFFIRMATIVE_RESPONSES


def _ticket_response(result: dict[str, object], action: str) -> str:
    if not result.get("ok"):
        return f"I couldn't {action}: {result.get('error', 'ticket operation failed.')}"
    ticket = result.get("ticket")
    if not isinstance(ticket, dict):
        return f"I couldn't {action}: the ticket record was not returned."
    if action == "create the ticket":
        return (
            f"Created ticket {ticket.get('ticket_id')} with status "
            f"{ticket.get('status')} and priority {ticket.get('priority')}."
        )
    return (
        f"Updated ticket {ticket.get('ticket_id')}: status "
        f"{ticket.get('status')}, priority {ticket.get('priority')}."
    )


def _status_response(result: dict[str, object]) -> str:
    if not result.get("ok"):
        return f"I couldn't retrieve the ticket status: {result.get('error')}."
    ticket = result.get("ticket")
    if not isinstance(ticket, dict):
        return "I couldn't retrieve the ticket status because no record was returned."
    return (
        f"Ticket {ticket.get('ticket_id')} is {ticket.get('status')} "
        f"(priority: {ticket.get('priority')})."
    )


def _list_response(result: dict[str, object]) -> str:
    if not result.get("ok"):
        return f"I couldn't list tickets: {result.get('error')}."
    tickets = result.get("tickets")
    if not isinstance(tickets, list):
        return "I couldn't list tickets because no ticket records were returned."
    if not tickets:
        return "There are no tickets in the local database."
    lines = []
    for ticket in tickets:
        if isinstance(ticket, dict):
            lines.append(
                f"- {ticket.get('ticket_id')}: {ticket.get('status')}, "
                f"{ticket.get('priority')} priority - {ticket.get('summary')}"
            )
    if not lines:
        return "I couldn't list tickets because the returned records were invalid."
    return f"Tickets ({len(lines)}):\n" + "\n".join(lines)


async def _append_message(
    session_service: InMemorySessionService,
    app_name: str,
    user_id: str,
    session_id: str,
    author: str,
    text: str,
    invocation_id: str,
    pending_action: dict[str, Any] | None = None,
    update_pending: bool = False,
    last_ticket_id: str | None = None,
) -> None:
    session = await session_service.get_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
    )
    if session is None:
        raise RuntimeError(f"Conversation session {session_id} was not found.")

    actions = EventActions()
    if update_pending or last_ticket_id is not None:
        state_delta = actions.state_delta
        if update_pending:
            state_delta[PENDING_TICKET_ACTION_KEY] = pending_action
        if last_ticket_id is not None:
            state_delta[LAST_REFERENCED_TICKET_KEY] = last_ticket_id
    role = "user" if author == "user" else "model"
    event = Event(
        id=str(uuid.uuid4()),
        invocation_id=invocation_id,
        author=author,
        content=types.Content(role=role, parts=[types.Part(text=text)]),
        actions=actions,
    )
    await session_service.append_event(session, event)
    if last_ticket_id is not None:
        database.save_conversation_memory(
            user_id,
            last_ticket_id=last_ticket_id,
        )


async def _record_turn(
    session_service: InMemorySessionService,
    app_name: str,
    user_id: str,
    session_id: str,
    user_text: str,
    response: str,
    pending_action: dict[str, Any] | None,
    last_ticket_id: str | None = None,
) -> None:
    invocation_id = str(uuid.uuid4())
    await _append_message(
        session_service,
        app_name,
        user_id,
        session_id,
        "user",
        user_text,
        invocation_id,
        pending_action,
        update_pending=True,
        last_ticket_id=last_ticket_id,
    )
    await _append_message(
        session_service,
        app_name,
        user_id,
        session_id,
        SESSION_EVENT_AUTHOR,
        response,
        invocation_id,
    )


async def request_ticket_review(session_service, app_name, user_id, session_id, fields):
    """Stage dashboard fields using the same confirmation as a chat request."""
    session = await session_service.get_session(
        app_name=app_name, user_id=user_id, session_id=session_id
    )
    if session is None or session.state.get(PENDING_TICKET_ACTION_KEY):
        raise ValueError("Finish the current ticket action first.")
    if fields["action"] == "create":
        action = {key: fields[key] for key in ("action", "summary", "description", "priority")}
    elif fields["action"] == "update":
        action = {key: fields.get(key) for key in ("action", "ticket_id", "status", "priority")}
    else:
        raise ValueError("Unknown ticket action.")
    action["phase"] = "awaiting_confirmation"
    _store_confirmation(action)
    await _record_turn(
        session_service, app_name, user_id, session_id,
        "Review ticket changes", _confirmation_prompt(action), action,
    )


async def clear_pending_ticket_action(
    session_service: InMemorySessionService,
    app_name: str,
    user_id: str,
    session_id: str,
) -> bool:
    session = await session_service.get_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
    )
    if session is None:
        raise RuntimeError(f"Conversation session {session_id} was not found.")
    if session.state.get(PENDING_TICKET_ACTION_KEY) is None:
        return False
    await _append_message(
        session_service,
        app_name,
        user_id,
        session_id,
        SESSION_EVENT_AUTHOR,
        "Pending natural-language ticket action cancelled.",
        str(uuid.uuid4()),
        pending_action=None,
        update_pending=True,
    )
    return True


def _execute_confirmed_action(
    action: dict[str, Any],
    confirmation: ToolConfirmation,
) -> tuple[str, str, str | None]:
    if (
        confirmation.confirmed is not True
        or confirmation.payload != _action_parameters(action)
    ):
        raise PermissionError(
            "The approved ticket action does not match the pending parameters."
        )
    if action["action"] == "create":
        result = create_ticket(
            action["summary"],
            action["description"],
            action["priority"],
            confirmed=True,
        )
        ticket = result.get("ticket")
        ticket_id = (
            ticket.get("ticket_id")
            if result.get("ok") and isinstance(ticket, dict)
            else None
        )
        return (
            _ticket_response(result, "create the ticket"),
            "create_ticket",
            ticket_id if isinstance(ticket_id, str) else None,
        )
    result = update_ticket(
        action["ticket_id"],
        status=action.get("status"),
        priority=action.get("priority"),
        confirmed=True,
    )
    ticket = result.get("ticket")
    ticket_id = (
        ticket.get("ticket_id")
        if result.get("ok") and isinstance(ticket, dict)
        else None
    )
    return (
        _ticket_response(result, "update the ticket"),
        "update_ticket",
        ticket_id if isinstance(ticket_id, str) else None,
    )


async def handle_natural_ticket_message(
    session_service: InMemorySessionService,
    app_name: str,
    user_id: str,
    session_id: str,
    user_text: str,
) -> tuple[bool, str | None, str | None]:
    """Handle a ticket intent and persist its confirmation state in the session."""
    session = await session_service.get_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
    )
    if session is None:
        raise RuntimeError(f"Conversation session {session_id} was not found.")

    pending = session.state.get(PENDING_TICKET_ACTION_KEY)
    if isinstance(pending, dict):
        return await _continue_pending_action(
            session_service,
            app_name,
            user_id,
            session_id,
            user_text,
            pending,
        )
    if pending is not None:
        response = "The pending ticket action was invalid and has been cleared."
        await _record_turn(
            session_service, app_name, user_id, session_id,
            user_text, response, None,
        )
        return True, response, None

    last_ticket_id = session.state.get(LAST_REFERENCED_TICKET_KEY)
    if not isinstance(last_ticket_id, str) or _ticket_id(last_ticket_id) is None:
        last_ticket_id = database.get_conversation_memory(user_id)["last_ticket_id"]
    action = _new_action(user_text, last_ticket_id)
    if action is None:
        return False, None, None

    if (
        action["action"] == "update"
        and action.get("ticket_id") is None
        and action.get("status") == "closed"
        and OPEN_TICKET_REFERENCE_PATTERN.search(user_text)
    ):
        ticket_list = await call_mcp_tool("list_tickets", {"limit": 100})
        open_tickets = [
            ticket
            for ticket in ticket_list.get("tickets", [])
            if isinstance(ticket, dict) and ticket.get("status") == "open"
        ] if ticket_list.get("ok") else []
        if not open_tickets:
            response = "You do not have an open ticket in the local database."
            await _record_turn(
                session_service, app_name, user_id, session_id,
                user_text, response, None,
            )
            return True, response, "find_tickets_by_status"
        if len(open_tickets) == 1:
            action["ticket_id"] = open_tickets[0]["ticket_id"]
            action["phase"] = "awaiting_confirmation"
        else:
            action["phase"] = "collect_ticket_id"
            choices = "\n".join(
                f"- {ticket['ticket_id']}: {ticket['summary']}"
                for ticket in open_tickets
            )
            response = (
                "I found multiple open tickets. Which one should I close?\n"
                f"{choices}"
            )
            await _record_turn(
                session_service, app_name, user_id, session_id,
                user_text, response, action,
            )
            return True, response, "find_tickets_by_status"

    if action.get("phase") == "awaiting_confirmation":
        _store_confirmation(action)

    if action["action"] == "list":
        ticket_list = await call_mcp_tool("list_tickets", {"limit": 25})
        response = _list_response(ticket_list)
        await _record_turn(
            session_service, app_name, user_id, session_id,
            user_text, response, None,
        )
        return True, response, "list_tickets"

    if action["action"] == "status" and action["phase"] == "execute":
        result = await call_mcp_tool(
            "get_ticket_status",
            {"ticket_id": action["ticket_id"]},
        )
        response = _status_response(result)
        await _record_turn(
            session_service, app_name, user_id, session_id,
            user_text,
            response,
            None,
            action["ticket_id"] if result.get("ok") else None,
        )
        return True, response, "get_ticket_status"

    response = _initial_prompt(action)
    await _record_turn(
        session_service, app_name, user_id, session_id,
        user_text, response, action,
    )
    return True, response, None


def _initial_prompt(action: dict[str, Any]) -> str:
    if action["action"] == "create":
        if action["phase"] == "collect_summary":
            return "What short summary should I use? Do not include secrets."
        return (
            f"What details should go in the ticket description for "
            f"'{action['summary']}'? Do not include passwords or confidential data."
        )
    if action["action"] == "status":
        return "What is the ticket ID? It starts with TKT-."
    if action["phase"] == "collect_ticket_id":
        return "Which ticket should I update? Please provide its TKT- ID."
    if action["phase"] == "awaiting_confirmation":
        return _confirmation_prompt(action)
    return (
        f"What status or priority should I set for ticket {action['ticket_id']}?"
    )


async def _continue_pending_action(
    session_service: InMemorySessionService,
    app_name: str,
    user_id: str,
    session_id: str,
    user_text: str,
    action: dict[str, Any],
) -> tuple[bool, str, str | None]:
    if action.get("action") not in {"create", "update", "status"}:
        response = "The pending ticket action is invalid and has been cleared."
        await _record_turn(
            session_service, app_name, user_id, session_id,
            user_text, response, None,
        )
        return True, response, None

    if CANCELLATION_PATTERN.match(user_text.strip()):
        response = "Cancelled. No ticket was created or changed."
        await _record_turn(
            session_service, app_name, user_id, session_id,
            user_text, response, None,
        )
        return True, response, None

    phase = action.get("phase")
    if action["action"] == "create":
        response, tool_name = await _continue_create_action(
            session_service, app_name, user_id, session_id, user_text, action, phase
        )
        return True, response, tool_name

    if action["action"] == "status":
        ticket_id = _ticket_id(user_text) if phase == "collect_ticket_id" else action.get("ticket_id")
        if ticket_id is None:
            response = "Please provide a valid TKT- ticket ID, or type cancel."
            await _record_turn(
                session_service, app_name, user_id, session_id,
                user_text, response, action,
            )
            return True, response, None
        action["ticket_id"] = ticket_id
        result = await call_mcp_tool(
            "get_ticket_status",
            {"ticket_id": ticket_id},
        )
        response = _status_response(result)
        await _record_turn(
            session_service, app_name, user_id, session_id,
            user_text,
            response,
            None,
            ticket_id if result.get("ok") else None,
        )
        return True, response, "get_ticket_status"

    return await _continue_update_action(
        session_service, app_name, user_id, session_id, user_text, action, phase
    )


async def _continue_create_action(
    session_service: InMemorySessionService,
    app_name: str,
    user_id: str,
    session_id: str,
    user_text: str,
    action: dict[str, Any],
    phase: object,
) -> tuple[str, str | None]:
    if phase == "collect_summary":
        if _is_affirmative(user_text):
            response = "I still need a short summary; confirmation cannot replace it."
            await _record_turn(
                session_service, app_name, user_id, session_id,
                user_text, response, action,
            )
            return response, None
        summary = user_text.strip()
        if not summary or len(summary) > 120:
            response = "Enter a summary of 1 to 120 characters, or type cancel."
            await _record_turn(
                session_service, app_name, user_id, session_id,
                user_text, response, action,
            )
            return response, None
        action["summary"] = summary
        action["phase"] = "collect_description"
        response = (
            f"What details should go in the ticket description for "
            f"'{summary}'? Do not include passwords or confidential data."
        )
        await _record_turn(
            session_service, app_name, user_id, session_id,
            user_text, response, action,
        )
        return response, None

    if phase == "collect_description":
        if _is_affirmative(user_text):
            response = (
                "I still need the ticket description; confirmation cannot replace it."
            )
            await _record_turn(
                session_service, app_name, user_id, session_id,
                user_text, response, action,
            )
            return response, None
        description = user_text.strip()
        if not description or len(description) > 2000:
            response = "Enter a description of 1 to 2000 characters, or type cancel."
            await _record_turn(
                session_service, app_name, user_id, session_id,
                user_text, response, action,
            )
            return response, None
        action["description"] = description
        action["priority"] = _priority(user_text) or action["priority"]
        action["phase"] = "awaiting_confirmation"
        _store_confirmation(action)
        response = _confirmation_prompt(action)
        await _record_turn(
            session_service, app_name, user_id, session_id,
            user_text, response, action,
        )
        return response, None

    if phase == "awaiting_confirmation":
        if not _is_affirmative(user_text):
            priority = _priority(user_text)
            if priority:
                action["priority"] = priority
                _store_confirmation(action)
                response = _confirmation_prompt(action)
            else:
                response = "Reply YES to create the ticket or NO to cancel."
            await _record_turn(
                session_service, app_name, user_id, session_id,
                user_text, response, action,
            )
            return response, None

        confirmation = _approved_confirmation(action)
        if confirmation is None:
            _store_confirmation(action)
            response = (
                "The pending action changed and must be reviewed again. "
                f"{_confirmation_prompt(action)}"
            )
            await _record_turn(
                session_service, app_name, user_id, session_id,
                user_text, response, action,
            )
            return response, None

        await _record_turn(
            session_service, app_name, user_id, session_id,
            user_text, "Creating the confirmed ticket.", None,
        )
        response, tool_name, ticket_id = _execute_confirmed_action(
            action,
            confirmation,
        )
        await _append_message(
            session_service,
            app_name,
            user_id,
            session_id,
            SESSION_EVENT_AUTHOR,
            response,
            str(uuid.uuid4()),
            last_ticket_id=ticket_id,
        )
        return response, tool_name

    response = "The pending ticket action is invalid and has been cleared."
    await _record_turn(
        session_service, app_name, user_id, session_id,
        user_text, response, None,
    )
    return response, None


async def _continue_update_action(
    session_service: InMemorySessionService,
    app_name: str,
    user_id: str,
    session_id: str,
    user_text: str,
    action: dict[str, Any],
    phase: object,
) -> tuple[bool, str, str | None]:
    if phase == "collect_ticket_id":
        ticket_id = _ticket_id(user_text)
        if ticket_id is None:
            response = "Please provide a valid TKT- ticket ID, or type cancel."
            await _record_turn(
                session_service, app_name, user_id, session_id,
                user_text, response, action,
            )
            return True, response, None
        action["ticket_id"] = ticket_id
        phase = "collect_update"

    if phase == "collect_update":
        action["status"] = _status(user_text) or action.get("status")
        action["priority"] = _priority(user_text) or action.get("priority")
        if action.get("status") is None and action.get("priority") is None:
            response = (
                "Tell me a status (open, in progress, pending, resolved, closed) "
                "or priority (low, medium, high, critical), or type cancel."
            )
            action["phase"] = "collect_update"
            await _record_turn(
                session_service, app_name, user_id, session_id,
                user_text, response, action,
            )
            return True, response, None
        action["phase"] = "awaiting_confirmation"
        _store_confirmation(action)
        response = _confirmation_prompt(action)
        await _record_turn(
            session_service, app_name, user_id, session_id,
            user_text, response, action,
        )
        return True, response, None

    if phase == "awaiting_confirmation":
        if not _is_affirmative(user_text):
            status = _status(user_text)
            priority = _priority(user_text)
            if status:
                action["status"] = status
            if priority:
                action["priority"] = priority
            _store_confirmation(action)
            response = (
                _confirmation_prompt(action)
                if status or priority
                else "Reply YES to apply the ticket update or NO to cancel."
            )
            await _record_turn(
                session_service, app_name, user_id, session_id,
                user_text, response, action,
            )
            return True, response, None

        confirmation = _approved_confirmation(action)
        if confirmation is None:
            _store_confirmation(action)
            response = (
                "The pending action changed and must be reviewed again. "
                f"{_confirmation_prompt(action)}"
            )
            await _record_turn(
                session_service, app_name, user_id, session_id,
                user_text, response, action,
            )
            return True, response, None

        await _record_turn(
            session_service, app_name, user_id, session_id,
            user_text, "Applying the confirmed ticket update.", None,
        )
        response, tool_name, ticket_id = _execute_confirmed_action(
            action,
            confirmation,
        )
        await _append_message(
            session_service,
            app_name,
            user_id,
            session_id,
            SESSION_EVENT_AUTHOR,
            response,
            str(uuid.uuid4()),
            last_ticket_id=ticket_id,
        )
        return True, response, tool_name

    response = "The pending ticket action is invalid and has been cleared."
    await _record_turn(
        session_service, app_name, user_id, session_id,
        user_text, response, None,
    )
    return True, response, None
