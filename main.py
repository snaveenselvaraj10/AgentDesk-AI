import asyncio
import json
import logging
import os
import shlex
import sqlite3
import sys
import time
import uuid

import httpx
from google.adk.events import Event
from google.adk.events import EventActions
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import errors, types

from agent import PROJECT_ROOT, root_agent, troubleshooting_workflow
from agents.routing import (
    ROUTE_CLASSIFY,
    ROUTE_DIAGNOSTIC,
    ROUTE_GREETING,
    ROUTE_KNOWLEDGE,
    ROUTE_WORKFLOW,
    issue_memory_summary,
    route_intent,
)
from agents.workflow import (
    MCP_TOOLSET,
    SESSION_EVENT_AUTHOR,
    SESSION_MEMORY_KEY,
    WORKFLOW_STATE_KEYS,
    validation_outcome,
    workflow_state_delta,
)
import database
from mcp_integration import (
    READ_ONLY_MCP_TOOLS,
    call_mcp_tool,
    initialize_mcp_connections,
    mcp_connection,
    mcp_request,
)
from database import initialize_database
from tools.ticket_tools import (
    create_ticket,
    update_ticket,
)
from tools.ticket_conversation import (
    clear_pending_ticket_action,
    handle_natural_ticket_message,
)

APP_NAME = "agentdesk_it_support"
USER_ID = "local_user"
logger = logging.getLogger("agentdesk")
TRACE_LABELS = {
    "coordinator_agent": "Coordinator",
    "knowledge_agent": "Knowledge",
    "diagnostic_agent": "Diagnostic",
}
TOOL_TRACE_LABELS = {
    "retrieve_knowledge": "Knowledge -> retrieve_knowledge",
    "check_vpn_status": "Diagnostic -> check_vpn_status (SIMULATED)",
    "check_service_status": "Diagnostic -> check_service_status (SIMULATED)",
}
TICKET_COMMAND_HELP = (
    "Ticket commands: /ticket create, /ticket update <ID>, /ticket close <ID>, "
    "/ticket status <ID>, /ticket list [limit]"
)


def configure_debug_logging() -> None:
    if os.getenv("AGENTDESK_DEBUG", "").strip().lower() not in {
        "1",
        "true",
        "yes",
    }:
        return
    logger.setLevel(logging.DEBUG)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        )
        logger.addHandler(handler)
    logger.propagate = False


def log_exception_for_debug(message: str) -> None:
    logger.debug(message, exc_info=True)


def report_api_error(error: errors.APIError) -> None:
    if error.code in (401, 403):
        message = "Authentication failed. Check that GOOGLE_API_KEY is valid."
    elif error.code == 429:
        message = (
            "The API quota or rate limit was reached. Check your Google AI Studio "
            "usage and try again later."
        )
    elif error.code >= 500:
        message = "The Gemini service is temporarily unavailable. Try again later."
    else:
        message = f"The Gemini API returned an error (HTTP {error.code})."

    print(f"\n{message}\n")


async def clear_failed_workflow_state(
    session_service: InMemorySessionService,
    session_id: str,
) -> None:
    session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
    )
    if session is None:
        raise RuntimeError(f"Conversation session {session_id} was not found.")
    await session_service.append_event(
        session,
        Event(
            id=str(uuid.uuid4()),
            invocation_id=str(uuid.uuid4()),
            author=SESSION_EVENT_AUTHOR,
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        text=(
                            "The previous request did not complete. Do not "
                            "reuse its partial findings."
                        )
                    )
                ],
            ),
            actions=EventActions(
                state_delta={key: "" for key in WORKFLOW_STATE_KEYS}
            ),
        ),
    )


def trace_agent_event(
    event: Event,
    loop_iteration: int,
) -> tuple[str | None, int, str]:
    """Create one concise trace per response event and return its text."""
    event_text = ""
    if event.content and event.content.parts:
        event_text = "".join(
            part.text for part in event.content.parts if part.text
        )
    if not event.is_final_response() or not event_text:
        return None, loop_iteration, event_text

    if event.author == "resolution_agent":
        loop_iteration += 1
        return (
            f"[trace] Resolution iteration {loop_iteration}",
            loop_iteration,
            event_text,
        )
    if event.author == "validation_agent":
        outcome = validation_outcome(event_text)
        return (
            f"[trace] Validation: {outcome} (iteration {loop_iteration})",
            loop_iteration,
            event_text,
        )
    if event.author in TRACE_LABELS:
        return (
            f"[trace] {TRACE_LABELS[event.author]} complete",
            loop_iteration,
            event_text,
        )
    return None, loop_iteration, event_text


def diagnostic_result_text(
    tool_name: str,
    result: dict[str, object] | None,
) -> str | None:
    label = TOOL_TRACE_LABELS.get(tool_name)
    if (
        label is None
        or not isinstance(result, dict)
        or result.get("simulated") is not True
    ):
        return None
    details = []
    for key in ("service_name", "status", "message", "error"):
        value = result.get(key)
        if isinstance(value, str) and value:
            details.append(f"{key}={value}")
    return f"{label} result: {'; '.join(details)}"


def include_simulated_diagnostics(
    response: str,
    diagnostic_results: list[str],
) -> str:
    if not diagnostic_results:
        return response
    unique_results = list(dict.fromkeys(diagnostic_results))
    result_lines = "\n".join(f"- {result}" for result in unique_results)
    return (
        f"{response}\n\n"
        "Simulated diagnostic tool output (not a real system check):\n"
        f"{result_lines}"
    )


def _show_ticket_result(tool_name: str, result: dict[str, object]) -> None:
    if result.get("ok"):
        print(f"[trace] Ticket tool {tool_name} completed")
    else:
        print(f"[trace] Ticket tool {tool_name} did not complete")
    print(json.dumps(result, indent=2))


def _confirm_ticket_write(action: str) -> bool:
    confirmation = _ticket_input(
        f"{action}\nType YES to confirm this database change: "
    )
    if confirmation is None:
        return False
    if confirmation != "YES":
        print("Cancelled. No database changes were made.")
        return False
    return True


def _ticket_input(prompt: str) -> str | None:
    try:
        return input(prompt).strip()
    except EOFError:
        print("\nTicket command cancelled.")
        return None


async def mcp_diagnostic_answer(query: str) -> str:
    if "vpn" in query.lower():
        result = await call_mcp_tool("check_vpn_status", {})
        label = "VPN status"
    else:
        service_name = "Outlook" if "outlook" in query.lower() else "Network"
        result = await call_mcp_tool(
            "check_service_status",
            {"service_name": service_name},
        )
        label = f"{service_name} status"
    status = result.get("status")
    details = result.get("message") or result.get("error")
    lines = [f"Simulated diagnostic: {label}"]
    if isinstance(status, str):
        lines.append(f"Status: {status}")
    if isinstance(details, str):
        lines.append(f"Details: {details}")
    lines.append("No real device, network, or service was checked.")
    return "\n".join(lines)


async def append_terminal_turn(
    session_service: InMemorySessionService,
    session_id: str,
    user_text: str,
    response: str,
    session_memory: str | None,
) -> None:
    session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
    )
    if session is None:
        raise RuntimeError(f"Conversation session {session_id} was not found.")
    invocation_id = str(uuid.uuid4())
    await session_service.append_event(
        session,
        Event(
            id=str(uuid.uuid4()),
            invocation_id=invocation_id,
            author="user",
            content=types.Content(
                role="user",
                parts=[types.Part(text=user_text)],
            ),
        ),
    )
    actions = EventActions()
    actions.state_delta[SESSION_MEMORY_KEY] = session_memory or ""
    await session_service.append_event(
        session,
        Event(
            id=str(uuid.uuid4()),
            invocation_id=invocation_id,
            author=SESSION_EVENT_AUTHOR,
            content=types.Content(
                role="model",
                parts=[types.Part(text=response)],
            ),
            actions=actions,
        ),
    )


def _create_ticket_interactively() -> None:
    summary = _ticket_input("Ticket summary: ")
    if summary is None:
        return
    description = _ticket_input(
        "Ticket description (do not include secrets): "
    )
    if description is None:
        return
    priority = _ticket_input(
        "Priority [low/medium/high/critical] (default medium): "
    )
    if priority is None:
        return
    priority = priority or "medium"
    if not summary or not description:
        print("A summary and description are required. No ticket was created.")
        return
    if not _confirm_ticket_write(
        f"Create a {priority} priority ticket with summary: {summary}"
    ):
        return
    result = create_ticket(
        summary,
        description,
        priority,
        confirmed=True,
    )
    _show_ticket_result("create_ticket", result)


async def _mcp_update_ticket_interactively(ticket_id: str) -> None:
    current = await call_mcp_tool(
        "get_ticket_status",
        {"ticket_id": ticket_id},
    )
    if not current.get("ok"):
        _show_ticket_result("get_ticket_status", current)
        return
    status = _ticket_input(
        "New status [open/in_progress/pending/resolved/closed] (blank to keep): "
    )
    if status is None:
        return
    priority = _ticket_input(
        "New priority [low/medium/high/critical] (blank to keep): "
    )
    if priority is None:
        return
    if not status and not priority:
        print("No changes requested.")
        return
    if not _confirm_ticket_write(f"Update ticket {ticket_id}"):
        return
    result = update_ticket(
        ticket_id,
        status=status or None,
        priority=priority or None,
        confirmed=True,
    )
    print("[trace] HITL-approved ticket write")
    _show_ticket_result("update_ticket", result)


async def handle_ticket_command(command_line: str) -> bool:
    """Handle a terminal ticket command without invoking the agent workflow."""
    try:
        parts = shlex.split(command_line)
    except ValueError as error:
        print(f"Invalid ticket command: {error}")
        return True

    if not parts or parts[0].lower() != "/ticket":
        return False
    if len(parts) < 2:
        print(TICKET_COMMAND_HELP)
        return True

    command = parts[1].lower()
    if command == "help" and len(parts) == 2:
        print(TICKET_COMMAND_HELP)
    elif command == "create" and len(parts) == 2:
        _create_ticket_interactively()
    elif command == "list" and len(parts) in (2, 3):
        try:
            limit = int(parts[2]) if len(parts) == 3 else 25
        except ValueError:
            print("The ticket list limit must be a whole number.")
            return True
        result = await call_mcp_tool("list_tickets", {"limit": limit})
        _show_ticket_result("list_tickets", result)
    elif command == "status" and len(parts) == 3:
        result = await call_mcp_tool("get_ticket_status", {"ticket_id": parts[2]})
        _show_ticket_result("get_ticket_status", result)
    elif command == "update" and len(parts) == 3:
        await _mcp_update_ticket_interactively(parts[2])
    elif command == "close" and len(parts) == 3:
        ticket_id = parts[2]
        current = await call_mcp_tool("get_ticket_status", {"ticket_id": ticket_id})
        if not current.get("ok"):
            _show_ticket_result("get_ticket_status", current)
        elif (
            isinstance(current.get("ticket"), dict)
            and current["ticket"].get("status") == "closed"
        ):
            print(f"Ticket {ticket_id} is already closed; no change was made.")
        elif _confirm_ticket_write(f"Close ticket {ticket_id}"):
            result = update_ticket(
                ticket_id,
                status="closed",
                confirmed=True,
            )
            _show_ticket_result("update_ticket", result)
    else:
        print(TICKET_COMMAND_HELP)
    return True


async def chat() -> None:
    configure_debug_logging()
    initialize_database()
    async with mcp_connection(MCP_TOOLSET) as ready:
        await _chat_loop(ready)


async def _chat_loop(mcp_ready: bool) -> None:
    session_service = InMemorySessionService()
    session_id = str(uuid.uuid4())
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
    )
    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
    )

    print("AgentDesk IT Support")
    print("Ask an IT question, type 'reset' to start a new conversation, or 'exit' to quit.")
    print(TICKET_COMMAND_HELP)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except EOFError:
            return

        command = user_input.lower()
        if command == "exit":
            return
        if command == "reset":
            await session_service.delete_session(
                app_name=APP_NAME,
                user_id=USER_ID,
                session_id=session_id,
            )
            database.clear_issue_summary(USER_ID)
            session_id = str(uuid.uuid4())
            await session_service.create_session(
                app_name=APP_NAME,
                user_id=USER_ID,
                session_id=session_id,
            )
            print("Conversation reset.")
            continue
        if user_input.lower() == "/ticket" or user_input.lower().startswith("/ticket "):
            if await clear_pending_ticket_action(
                session_service, APP_NAME, USER_ID, session_id
            ):
                print("Pending natural-language ticket action cancelled.")
            await handle_ticket_command(user_input)
            continue
        if not user_input:
            continue

        route = route_intent(user_input)
        if route == ROUTE_GREETING:
            response = (
                "Hello! I can help with VPN, Windows, Outlook, connectivity, "
                "passwords/MFA, software, and access issues. What are you "
                "experiencing? Please do not share passwords or one-time codes."
            )
            print("[trace] Deterministic greeting response")
            await append_terminal_turn(
                session_service,
                session_id,
                user_input,
                response,
                None,
            )
            print(f"\nAssistant: {response}")
            continue

        workflow_attempted = False
        try:
            ticket_handled, ticket_response, ticket_tool = (
                await handle_natural_ticket_message(
                    session_service,
                    APP_NAME,
                    USER_ID,
                    session_id,
                    user_input,
                )
            )
            if ticket_handled:
                if ticket_tool:
                    if ticket_tool not in {
                        "find_tickets_by_status",
                        "get_ticket_status",
                        "list_tickets",
                    }:
                        print(f"[trace] Ticket tool {ticket_tool} executed")
                print(f"\nAssistant: {ticket_response}")
                continue

            if route == ROUTE_KNOWLEDGE:
                route = ROUTE_WORKFLOW
            memory = database.get_conversation_memory(USER_ID)
            session_memory = memory["issue_summary"]
            if route in {ROUTE_DIAGNOSTIC, ROUTE_WORKFLOW}:
                session_memory = issue_memory_summary(user_input)
                database.save_conversation_memory(
                    USER_ID,
                    issue_summary=session_memory,
                )

            if route == ROUTE_DIAGNOSTIC:
                response = await mcp_diagnostic_answer(user_input)
                await append_terminal_turn(
                    session_service,
                    session_id,
                    user_input,
                    response,
                    session_memory,
                )
                print(f"\nAssistant: {response}")
                continue

            if not mcp_ready:
                mcp_ready = await initialize_mcp_connections(MCP_TOOLSET)
                if not mcp_ready:
                    print("MCP tools are unavailable. Please try again later.")
                    continue

            message = types.Content(
                role="user",
                parts=[types.Part(text=user_input)],
            )
            workflow_response = None
            router_response = None
            loop_iteration = 0
            diagnostic_results = []
            router_delegated = False
            mcp_call_starts: dict[str, float] = {}
            workflow_attempted = True
            with mcp_request():
                async for event in runner.run_async(
                    user_id=USER_ID,
                    session_id=session_id,
                    new_message=message,
                    state_delta=workflow_state_delta(
                        user_input,
                        session_memory=session_memory,
                    ),
                ):
                    trace_message, loop_iteration, event_text = trace_agent_event(
                        event,
                        loop_iteration,
                    )
                    if trace_message:
                        print(trace_message)

                    for function_call in event.get_function_calls():
                        if function_call.name in READ_ONLY_MCP_TOOLS:
                            key = function_call.id or function_call.name
                            mcp_call_starts[key] = time.perf_counter()
                        if function_call.name == "transfer_to_agent":
                            arguments = function_call.args or {}
                            target = arguments.get("agent_name")
                            if isinstance(target, str):
                                print(f"[trace] Intent router -> {target}")
                                router_delegated = True
                        trace_label = TOOL_TRACE_LABELS.get(function_call.name)
                        if trace_label:
                            print(f"[trace] {trace_label}")
                    for function_response in event.get_function_responses():
                        tool_name = function_response.name or ""
                        key = function_response.id or tool_name
                        started = mcp_call_starts.pop(key, None)
                        if started is not None:
                            duration_ms = max(
                                1,
                                int((time.perf_counter() - started) * 1000),
                            )
                            response_result = function_response.response
                            is_error = (
                                isinstance(response_result, dict)
                                and (
                                    response_result.get("ok") is False
                                    or response_result.get("retrieval_status") == "failure"
                                    or response_result.get("status")
                                    in {"timeout", "mcp_error"}
                                )
                            )
                            outcome = "failed" if is_error else "completed"
                            print(
                                f"[trace] MCP -> {tool_name} {outcome} in "
                                f"{duration_ms} ms"
                            )
                        diagnostic_result = diagnostic_result_text(
                            tool_name,
                            function_response.response,
                        )
                        if diagnostic_result:
                            diagnostic_results.append(diagnostic_result)

                    if event_text and event.is_final_response():
                        if event.author == troubleshooting_workflow.name:
                            workflow_response = event_text
                        elif event.author == root_agent.name and route == ROUTE_CLASSIFY:
                            router_response = event_text

            response = workflow_response
            if not response and not router_delegated and router_response:
                print("[trace] Intent router complete")
                response = router_response
            if response:
                response = include_simulated_diagnostics(response, diagnostic_results)
                print(f"\nAssistant: {response}")
            else:
                await clear_failed_workflow_state(
                    session_service,
                    session_id,
                )
                print("\nThe agent finished without a text response. Please try again.")
        except errors.APIError as error:
            log_exception_for_debug("Gemini request failed.")
            if workflow_attempted:
                await clear_failed_workflow_state(session_service, session_id)
            report_api_error(error)
        except (httpx.TransportError, TimeoutError):
            log_exception_for_debug("Gemini connection failed.")
            if workflow_attempted:
                await clear_failed_workflow_state(session_service, session_id)
            print("\nCould not connect to Gemini. Check your internet connection and try again.\n")
        except (OSError, sqlite3.Error):
            log_exception_for_debug("Local support operation failed.")
            if workflow_attempted:
                await clear_failed_workflow_state(session_service, session_id)
            print("\nThe local support operation failed. Enable AGENTDESK_DEBUG for details.\n")


def main() -> int:
    if os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "FALSE").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        print(
            "Vertex AI is enabled. Set GOOGLE_GENAI_USE_VERTEXAI=FALSE to use "
            "the Gemini Developer API with GOOGLE_API_KEY.",
            file=sys.stderr,
        )
        return 1

    if not os.getenv("GOOGLE_API_KEY"):
        print(
            f"GOOGLE_API_KEY is missing. Add it to {PROJECT_ROOT / '.env'}.",
            file=sys.stderr,
        )
        return 1

    try:
        asyncio.run(chat())
    except KeyboardInterrupt:
        pass
    print("\nGoodbye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
