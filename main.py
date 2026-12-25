import asyncio
import json
import os
import shlex
import sys
import uuid

import httpx
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import errors, types

from agent import PROJECT_ROOT, root_agent
from agents.workflow import validation_outcome, workflow_state_delta
from database import initialize_database
from tools.ticket_tools import (
    create_ticket,
    get_ticket_status,
    list_tickets,
    update_ticket,
)
from tools.ticket_conversation import (
    clear_pending_ticket_action,
    handle_natural_ticket_message,
)

APP_NAME = "agentdesk_it_support"
USER_ID = "local_user"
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


def _update_ticket_interactively(ticket_id: str) -> None:
    current = get_ticket_status(ticket_id)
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
    _show_ticket_result("update_ticket", result)


def handle_ticket_command(command_line: str) -> bool:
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
        _show_ticket_result("list_tickets", list_tickets(limit))
    elif command == "status" and len(parts) == 3:
        _show_ticket_result("get_ticket_status", get_ticket_status(parts[2]))
    elif command == "update" and len(parts) == 3:
        _update_ticket_interactively(parts[2])
    elif command == "close" and len(parts) == 3:
        ticket_id = parts[2]
        current = get_ticket_status(ticket_id)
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
    initialize_database()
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
            handle_ticket_command(user_input)
            continue
        if not user_input:
            continue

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
                    print(f"[trace] Ticket tool {ticket_tool} executed")
                print(f"\nAssistant: {ticket_response}")
                continue

            message = types.Content(
                role="user",
                parts=[types.Part(text=user_input)],
            )
            got_response = False
            loop_iteration = 0
            diagnostic_results = []
            async for event in runner.run_async(
                user_id=USER_ID,
                session_id=session_id,
                new_message=message,
                state_delta=workflow_state_delta(user_input),
            ):
                trace_message, loop_iteration, event_text = trace_agent_event(
                    event,
                    loop_iteration,
                )
                if trace_message:
                    print(trace_message)

                for function_call in event.get_function_calls():
                    trace_label = TOOL_TRACE_LABELS.get(function_call.name)
                    if trace_label:
                        print(f"[trace] {trace_label}")
                for function_response in event.get_function_responses():
                    diagnostic_result = diagnostic_result_text(
                        function_response.name or "",
                        function_response.response,
                    )
                    if diagnostic_result:
                        diagnostic_results.append(diagnostic_result)

                if event.author == root_agent.name and event.is_final_response():
                    if event_text:
                        response = include_simulated_diagnostics(
                            event_text,
                            diagnostic_results,
                        )
                        print(f"\nAssistant: {response}")
                        got_response = True

            if not got_response:
                print("\nThe agent finished without a text response. Please try again.")
        except errors.APIError as error:
            report_api_error(error)
        except (httpx.TransportError, TimeoutError):
            print("\nCould not connect to Gemini. Check your internet connection and try again.\n")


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
