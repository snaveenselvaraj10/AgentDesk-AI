import asyncio
import os
import sys
import uuid

import httpx
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import errors, types

from agent import PROJECT_ROOT, root_agent
from agents.workflow import validation_outcome, workflow_state_delta

APP_NAME = "agentdesk_it_support"
USER_ID = "local_user"
TRACE_LABELS = {
    "coordinator_agent": "Coordinator",
    "knowledge_agent": "Knowledge",
    "diagnostic_agent": "Diagnostic",
}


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


async def chat() -> None:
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

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except EOFError:
            print("\nGoodbye.")
            return

        command = user_input.lower()
        if command == "exit":
            print("Goodbye.")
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
        if not user_input:
            continue

        message = types.Content(
            role="user",
            parts=[types.Part(text=user_input)],
        )

        try:
            got_response = False
            loop_iteration = 0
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
                    if function_call.name == "retrieve_knowledge":
                        print("[trace] Knowledge -> retrieve_knowledge")

                if event.author == root_agent.name and event.is_final_response():
                    if event_text:
                        print(f"\nAssistant: {event_text}")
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
        print("\nGoodbye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
