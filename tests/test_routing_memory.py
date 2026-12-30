import asyncio
import tempfile
import unittest
from collections.abc import AsyncGenerator
from pathlib import Path
from unittest.mock import patch

import database
import main
from agent import troubleshooting_workflow
from google.adk.events import Event, EventActions
from google.adk.sessions import InMemorySessionService
from google.genai import types
from agents.workflow import WORKFLOW_STATE_KEYS
from agents.routing import (
    ROUTE_CLASSIFY,
    ROUTE_DIAGNOSTIC,
    ROUTE_GREETING,
    ROUTE_KNOWLEDGE,
    ROUTE_WORKFLOW,
    issue_memory_summary,
    route_intent,
)


class RoutingMemoryTests(unittest.TestCase):
    def test_symptoms_take_precedence_over_status_and_installation_keywords(self):
        for query in ("Check VPN status, it times out", "How do I install Outlook if setup fails?"):
            with self.subTest(query=query):
                self.assertEqual(route_intent(query), ROUTE_WORKFLOW)

    def test_deterministic_routes_and_ambiguous_fallback(self) -> None:
        self.assertEqual(route_intent("What is the documented VPN procedure?"), ROUTE_KNOWLEDGE)
        self.assertEqual(route_intent("Check VPN status"), ROUTE_DIAGNOSTIC)
        self.assertEqual(route_intent("Hello!"), ROUTE_GREETING)
        self.assertEqual(route_intent("Hello, I have a VPN issue"), ROUTE_WORKFLOW)
        self.assertEqual(route_intent("My VPN disconnects during meetings"), ROUTE_WORKFLOW)
        self.assertEqual(
            route_intent("Help me install approved software"),
            ROUTE_KNOWLEDGE,
        )
        self.assertEqual(
            route_intent("How do I install Outlook?"),
            ROUTE_KNOWLEDGE,
        )
        self.assertEqual(
            route_intent("Where is the managed application catalog?"),
            ROUTE_KNOWLEDGE,
        )
        self.assertEqual(
            route_intent("The software installation failed"),
            ROUTE_WORKFLOW,
        )
        self.assertEqual(
            route_intent("My VPN disconnects; check status"),
            ROUTE_WORKFLOW,
        )
        self.assertEqual(route_intent("Hi, I need help"), ROUTE_CLASSIFY)

    def test_issue_memory_uses_a_fixed_category_not_user_text(self) -> None:
        text = "VPN fails; password is example-secret"
        summary = issue_memory_summary(text)

        self.assertEqual(summary, "VPN support")
        self.assertNotIn("example-secret", summary)

    def test_knowledge_route_uses_validated_workflow_not_raw_retrieval(self) -> None:
        class FakeRunner:
            def __init__(self) -> None:
                self.calls = 0

            async def run_async(self, **kwargs) -> AsyncGenerator[Event, None]:
                self.calls += 1
                if kwargs.get("new_message") is None:
                    raise AssertionError("The workflow did not receive user input.")
                yield Event(
                    author=troubleshooting_workflow.name,
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                text="Validated steps citing KB-009."
                            )
                        ],
                    ),
                    actions=EventActions(),
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "memory.sqlite3"
            workflow_runner = FakeRunner()
            with (
                patch.object(database, "DATABASE_PATH", database_path),
                patch("main.initialize_database"),
                patch(
                    "main.Runner",
                    return_value=workflow_runner,
                ),
                patch(
                    "builtins.input",
                    side_effect=[
                        "What is the documented VPN procedure?",
                        "exit",
                    ],
                ),
                patch("builtins.print") as print_mock,
            ):
                asyncio.run(main.chat())

            self.assertEqual(workflow_runner.calls, 1)
            printed = "\n".join(str(call) for call in print_mock.call_args_list)
            self.assertIn("Validated steps citing KB-009.", printed)
            self.assertNotIn("Relevant fictional IT support documentation", printed)
            memory = database.get_conversation_memory(
                main.USER_ID,
                database_path=database_path,
            )
            self.assertEqual(memory["issue_summary"], "VPN support")

    def test_greeting_is_answered_without_running_an_agent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "memory.sqlite3"
            with (
                patch.object(database, "DATABASE_PATH", database_path),
                patch("main.initialize_database"),
                patch("main.Runner") as runner_class,
                patch(
                    "builtins.input",
                    side_effect=["Hello!", "exit"],
                ),
                patch("builtins.print") as print_mock,
            ):
                asyncio.run(main.chat())

            runner_class.return_value.run_async.assert_not_called()
            printed = "\n".join(str(call) for call in print_mock.call_args_list)
            self.assertIn("Hello! I can help", printed)

    def test_explicit_diagnostic_route_uses_only_simulated_tool(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "memory.sqlite3"
            with (
                patch.object(database, "DATABASE_PATH", database_path),
                patch("main.initialize_database"),
                patch("main.Runner") as runner_class,
                patch(
                    "main.call_mcp_tool",
                    return_value={
                        "ok": True,
                        "simulated": True,
                        "status": "not_checked",
                        "message": "No real VPN system was queried.",
                    },
                ),
                patch(
                    "builtins.input",
                    side_effect=["Check VPN status", "exit"],
                ),
                patch("builtins.print") as print_mock,
            ):
                asyncio.run(main.chat())

            runner_class.return_value.run_async.assert_not_called()
            trace_calls = [
                call
                for call in print_mock.call_args_list
                if call.args and str(call.args[0]).startswith("[trace]")
            ]
            assistant_calls = [
                call
                for call in print_mock.call_args_list
                if call.args and str(call.args[0]).startswith("\nAssistant:")
            ]
            self.assertEqual(len(trace_calls), 1)
            self.assertEqual(len(assistant_calls), 1)
            self.assertIn("MCP server", trace_calls[0].args[0])
            self.assertEqual(assistant_calls[0].args[0].count("not_checked"), 1)
            self.assertEqual(assistant_calls[0].args[0].count("No real"), 1)
            self.assertNotIn("[trace]", assistant_calls[0].args[0])
            self.assertNotIn(
                "Simulated diagnostic tool output",
                assistant_calls[0].args[0],
            )

    def test_ambiguous_route_displays_only_the_safe_router_completion(self) -> None:
        class FakeRunner:
            async def run_async(self, **kwargs) -> AsyncGenerator[Event, None]:
                if kwargs.get("new_message") is None:
                    raise AssertionError("The router did not receive user input.")
                for response in (
                    "Unverified router text.",
                    "Could you describe the IT issue or the documented procedure you need help with?",
                ):
                    yield Event(
                        author=main.root_agent.name,
                        content=types.Content(
                            role="model",
                            parts=[types.Part(text=response)],
                        ),
                        actions=EventActions(),
                    )

        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "memory.sqlite3"
            with (
                patch.object(database, "DATABASE_PATH", database_path),
                patch("main.initialize_database"),
                patch("main.Runner", return_value=FakeRunner()),
                patch("main.route_intent", return_value=ROUTE_CLASSIFY),
                patch(
                    "builtins.input",
                    side_effect=["Can you help me?", "exit"],
                ),
                patch("builtins.print") as print_mock,
            ):
                asyncio.run(main.chat())

            printed = "\n".join(str(call) for call in print_mock.call_args_list)
            self.assertNotIn("Unverified router text.", printed)
            self.assertIn(
                "Could you describe the IT issue or the documented procedure",
                printed,
            )

    def test_reset_clears_issue_context_but_keeps_ticket_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "memory.sqlite3"
            ticket_id = f"TKT-{'A' * 32}"
            database.save_conversation_memory(
                "test-user",
                issue_summary="Outlook support",
                last_ticket_id=ticket_id,
                database_path=database_path,
            )
            database.clear_issue_summary(
                "test-user",
                database_path=database_path,
            )

            memory = database.get_conversation_memory(
                "test-user",
                database_path=database_path,
            )
            self.assertIsNone(memory["issue_summary"])
            self.assertEqual(memory["last_ticket_id"], ticket_id)

    def test_reset_discards_pending_ticket_approval_and_keeps_ticket_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "memory.sqlite3"
            ticket_id = f"TKT-{'B' * 32}"
            database.save_conversation_memory(
                main.USER_ID,
                issue_summary="VPN support",
                last_ticket_id=ticket_id,
                database_path=database_path,
            )
            with (
                patch.object(database, "DATABASE_PATH", database_path),
                patch("main.initialize_database"),
                patch("main.Runner"),
                patch(
                    "main.route_intent",
                    side_effect=[ROUTE_CLASSIFY, ROUTE_GREETING],
                ),
                patch(
                    "builtins.input",
                    side_effect=[
                        "Create a ticket for my VPN issue",
                        "reset",
                        "Yes, create it",
                        "exit",
                    ],
                ),
                patch("builtins.print"),
            ):
                asyncio.run(main.chat())

            memory = database.get_conversation_memory(
                main.USER_ID,
                database_path=database_path,
            )
            self.assertIsNone(memory["issue_summary"])
            self.assertEqual(memory["last_ticket_id"], ticket_id)
            self.assertEqual(
                database.list_tickets(database_path=database_path),
                [],
            )

    def test_terminal_response_events_use_a_known_workflow_author(self) -> None:
        async def record_greeting() -> list[Event]:
            session_service = InMemorySessionService()
            await session_service.create_session(
                app_name=main.APP_NAME,
                user_id=main.USER_ID,
                session_id="terminal-author-test",
            )
            await main.append_terminal_turn(
                session_service,
                "terminal-author-test",
                "Hello!",
                "Hello, how can I help?",
                None,
            )
            session = await session_service.get_session(
                app_name=main.APP_NAME,
                user_id=main.USER_ID,
                session_id="terminal-author-test",
            )
            self.assertIsNotNone(session)
            return session.events

        events = asyncio.run(record_greeting())
        assistant_events = [
            event
            for event in events
            if event.content and event.content.role == "model"
        ]

        self.assertEqual(len(assistant_events), 1)
        self.assertEqual(
            assistant_events[0].author,
            troubleshooting_workflow.name,
        )
        self.assertNotEqual(assistant_events[0].author, main.root_agent.name)

    def test_failed_gemini_request_clears_partial_workflow_state(self) -> None:
        class TestAPIError(Exception):
            code = 503

        class FailingRunner:
            def __init__(self) -> None:
                self.session_id = ""

            def run_async(self, **kwargs) -> AsyncGenerator[Event, None]:
                self.session_id = kwargs["session_id"]

                async def fail_after_partial_state() -> AsyncGenerator[Event, None]:
                    session = await session_service.get_session(
                        app_name=main.APP_NAME,
                        user_id=main.USER_ID,
                        session_id=self.session_id,
                    )
                    if session is None:
                        raise AssertionError(
                            "The workflow session was not retained."
                        )
                    partial_event = Event(
                        id="partial-workflow-state",
                        invocation_id="partial-workflow-state",
                        author=troubleshooting_workflow.name,
                        actions=EventActions(
                            state_delta={
                                key: "stale result"
                                for key in WORKFLOW_STATE_KEYS
                            }
                        ),
                    )
                    await session_service.append_event(session, partial_event)
                    yield partial_event
                    raise TestAPIError("full diagnostic detail")

                return fail_after_partial_state()

        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "memory.sqlite3"
            session_service = InMemorySessionService()
            workflow_runner = FailingRunner()
            with (
                patch.object(database, "DATABASE_PATH", database_path),
                patch("main.initialize_database"),
                patch("main.InMemorySessionService", return_value=session_service),
                patch(
                    "main.Runner",
                    return_value=workflow_runner,
                ),
                patch("main.errors.APIError", TestAPIError),
                patch(
                    "builtins.input",
                    side_effect=[
                        "My VPN disconnects during meetings",
                        "exit",
                    ],
                ),
                patch("builtins.print") as print_mock,
            ):
                asyncio.run(main.chat())

            session = asyncio.run(
                session_service.get_session(
                    app_name=main.APP_NAME,
                    user_id=main.USER_ID,
                    session_id=workflow_runner.session_id,
                )
            )
            self.assertIsNotNone(session)
            for key in WORKFLOW_STATE_KEYS:
                self.assertEqual(session.state[key], "")
            memory = database.get_conversation_memory(
                main.USER_ID,
                database_path=database_path,
            )
            self.assertEqual(memory["issue_summary"], "VPN support")
            output = "\n".join(str(call) for call in print_mock.call_args_list)
            self.assertIn("Gemini service is temporarily unavailable", output)
            self.assertNotIn("full diagnostic detail", output)


if __name__ == "__main__":
    unittest.main()
