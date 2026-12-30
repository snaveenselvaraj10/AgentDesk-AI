import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import database
import main
from agent import troubleshooting_workflow
from google.adk.events import Event, EventActions
from google.adk.sessions import InMemorySessionService
from google.genai import types
from tools.ticket_conversation import (
    LAST_REFERENCED_TICKET_KEY,
    PENDING_TICKET_ACTION_KEY,
    handle_natural_ticket_message,
)
from tools.ticket_tools import create_ticket

APP_NAME = "ticket-conversation-tests"
USER_ID = "test-user"


class TicketConversationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.database_path = Path(self.temp_dir.name) / "tickets.sqlite3"
        database_patch = patch.object(database, "DATABASE_PATH", self.database_path)
        database_patch.start()
        self.addCleanup(database_patch.stop)

        self.session_service = InMemorySessionService()
        self.session_id = "ticket-session"
        await self.session_service.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=self.session_id,
        )

    async def send(self, text: str) -> tuple[bool, str | None, str | None]:
        return await handle_natural_ticket_message(
            self.session_service,
            APP_NAME,
            USER_ID,
            self.session_id,
            text,
        )

    async def pending_action(self) -> dict[str, object] | None:
        session = await self.session_service.get_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=self.session_id,
        )
        self.assertIsNotNone(session)
        return session.state.get(PENDING_TICKET_ACTION_KEY)

    async def test_natural_create_requires_confirmation_and_executes_once(self) -> None:
        handled, response, _ = await self.send(
            "Create a ticket for my VPN issue"
        )
        self.assertTrue(handled)
        self.assertIn("description", response.lower())
        pending = await self.pending_action()
        self.assertIsNotNone(pending)
        self.assertEqual(pending["summary"], "VPN issue")

        handled, response, _ = await self.send("Yes, create it")
        self.assertTrue(handled)
        self.assertIn("description", response.lower())
        pending = await self.pending_action()
        self.assertIsNotNone(pending)
        self.assertEqual(pending["phase"], "collect_description")
        self.assertEqual(database.list_tickets(), [])

        handled, response, _ = await self.send(
            "VPN disconnects during video calls."
        )
        self.assertTrue(handled)
        self.assertIn("Type YES", response)
        self.assertEqual(database.list_tickets(), [])

        handled, response, tool_name = await self.send("Yes, create it")
        self.assertTrue(handled)
        self.assertEqual(tool_name, "create_ticket")
        self.assertRegex(
            response,
            r"Created ticket TKT-[0-9A-F]{32} with status open and priority medium\.",
        )
        self.assertIsNone(await self.pending_action())
        tickets = database.list_tickets()
        self.assertEqual(len(tickets), 1)
        self.assertEqual(tickets[0]["description"], "VPN disconnects during video calls.")
        session = await self.session_service.get_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=self.session_id,
        )
        self.assertEqual(
            session.state[LAST_REFERENCED_TICKET_KEY],
            tickets[0]["ticket_id"],
        )
        assistant_events = [
            event for event in session.events if event.content and event.content.role == "model"
        ]
        self.assertTrue(assistant_events)
        self.assertTrue(
            all(
                event.author == troubleshooting_workflow.name
                for event in assistant_events
            )
        )
        self.assertFalse(
            any(event.author == "agentdesk_router" for event in session.events)
        )

        handled, _, _ = await self.send("Yes, create it")
        self.assertFalse(handled)
        self.assertEqual(len(database.list_tickets()), 1)

    async def test_natural_create_cancellation_does_not_write(self) -> None:
        await self.send("Create a ticket for my Outlook issue")
        await self.send("Outlook stops syncing after waking from sleep.")
        handled, response, tool_name = await self.send("No, cancel it")

        self.assertTrue(handled)
        self.assertIn("Cancelled", response)
        self.assertIsNone(tool_name)
        self.assertIsNone(await self.pending_action())
        self.assertEqual(database.list_tickets(), [])

    async def test_natural_create_collects_missing_summary(self) -> None:
        handled, response, _ = await self.send("Create a ticket")
        self.assertTrue(handled)
        self.assertIn("short summary", response)

        handled, response, _ = await self.send("Yes, create it")
        self.assertTrue(handled)
        self.assertIn("summary", response.lower())
        pending = await self.pending_action()
        self.assertIsNotNone(pending)
        self.assertEqual(pending["phase"], "collect_summary")

        handled, response, _ = await self.send("VPN disconnects")
        self.assertTrue(handled)
        self.assertIn("description", response.lower())
        pending = await self.pending_action()
        self.assertIsNotNone(pending)
        self.assertEqual(pending["summary"], "VPN disconnects")

    async def test_terminal_routes_natural_ticket_requests_without_runner(self) -> None:
        with (
            patch("main.initialize_database"),
            patch("main.Runner") as runner_class,
            patch(
                "builtins.input",
                side_effect=[
                    "Create a ticket for my VPN issue",
                    "VPN drops every few minutes.",
                    "Yes, create it",
                    "exit",
                ],
            ),
            patch("builtins.print") as print_mock,
        ):
            await main.chat()

        runner_class.return_value.run_async.assert_not_called()
        self.assertEqual(len(database.list_tickets()), 1)
        self.assertTrue(
            any(
                "Created ticket TKT-" in str(call)
                and "with status open" in str(call)
                for call in print_mock.call_args_list
            )
        )

    async def test_ticket_list_and_status_bypass_the_workflow(self) -> None:
        created = create_ticket(
            "VPN issue",
            "VPN disconnects.",
            confirmed=True,
        )
        ticket_id = created["ticket"]["ticket_id"]
        with (
            patch("main.initialize_database"),
            patch("main.Runner") as runner_class,
            patch(
                "builtins.input",
                side_effect=[
                    "Show my tickets",
                    f"What is the status of ticket {ticket_id}?",
                    ticket_id.lower(),
                    "exit",
                ],
            ),
            patch("builtins.print") as print_mock,
        ):
            await main.chat()

        runner_class.return_value.run_async.assert_not_called()
        printed = "\n".join(str(call) for call in print_mock.call_args_list)
        self.assertIn(ticket_id, printed)
        self.assertIn("[trace] MCP -> list_tickets", printed)
        self.assertEqual(printed.count("[trace] MCP -> get_ticket_status"), 2)

    async def test_only_a_complete_standalone_id_triggers_status(self) -> None:
        ticket_id = "TKT-" + "AB" * 16
        with patch("tools.ticket_conversation.call_mcp_tool") as read:
            for text in (ticket_id[:-1], ticket_id + "0", f"notes about {ticket_id}"):
                self.assertFalse((await self.send(text))[0])
            read.assert_not_awaited()
            read.return_value = {"ok": False, "error": "Ticket not found."}
            handled, response, tool = await self.send(f"  {ticket_id.lower()}  ")
            self.assertTrue(handled)
            self.assertIn("not found", response)
            self.assertEqual(tool, "get_ticket_status")
            read.assert_awaited_once_with("get_ticket_status", {"ticket_id": ticket_id})
            self.assertIsNone(await self.pending_action())

    async def test_natural_update_and_status_use_actual_database_values(self) -> None:
        created = create_ticket(
            "VPN issue",
            "VPN drops during meetings.",
            confirmed=True,
        )
        ticket_id = created["ticket"]["ticket_id"]

        handled, response, _ = await self.send("What is the status of my ticket?")
        self.assertTrue(handled)
        self.assertIn("ticket ID", response)
        handled, response, tool_name = await self.send(ticket_id)
        self.assertTrue(handled)
        self.assertEqual(tool_name, "get_ticket_status")
        self.assertIn(f"Ticket {ticket_id} is open", response)

        handled, response, _ = await self.send("Update ticket")
        self.assertTrue(handled)
        self.assertIn("TKT- ID", response)
        handled, response, _ = await self.send(ticket_id)
        self.assertTrue(handled)
        self.assertIn("Tell me a status", response)
        handled, response, _ = await self.send("I need to open Outlook.")
        self.assertTrue(handled)
        self.assertIn("Tell me a status", response)
        handled, response, _ = await self.send("Set status to in progress")
        self.assertTrue(handled)
        self.assertIn("Type YES", response)
        self.assertEqual(database.get_ticket_status(ticket_id)["status"], "open")

        handled, response, tool_name = await self.send("Yes, update it")
        self.assertTrue(handled)
        self.assertEqual(tool_name, "update_ticket")
        self.assertIn(f"Updated ticket {ticket_id}: status in_progress", response)
        self.assertEqual(
            database.get_ticket_status(ticket_id)["status"],
            "in_progress",
        )
        self.assertIsNone(await self.pending_action())

        handled, response, tool_name = await self.send(
            f"What is the status of ticket {ticket_id}?"
        )
        self.assertTrue(handled)
        self.assertEqual(tool_name, "get_ticket_status")
        self.assertIn("is in_progress", response)
        self.assertEqual(
            (await self.pending_action()),
            None,
        )

        handled, response, _ = await self.send("close this issue solved")
        self.assertTrue(handled)
        self.assertIn("status to resolved", response)
        self.assertEqual(database.get_ticket_status(ticket_id)["status"], "in_progress")
        handled, response, _ = await self.send("Yes, update it")
        self.assertTrue(handled)
        self.assertIn("status resolved", response)
        self.assertEqual(database.get_ticket_status(ticket_id)["status"], "resolved")

    async def test_natural_close_requires_confirmation(self) -> None:
        created = create_ticket(
            "Outlook issue",
            "Outlook does not sync.",
            confirmed=True,
        )
        ticket_id = created["ticket"]["ticket_id"]

        handled, response, _ = await self.send(f"Close ticket {ticket_id}")
        self.assertTrue(handled)
        self.assertIn("Type YES", response)
        self.assertEqual(database.get_ticket_status(ticket_id)["status"], "open")

        handled, response, tool_name = await self.send("Yes, close it")
        self.assertTrue(handled)
        self.assertEqual(tool_name, "update_ticket")
        self.assertIn("status closed", response)
        self.assertEqual(database.get_ticket_status(ticket_id)["status"], "closed")

    async def test_close_my_open_ticket_resolves_only_one_open_ticket(self) -> None:
        ticket = create_ticket(
            "VPN disconnects",
            "VPN drops during calls.",
            confirmed=True,
        )["ticket"]

        handled, response, _ = await self.send("Close my open ticket")
        self.assertTrue(handled)
        self.assertIn(ticket["ticket_id"], response)
        self.assertIn("Type YES", response)
        self.assertEqual(database.get_ticket_status(ticket["ticket_id"])["status"], "open")

        handled, response, _ = await self.send("Yes, close it")
        self.assertTrue(handled)
        self.assertIn("status closed", response)
        self.assertEqual(
            database.get_ticket_status(ticket["ticket_id"])["status"],
            "closed",
        )

    async def test_close_my_open_ticket_asks_when_multiple_are_open(self) -> None:
        first = create_ticket(
            "VPN disconnects",
            "VPN drops.",
            confirmed=True,
        )["ticket"]
        second = create_ticket(
            "Outlook does not sync",
            "Messages remain in the Outbox.",
            confirmed=True,
        )["ticket"]

        handled, response, _ = await self.send("Close my open ticket")
        self.assertTrue(handled)
        self.assertIn(first["ticket_id"], response)
        self.assertIn(second["ticket_id"], response)
        self.assertEqual((await self.pending_action())["phase"], "collect_ticket_id")
        self.assertEqual(database.get_ticket_status(first["ticket_id"])["status"], "open")
        self.assertEqual(database.get_ticket_status(second["ticket_id"])["status"], "open")

    async def test_persistent_ticket_context_survives_a_new_adk_session(self) -> None:
        ticket = create_ticket(
            "VPN issue",
            "VPN disconnects.",
            confirmed=True,
        )["ticket"]
        await self.send(f"What is the status of ticket {ticket['ticket_id']}?")

        new_service = InMemorySessionService()
        new_session_id = "restarted-session"
        await new_service.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=new_session_id,
        )
        handled, response, _ = await handle_natural_ticket_message(
            new_service,
            APP_NAME,
            USER_ID,
            new_session_id,
            "Close this issue solved",
        )

        self.assertTrue(handled)
        self.assertIn("status to resolved", response)
        self.assertEqual(
            database.get_ticket_status(ticket["ticket_id"])["status"],
            "open",
        )

    async def test_pending_approval_is_isolated_to_its_adk_session(self) -> None:
        await self.send("Create a ticket for my VPN issue")

        other_session_id = "separate-session"
        await self.session_service.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=other_session_id,
        )
        handled, _, _ = await handle_natural_ticket_message(
            self.session_service,
            APP_NAME,
            USER_ID,
            other_session_id,
            "Yes, create it",
        )

        self.assertFalse(handled)
        self.assertEqual(database.list_tickets(), [])

    async def test_changed_approval_parameters_cannot_be_confirmed(self) -> None:
        await self.send("Create a ticket for my VPN issue")
        await self.send("VPN disconnects during meetings.")
        session = await self.session_service.get_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=self.session_id,
        )
        action = session.state[PENDING_TICKET_ACTION_KEY]
        self.assertEqual(
            action["confirmation"]["payload"]["description"],
            "VPN disconnects during meetings.",
        )
        action["description"] = "Changed after the confirmation prompt."
        await self.session_service.append_event(
            session,
            Event(
                id="tampered-action",
                invocation_id="tampered-action",
                author=troubleshooting_workflow.name,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="Action parameters changed.")],
                ),
                actions=EventActions(
                    state_delta={PENDING_TICKET_ACTION_KEY: action}
                ),
            ),
        )

        handled, response, tool_name = await self.send("Yes, create it")

        self.assertTrue(handled)
        self.assertIsNone(tool_name)
        self.assertIn("must be reviewed again", response)
        self.assertEqual(database.list_tickets(), [])


if __name__ == "__main__":
    unittest.main()
