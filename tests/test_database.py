import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import database
import main
from tools import diagnostic_tools, ticket_tools

TICKET_ID = f"TKT-{'A' * 32}"


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.database_path = Path(self.temp_dir.name) / "tickets.sqlite3"

    def test_reset_only_clears_the_current_users_category(self):
        with patch.object(database, "DATABASE_PATH", self.database_path):
            database.initialize_database()
            database.save_conversation_memory("a", issue_summary="VPN support", last_ticket_id=TICKET_ID)
            database.save_conversation_memory("b", issue_summary="Outlook support")
            database.clear_issue_summary("a")
            self.assertEqual(database.get_conversation_memory("a"),
                             {"issue_summary": None, "last_ticket_id": TICKET_ID})
            self.assertEqual(database.get_conversation_memory("b"),
                             {"issue_summary": "Outlook support", "last_ticket_id": None})

    def test_create_generates_unique_ticket_ids_and_timestamps(self) -> None:
        first = database.create_ticket(
            "VPN disconnects",
            "VPN drops during meetings.",
            confirmed=True,
            database_path=self.database_path,
        )
        second = database.create_ticket(
            "Outlook sync issue",
            "Outlook does not synchronize.",
            priority="high",
            confirmed=True,
            database_path=self.database_path,
        )

        self.assertNotEqual(first["ticket_id"], second["ticket_id"])
        self.assertRegex(first["ticket_id"], r"^TKT-[0-9A-F]{32}$")
        self.assertEqual(first["status"], "open")
        self.assertEqual(first["priority"], "medium")
        self.assertEqual(first["created_at"], first["updated_at"])
        self.assertTrue(self.database_path.is_file())

    def test_update_status_priority_and_list_tickets(self) -> None:
        ticket = database.create_ticket(
            "VPN issue",
            "Cannot connect.",
            database_path=self.database_path,
            confirmed=True,
        )

        updated = database.update_ticket(
            ticket["ticket_id"],
            status="in_progress",
            priority="high",
            database_path=self.database_path,
            confirmed=True,
        )
        listed = database.list_tickets(database_path=self.database_path)
        fetched = database.get_ticket_status(
            ticket["ticket_id"],
            database_path=self.database_path,
        )

        self.assertIsNotNone(updated)
        self.assertEqual(updated["status"], "in_progress")
        self.assertEqual(updated["priority"], "high")
        self.assertEqual(fetched, updated)
        self.assertEqual(listed, [updated])

    def test_persistent_memory_only_stores_allowlisted_summaries_and_ticket_ids(self) -> None:
        database.save_conversation_memory(
            "test-user",
            issue_summary="VPN support",
            database_path=self.database_path,
        )
        with self.assertRaisesRegex(ValueError, "supported, non-sensitive"):
            database.save_conversation_memory(
                "test-user",
                issue_summary="password is hunter2",
                database_path=self.database_path,
            )

        ticket = database.create_ticket(
            "VPN issue",
            "Cannot connect.",
            database_path=self.database_path,
            confirmed=True,
        )
        database.save_conversation_memory(
            "test-user",
            last_ticket_id=ticket["ticket_id"],
            database_path=self.database_path,
        )
        memory = database.get_conversation_memory(
            "test-user",
            database_path=self.database_path,
        )
        self.assertEqual(memory["issue_summary"], "VPN support")
        self.assertEqual(memory["last_ticket_id"], ticket["ticket_id"])

        database.clear_issue_summary(
            "test-user",
            database_path=self.database_path,
        )
        reset_memory = database.get_conversation_memory(
            "test-user",
            database_path=self.database_path,
        )
        self.assertIsNone(reset_memory["issue_summary"])
        self.assertEqual(reset_memory["last_ticket_id"], ticket["ticket_id"])

    def test_find_tickets_by_status_returns_only_matching_rows(self) -> None:
        open_ticket = database.create_ticket(
            "Open VPN issue",
            "VPN disconnects.",
            database_path=self.database_path,
            confirmed=True,
        )
        closed_ticket = database.create_ticket(
            "Closed Outlook issue",
            "Outlook was repaired.",
            database_path=self.database_path,
            confirmed=True,
        )
        database.update_ticket(
            closed_ticket["ticket_id"],
            status="closed",
            database_path=self.database_path,
            confirmed=True,
        )

        self.assertEqual(
            database.find_tickets_by_status(
                "open",
                database_path=self.database_path,
            ),
            [open_ticket],
        )

    def test_parameterized_text_and_validation(self) -> None:
        summary = "VPN'; DROP TABLE tickets;--"
        ticket = database.create_ticket(
            summary,
            "A deliberately unusual but harmless summary.",
            database_path=self.database_path,
            confirmed=True,
        )

        self.assertEqual(
            database.get_ticket_status(
                ticket["ticket_id"],
                database_path=self.database_path,
            )["summary"],
            summary,
        )
        with self.assertRaisesRegex(ValueError, "priority must be one of"):
            database.create_ticket(
                "Invalid priority",
                "Description",
                priority="urgent",
                database_path=self.database_path,
                confirmed=True,
            )
        with self.assertRaisesRegex(ValueError, "status or priority"):
            database.update_ticket(
                ticket["ticket_id"],
                database_path=self.database_path,
                confirmed=True,
            )

    def test_database_layer_rejects_unconfirmed_writes(self) -> None:
        with self.assertRaises(PermissionError):
            database.create_ticket(
                "Unapproved",
                "Must not be stored.",
                database_path=self.database_path,
            )
        with self.assertRaises(PermissionError):
            database.update_ticket(
                TICKET_ID,
                status="closed",
                database_path=self.database_path,
            )
        self.assertFalse(self.database_path.exists())

    def test_ticket_tools_reject_unconfirmed_mutations(self) -> None:
        with patch.object(database, "DATABASE_PATH", self.database_path):
            create_result = ticket_tools.create_ticket(
                "Unapproved",
                "Must not be stored.",
            )
            update_result = ticket_tools.update_ticket(
                TICKET_ID,
                status="closed",
            )

        self.assertFalse(create_result["ok"])
        self.assertFalse(update_result["ok"])
        self.assertFalse(self.database_path.exists())

    def test_ticket_tools_return_structured_success_responses(self) -> None:
        with patch.object(database, "DATABASE_PATH", self.database_path):
            created = ticket_tools.create_ticket(
                "Outlook issue",
                "Outlook does not sync.",
                confirmed=True,
            )
            ticket_id = created["ticket"]["ticket_id"]
            status = ticket_tools.get_ticket_status(ticket_id)
            listed = ticket_tools.list_tickets()
            updated = ticket_tools.update_ticket(
                ticket_id,
                status="resolved",
                confirmed=True,
            )

        self.assertTrue(created["ok"])
        self.assertTrue(status["ok"])
        self.assertEqual(listed["count"], 1)
        self.assertTrue(updated["ok"])
        self.assertEqual(updated["ticket"]["status"], "resolved")

    def test_ticket_commands_require_confirmation_and_execute_once(self) -> None:
        with (
            patch("builtins.input", side_effect=[
                "VPN disconnects",
                "VPN drops during meetings.",
                "high",
                "YES",
            ]),
            patch(
                "main.create_ticket",
                return_value={"ok": True, "action": "created"},
            ) as create_mock,
            patch("main.Runner") as runner_mock,
        ):
            handled = asyncio.run(main.handle_ticket_command("/ticket create"))

        self.assertTrue(handled)
        create_mock.assert_called_once_with(
            "VPN disconnects",
            "VPN drops during meetings.",
            "high",
            confirmed=True,
        )
        runner_mock.assert_not_called()

    def test_declined_create_and_close_do_not_write(self) -> None:
        with (
            patch(
                "builtins.input",
                side_effect=[
                    "VPN disconnects",
                    "VPN drops during meetings.",
                    "medium",
                    "NO",
                    "NO",
                ],
            ),
            patch("main.create_ticket") as create_mock,
            patch(
                "main.call_mcp_tool",
                return_value={"ok": True, "ticket": {"ticket_id": TICKET_ID}},
            ),
            patch("main.update_ticket") as update_mock,
        ):
            asyncio.run(main.handle_ticket_command("/ticket create"))
            asyncio.run(main.handle_ticket_command(f"/ticket close {TICKET_ID}"))

        create_mock.assert_not_called()
        update_mock.assert_not_called()

    def test_close_confirmation_calls_update_once(self) -> None:
        with (
            patch("builtins.input", return_value="YES"),
            patch(
                "main.call_mcp_tool",
                return_value={"ok": True, "ticket": {"ticket_id": TICKET_ID}},
            ),
            patch(
                "main.update_ticket",
                return_value={"ok": True, "action": "updated"},
            ) as update_mock,
        ):
            asyncio.run(main.handle_ticket_command(f"/ticket close {TICKET_ID}"))

        update_mock.assert_called_once_with(
            TICKET_ID,
            status="closed",
            confirmed=True,
        )

    def test_main_prints_goodbye_once_on_exit(self) -> None:
        with (
            patch.dict(
                "os.environ",
                {
                    "GOOGLE_API_KEY": "test-key-not-used",
                    "GOOGLE_GENAI_USE_VERTEXAI": "FALSE",
                },
            ),
            patch("main.initialize_database"),
            patch("main.Runner"),
            patch("builtins.input", return_value="exit"),
            patch("builtins.print") as print_mock,
        ):
            result = main.main()

        goodbye_lines = [
            call
            for call in print_mock.call_args_list
            if call.args and str(call.args[0]).strip() == "Goodbye."
        ]
        self.assertEqual(result, 0)
        self.assertEqual(len(goodbye_lines), 1)

    def test_closing_an_already_closed_ticket_does_not_repeat_write(self) -> None:
        with (
            patch(
                "main.call_mcp_tool",
                return_value={
                    "ok": True,
                    "ticket": {"ticket_id": TICKET_ID, "status": "closed"},
                },
            ),
            patch("main.update_ticket") as update_mock,
            patch("builtins.input") as input_mock,
        ):
            asyncio.run(main.handle_ticket_command(f"/ticket close {TICKET_ID}"))

        update_mock.assert_not_called()
        input_mock.assert_not_called()

    def test_simulated_diagnostics_never_claim_real_checks(self) -> None:
        vpn_result = diagnostic_tools.check_vpn_status()
        service_result = diagnostic_tools.check_service_status("Outlook")
        invalid_result = diagnostic_tools.check_service_status(" ")

        self.assertTrue(vpn_result["simulated"])
        self.assertEqual(vpn_result["status"], "not_checked")
        self.assertTrue(service_result["simulated"])
        self.assertIn("No actual service", service_result["message"])
        self.assertFalse(invalid_result["ok"])
        self.assertTrue(invalid_result["simulated"])


if __name__ == "__main__":
    unittest.main()
