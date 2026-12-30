import asyncio
import os
import tempfile
import threading
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, patch

import streamlit as st
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from mcp.client import stdio
from streamlit.testing.v1 import AppTest

import database
import main
from agents import workflow
from mcp_integration import mcp_connection
from ui_backend import DeskSession, DeskWorker, Turn

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class OfflineModel(BaseLlm):
    model: str = "offline"
    answer: str

    async def generate_content_async(self, llm_request, stream=False):
        yield LlmResponse(
            content=types.Content(
                role="model", parts=[types.Part(text=self.answer)]
            ),
            turn_complete=True,
        )


class UiTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(patch.object(database, "DATABASE_PATH", Path(folder.name) / "ui.db"))
        self.enterContext(patch.dict(os.environ, {"GOOGLE_API_KEY": ""}))
        self.addCleanup(st.cache_resource.clear)

    def test_example_key_cannot_enable_gemini(self):
        with patch.dict(os.environ, GOOGLE_API_KEY="your-google-api-key",
                        GOOGLE_GENAI_USE_VERTEXAI="FALSE"):
            app = AppTest.from_file(APP, default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.toggle[0].disabled)
            self.assertFalse(main.has_api_key())

    def test_stale_approval_cannot_authorize_a_replacement_proposal(self):
        async def verify():
            desk = DeskSession()
            proposal = dict(action="create", summary="VPN", description="Timeout", priority="low")
            await desk.apply(True, 0, "review", proposal)
            await desk.apply(True, 1, "reject")
            await desk.apply(True, 2, "review", {**proposal, "summary": "Outlook"})
            await desk.apply(True, 1, "approve")
            self.assertEqual(database.list_tickets(), [])
            await desk.apply(True, 3, "approve")
            await desk.apply(True, 3, "approve")
            self.assertEqual([t["summary"] for t in database.list_tickets()], ["Outlook"])
        asyncio.run(verify())

    def test_dashboard_counts_and_unavailable_snapshot(self):
        app = AppTest.from_file(APP, default_timeout=30).run()
        desk = app.session_state.desk
        desk.tickets = [
            dict(ticket_id=f"TKT-{i:032X}", summary="VPN", status=status, priority="critical")
            for i, status in enumerate(("pending", "open", "closed", "resolved"))
        ]
        app.sidebar.radio[0].set_value("Tickets").run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric], ["4", "2", "2", "2"])
        desk.tickets = None
        desk.dashboard_trace = Turn("Ticket dashboard")
        app.run()
        self.assertFalse(app.exception)
        self.assertFalse(app.metric)
        self.assertTrue(any("could not be loaded" in w.value for w in app.warning))

    def test_worker_rejects_submissions_during_mcp_shutdown(self):
        closing = threading.Event()
        release = threading.Event()

        @asynccontextmanager
        async def connection(toolset):
            yield True
            closing.set()
            release.wait(timeout=5)

        with patch("ui_backend.mcp_connection", connection), ThreadPoolExecutor(1) as pool:
            worker = DeskWorker()
            operation = AsyncMock(return_value="complete")
            first = worker.submit(operation)
            shutdown = pool.submit(worker.close)
            try:
                self.assertTrue(closing.wait(timeout=5))
                self.assertEqual(first.result(timeout=1), "complete")
                with self.assertRaises(RuntimeError):
                    worker.submit(operation)
            finally:
                release.set()
            shutdown.result(timeout=5)
            self.assertFalse(worker.thread.is_alive())
            operation.assert_awaited_once()

    def test_markdown_workflow_timing_and_expandable_evidence(self):
        app = AppTest.from_file(APP, default_timeout=30).run()
        question = "My VPN disconnects after I sign in. What should I check before reconnecting?"
        turn = Turn(question, "**Reconnect**\n\n1. Check Wi-Fi.\n2. Follow `KB-008`.")
        for label in ("Coordinator complete", "Diagnostic complete", "Knowledge complete",
                      "Resolution iteration 1", "Validation: REJECTED (iteration 1)",
                      "Resolution iteration 2", "Validation: APPROVED (iteration 2)"):
            turn.trace(label)
        turn.tool("retrieve_knowledge", {
            "retrieval_status": "success",
            "results": [{"metadata": {"kb_id": "KB-008", "source": "support.txt"},
                         "content": "Use a stable connection.", "distance": 0.3283}],
        }, 12125.7)
        app.session_state.desk.history.append(turn)
        app.run()
        self.assertFalse(app.exception)
        answer = app.chat_message[1].markdown[0]
        self.assertEqual(answer.value, turn.answer)
        self.assertFalse(answer.proto.allow_html)
        self.assertEqual(sum(item.value == question for item in app.text), 2)
        self.assertEqual([tab.label for tab in app.tabs], ["Timeline", "Workflow", "Evidence"])
        labels = [m.value for m in app.tabs[0].markdown]
        for _, event in turn.events:
            self.assertTrue(any(event in label for label in labels), event)
        self.assertIn("12125.7 ms", labels[-1])
        graph = app.get("graphviz_chart")[0].proto.spec
        self.assertIn("REJECTED", graph)
        self.assertIn("APPROVED", graph)
        self.assertNotIn("Intent router", graph)
        self.assertIn("n1_0 -> n2_0", graph)
        self.assertIn("n1_1 -> n2_0", graph)
        self.assertIn("KB-008", app.expander[0].label)
        self.assertIn("0.328", app.expander[0].label)
        self.assertEqual(app.expander[0].text[-1].value, "Use a stable connection.")

    def test_loading_and_independent_browser_sessions(self):
        first = AppTest.from_file(APP, default_timeout=30).run()
        second = AppTest.from_file(APP, default_timeout=30).run()
        self.assertNotEqual(first.session_state.desk.user_id, second.session_state.desk.user_id)
        first.session_state.desk.history.append(Turn("Hello", "Welcome"))
        future = Future()
        future.set_result(None)
        first.session_state.job = (future, "Processing request…")
        with patch.object(st, "spinner", wraps=st.spinner) as spinner:
            first.run()
            spinner.assert_called_once_with("Processing request…", show_time=True)
        self.assertNotIn("job", first.session_state)
        self.assertFalse(first.exception)
        self.assertEqual(len(first.chat_message), 2)
        self.assertFalse(first.get("graphviz_chart"))
        self.assertFalse(first.expander)
        self.assertFalse(first.toggle[0].value)
        self.assertTrue(first.toggle[0].disabled)
        second.run()
        self.assertFalse(second.session_state.desk.history)
        self.assertFalse(second.chat_message)

    def test_dashboard_approval_updates_and_reruns(self):
        children = []
        spawn = stdio._create_platform_compatible_process

        async def track(*args, **kwargs):
            child = await spawn(*args, **kwargs)
            children.append(child)
            return child

        self.enterContext(patch.object(stdio, "_create_platform_compatible_process", track))
        app = AppTest.from_file(APP, default_timeout=90).run()

        def click(label):
            next(b for b in app.button if b.label == label).click().run()
            self.assertFalse(app.exception)

        click("Check VPN status")
        self.assertIn("Simulated diagnostic only", app.session_state.desk.history[-1].answer)
        self.assertIn("check_vpn_status", str(app.session_state.desk.history[-1].events))
        app.sidebar.radio[0].set_value("Tickets").run()
        app.text_input[0].set_value("VPN timeout")
        app.text_area[0].set_value("Drops after connecting")
        click("Review creation")
        app.run()
        self.assertEqual(database.list_tickets(), [])
        click("Approve")
        app.run()
        self.assertEqual(len(database.list_tickets()), 1)
        self.assertEqual(len(app.session_state.desk.tickets), 1)

        for decision, expected in (("Reject", "open"), ("Approve", "resolved")):
            next(r for r in app.radio if r.label == "Ticket action").set_value("Update").run()
            next(s for s in app.selectbox if s.label == "Status").set_value("resolved")
            click("Review update")
            self.assertEqual(database.list_tickets()[0]["status"], "open")
            click(decision)
            self.assertEqual(database.list_tickets()[0]["status"], expected)
        click("Reset conversation")
        self.assertEqual(app.session_state.desk.history, [])
        self.assertIsNone(app.session_state.desk.pending)
        self.assertEqual(len(children), 1)
        st.cache_resource.clear()
        self.assertIsNotNone(children[0].returncode)

    def test_chat_review_is_session_bound_and_single_use(self):
        async def verify():
            desk, other = DeskSession(), DeskSession()
            await desk.apply(True, 0, "chat", "Create a ticket for VPN")
            await desk.apply(True, 1, "chat", "Disconnects during meetings")
            self.assertEqual(desk.pending["phase"], "awaiting_confirmation")
            await other.apply(True, 0, "approve")
            await desk.apply(True, 2, "chat", "YES")
            self.assertEqual(database.list_tickets(), [])
            await desk.apply(True, 3, "approve")
            await desk.apply(True, 3, "approve")
            self.assertEqual(len(database.list_tickets()), 1)
            self.assertFalse(other.history)
            await desk.apply(True, 4, "chat", "Close that ticket")
            self.assertIsNotNone(desk.pending)
            await desk.apply(True, 5, "reset")
            await desk.apply(True, 4, "approve")
            self.assertFalse(desk.history)
            self.assertIsNone(desk.pending)
            self.assertEqual(database.list_tickets()[0]["status"], "open")
            self.assertEqual(database.get_conversation_memory(desk.user_id)["last_ticket_id"],
                             database.list_tickets()[0]["ticket_id"])

        asyncio.run(verify())

    def test_adk_trace_and_retrieved_evidence_with_scripted_models(self):
        query = "My VPN connection times out"
        tool = AsyncMock()
        tool.name = "retrieve_knowledge"
        tool.run_async.return_value = {"structuredContent": {
            "query": query, "retrieval_status": "success",
            "results": [{"metadata": {"kb_id": "KB-008"}, "distance": 0.33,
                         "content": "Use a stable connection."}],
        }}

        async def verify():
            desk = DeskSession()
            async with mcp_connection(main.MCP_TOOLSET):
                await desk.apply(True, 0, "chat", query, True)
            turn = desk.history[-1]
            self.assertEqual(turn.answer, "Use a stable connection (KB-008).")
            self.assertEqual(turn.articles[0]["metadata"]["kb_id"], "KB-008")
            labels = [label for _, label in turn.events]
            self.assertIn("Validation: APPROVED (iteration 1)", labels)
            self.assertTrue(any("retrieve_knowledge" in s and "ms" in s for s in labels))
            self.assertNotIn("private analysis", str(labels))
            tool.run_async.assert_awaited_once()

        with ExitStack() as stack:
            for agent, answer in (
                (workflow.root_agent, "unexpected routing"),
                (workflow.coordinator_agent, "VPN"),
                (workflow.knowledge_agent, "RELEVANT: YES\nKB-008: use a stable connection."),
                (workflow.diagnostic_agent, "private analysis"),
                (workflow.resolution_agent, "Use a stable connection (KB-008)."),
                (workflow.validation_agent, "APPROVED"),
            ):
                stack.enter_context(patch.object(agent, "model", OfflineModel(answer=answer)))
            stack.enter_context(patch("ui_backend.model_configured", return_value=True))
            stack.enter_context(patch.object(main.MCP_TOOLSET, "get_tools", return_value=[tool]))
            asyncio.run(verify())

    def test_local_mode_blocks_model_and_redacts_errors(self):
        async def verify():
            desk = DeskSession()
            with patch.object(desk.runner, "run_async") as run:
                await desk.apply(True, 0, "chat", "VPN failed", True)
                run.assert_not_called()
            self.assertIn("disabled", desk.history[-1].answer)
            with patch("main.process_turn", side_effect=RuntimeError("private server detail")):
                await desk.apply(True, 1, "chat", "hello")
            self.assertNotIn("private server detail", str(desk.history))

        asyncio.run(verify())
