"""Streamlit session state and the shared, serialized local MCP worker."""
import asyncio
import atexit
import os
import threading
import time
import uuid
from concurrent.futures import Future
from dataclasses import dataclass, field

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import errors

import database
import main
from mcp_integration import call_mcp_tool, mcp_connection, observe_tools
from tools.ticket_conversation import PENDING_TICKET_ACTION_KEY, request_ticket_review


class DeskWorker:
    """Keep the ADK toolset on one loop across Streamlit script reruns."""

    def __init__(self):
        self.started = threading.Event()
        self.lifecycle = threading.Lock()
        self.closing = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.started.wait()
        atexit.register(self.close)

    def _run(self):
        asyncio.run(self._serve())

    async def _serve(self):
        self.loop = asyncio.get_running_loop()
        self.jobs = asyncio.Queue()
        self.started.set()
        async with mcp_connection(main.MCP_TOOLSET) as ready:
            while (job := await self.jobs.get()) is not None:
                operation, args, future = job
                try:
                    future.set_result(await operation(ready, *args))
                except Exception as exc:
                    future.set_exception(exc)
                finally:
                    del job, operation, args, future

    def submit(self, operation, *args):
        # Never enqueue a job behind the stop sentinel.
        with self.lifecycle:
            if self.closing or not self.thread.is_alive():
                raise RuntimeError("MCP worker stopped.")
            future = Future()
            self.loop.call_soon_threadsafe(self.jobs.put_nowait, (operation, args, future))
            return future

    def close(self):
        atexit.unregister(self.close)
        with self.lifecycle:
            if not self.closing and self.thread.is_alive():
                self.closing = True
                self.loop.call_soon_threadsafe(self.jobs.put_nowait, None)
        self.thread.join(timeout=10)


def model_configured():
    return bool(os.getenv("GOOGLE_API_KEY")) and os.getenv(
        "GOOGLE_GENAI_USE_VERTEXAI", "FALSE"
    ).strip().lower() in {"false", "0", "no"}


@dataclass
class Turn:
    question: str
    answer: str = ""
    events: list = field(default_factory=list)
    articles: list = field(default_factory=list)
    started: float = field(default_factory=time.perf_counter)

    def trace(self, message):
        label = message.removeprefix("[trace] ")
        # ADK also emits function response events. Use the measured MCP call once.
        if not label.startswith("MCP ->"):
            self.events.append((time.perf_counter() - self.started, label))

    def tool(self, name, result, elapsed_ms):
        status = result.get("retrieval_status") or result.get("status", "completed")
        if result.get("ok") is False:
            status = "failed"
        if result.get("simulated"):
            status = f"simulated · {status}"
        self.trace(f"MCP · {name} · {elapsed_ms:.1f} ms · {status}")
        if name == "retrieve_knowledge":
            self.articles.extend(result.get("results", []))


class DeskSession:
    """Owned by a single browser session. Only the worker mutates conversations."""

    def __init__(self):
        self.user_id = uuid.uuid4().hex
        self.session_id = None
        self.service = InMemorySessionService()
        self.runner = Runner(
            agent=main.root_agent, app_name=main.APP_NAME, session_service=self.service
        )
        self.revision = 0
        self.history = []
        self.pending = None
        self.tickets = None
        self.dashboard_trace = None
        self.progress = ""

    async def _session(self):
        return await self.service.get_session(
            app_name=main.APP_NAME, user_id=self.user_id, session_id=self.session_id
        )

    async def apply(self, ready, revision, action, value=None, allow_model=False):
        # Reruns or stale buttons cannot consume a second approval.
        if revision != self.revision:
            return
        self.progress = ""
        self.revision += 1
        if self.session_id is None:
            database.initialize_database()
            session = await self.service.create_session(
                app_name=main.APP_NAME, user_id=self.user_id, session_id=uuid.uuid4().hex
            )
            self.session_id = session.id
        if action == "reset":
            database.clear_issue_summary(self.user_id)
            await self.service.delete_session(
                app_name=main.APP_NAME, user_id=self.user_id, session_id=self.session_id
            )
            self.session_id = self.pending = self.tickets = self.dashboard_trace = None
            self.history.clear()
            return

        if action == "refresh":
            self.dashboard_trace = Turn("Ticket dashboard")
            with observe_tools(self.dashboard_trace.tool):
                result = await call_mcp_tool("list_tickets", {"limit": 100})
            self.tickets = result.get("tickets") if result.get("ok") else None
            return

        pending = (await self._session()).state.get(PENDING_TICKET_ACTION_KEY)
        awaiting = pending and pending.get("phase") == "awaiting_confirmation"
        if action == "review":
            if pending:
                return
            await request_ticket_review(
                self.service, main.APP_NAME, self.user_id, self.session_id, value
            )
        else:
            if action in {"approve", "reject"}:
                if not awaiting or pending != self.pending:
                    return
                text = "YES" if action == "approve" else "NO"
                label = f"{action.title()} ticket {pending['action']}"
            elif action == "chat" and not awaiting:
                text = label = value.strip()
                if not text:
                    return
            else:
                return
            turn = Turn(label)

            def show_event(message):
                turn.trace(message)
                if message == "[trace] Coordinator complete":
                    self.progress = "Retrieving evidence and processing diagnostics… The first search can take a minute."
                elif message.startswith("[trace] Resolution"):
                    self.progress = "Validating the proposed resolution…"
                else:
                    self.progress = message.removeprefix("[trace] ")

            try:
                with observe_tools(turn.tool):
                    turn.answer = await main.process_turn(
                        self.service, self.runner, self.user_id, self.session_id,
                        text, ready, trace=show_event,
                        allow_model=allow_model and model_configured(),
                    )
            except Exception as exc:
                await main.clear_failed_workflow_state(self.service, self.session_id, self.user_id)
                turn.answer = (
                    main.api_error_message(exc) if isinstance(exc, errors.APIError)
                    else "The request could not finish. Check ticket status before retrying."
                )
                turn.trace("Request failed")
            self.history.append(turn)
            if action == "approve":
                self.tickets = self.dashboard_trace = None
        self.pending = (await self._session()).state.get(PENDING_TICKET_ACTION_KEY)
        if action == "chat" and self.pending and self.pending["phase"] == "awaiting_confirmation":
            self.history[-1].answer = "Review the ticket details before approving or rejecting."
