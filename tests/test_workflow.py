import asyncio
import json
import unittest
from collections.abc import AsyncGenerator
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, patch

from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agent import root_agent, troubleshooting_workflow
from agents.routing import ROUTE_KNOWLEDGE, ROUTE_WORKFLOW, route_intent
from agents.workflow import (
    APPROVED_KEY,
    CLASSIFICATION_KEY,
    CURRENT_REQUEST_KEY,
    DIAGNOSTIC_KEY,
    KNOWLEDGE_KEY,
    MODEL,
    NO_KB_EVIDENCE_RESPONSE,
    NOT_VALIDATED_RESPONSE,
    RESOLUTION_KEY,
    RETRIEVED_KEY,
    SESSION_MEMORY_KEY,
    VALIDATION_KEY,
    WORKFLOW_STATE_KEYS,
    coordinator_agent,
    diagnostic_instructions,
    diagnostic_agent,
    is_resolution_approved,
    knowledge_agent,
    provide_final_response,
    resolution_agent,
    resolution_validation_loop,
    stop_loop_when_approved,
    validation_instructions,
    validation_outcome,
    router_instructions,
    validation_agent,
    workflow_state_delta,
    knowledge_instructions,
    resolution_instructions,
)
from main import (
    include_simulated_diagnostics,
    log_exception_for_debug,
    report_api_error,
    trace_agent_event,
)
from tools.diagnostic_tools import check_service_status, check_vpn_status
from agents.workflow import MCP_TOOLSET
from mcp_integration import READ_ONLY_MCP_TOOLS, mcp_connection, mcp_request, run_workflow_tool
from tools.ticket_tools import create_ticket as create_ticket_tool
from tools.ticket_tools import get_ticket_status, list_tickets
from tools.ticket_tools import update_ticket as update_ticket_tool


def evidence(query, kb_id="KB-009"):
    return {
        "query": query,
        "retrieval_status": "success",
        "results": [{"metadata": {"kb_id": kb_id}, "distance": 0.34, "content": "Support steps"}],
    }


class ScriptedLlm(BaseLlm):
    model: str = "mock"
    agent_role: str
    responses: list[str]
    parallel_barrier: ClassVar[asyncio.Barrier | None] = None
    parallel_arrivals: ClassVar[int] = 0

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        if stream:
            raise AssertionError("Scripted model only supports non-streaming requests.")
        if not llm_request.contents:
            raise AssertionError("ADK sent an empty model request.")
        if self.agent_role in {"knowledge", "diagnostic"}:
            barrier = self.parallel_barrier
            if barrier is not None:
                type(self).parallel_arrivals += 1
                await asyncio.wait_for(barrier.wait(), timeout=2)
        response = self.responses.pop(0)
        yield LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text=response)],
            ),
            usageMetadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=1,
                candidates_token_count=1,
                total_token_count=2,
            ),
            turn_complete=True,
        )


class DelegatingLlm(BaseLlm):
    model: str = "mock-router"
    calls: int = 0

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        self.calls += 1
        if stream or not llm_request.contents:
            raise AssertionError("Router received an invalid model request.")
        yield LlmResponse(
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            id="workflow-transfer",
                            name="transfer_to_agent",
                            args={"agent_name": troubleshooting_workflow.name},
                        )
                    )
                ],
            ),
            usageMetadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=1,
                candidates_token_count=1,
                total_token_count=2,
            ),
            turn_complete=True,
        )


class WorkflowTests(unittest.TestCase):
    def test_root_uses_requested_native_workflow_structure(self) -> None:
        self.assertIsInstance(root_agent, LlmAgent)
        self.assertEqual(root_agent.sub_agents, [troubleshooting_workflow])
        self.assertIn("delegate to agentdesk_workflow", router_instructions(
            SimpleNamespace(state={CURRENT_REQUEST_KEY: "VPN issue"})
        ))
        self.assertIsInstance(troubleshooting_workflow, SequentialAgent)
        self.assertEqual(troubleshooting_workflow.sub_agents[0], coordinator_agent)
        self.assertNotIn(get_ticket_status, coordinator_agent.tools)
        self.assertNotIn(list_tickets, coordinator_agent.tools)

        parallel = troubleshooting_workflow.sub_agents[1]
        self.assertIsInstance(parallel, ParallelAgent)
        self.assertEqual(parallel.sub_agents, [knowledge_agent, diagnostic_agent])
        self.assertIn(MCP_TOOLSET, knowledge_agent.tools)
        self.assertIn(MCP_TOOLSET, diagnostic_agent.tools)
        self.assertEqual(
            MCP_TOOLSET.tool_filter,
            READ_ONLY_MCP_TOOLS,
        )
        self.assertEqual(diagnostic_agent.output_key, DIAGNOSTIC_KEY)
        agent_tools = [
            tool
            for agent in (
                coordinator_agent,
                knowledge_agent,
                diagnostic_agent,
                resolution_agent,
                validation_agent,
            )
            for tool in agent.tools
        ]
        self.assertNotIn(create_ticket_tool, agent_tools)
        self.assertNotIn(update_ticket_tool, agent_tools)
        self.assertNotIn(get_ticket_status, agent_tools)
        self.assertNotIn(list_tickets, agent_tools)

        loop = troubleshooting_workflow.sub_agents[2]
        self.assertIsInstance(loop, LoopAgent)
        self.assertEqual(loop, resolution_validation_loop)
        self.assertEqual(loop.sub_agents, [resolution_agent, validation_agent])
        self.assertEqual(loop.max_iterations, 2)

    def test_gemini_sdk_retry_is_bounded_to_429_and_503(self) -> None:
        retry_options = MODEL.retry_options
        self.assertIsNotNone(retry_options)
        self.assertEqual(retry_options.attempts, 2)
        self.assertEqual(retry_options.http_status_codes, [429, 503])
        self.assertEqual(retry_options.initial_delay, 0.5)
        self.assertEqual(retry_options.max_delay, 1.0)
        self.assertTrue(
            all(
                agent.model is MODEL
                for agent in (
                    coordinator_agent,
                    knowledge_agent,
                    diagnostic_agent,
                    resolution_agent,
                    validation_agent,
                    root_agent,
                )
            )
        )

    def test_vpn_and_installation_evidence_survives_mcp_and_validation(self) -> None:
        async def verify(query, route, kb_id):
            self.assertEqual(route_intent(query), route)
            context = SimpleNamespace(state=workflow_state_delta(query))
            tool = AsyncMock()
            tool.name = "retrieve_knowledge"
            # FastMCP 1.x sends the result as a JSON text block.
            tool.run_async.return_value = {
                "isError": False,
                "content": [{"type": "text", "text": json.dumps(evidence(query, kb_id))}],
            }
            with patch.object(MCP_TOOLSET, "get_tools", return_value=[tool]):
                async with mcp_connection(MCP_TOOLSET):
                    with mcp_request():
                        await knowledge_agent.before_agent_callback(context)
                        repeated = await run_workflow_tool(tool, {"query": query}, None)
                        self.assertEqual(repeated, context.state[RETRIEVED_KEY])
            tool.run_async.assert_awaited_once_with(
                args={"query": query, "top_k": 3}, tool_context=None
            )
            prompt = knowledge_instructions(context)
            self.assertIn(kb_id, prompt)
            self.assertIn("Support steps", prompt)
            self.assertIn('"distance": 0.34', prompt)
            context.state[KNOWLEDGE_KEY] = f"**RELEVANT: YES**\n{kb_id}: Support steps"
            for instructions in (resolution_instructions, validation_instructions):
                self.assertIn(f"Retrieved KB IDs: ['{kb_id}']", instructions(context))
            context.state[RESOLUTION_KEY] = f"Follow {kb_id}."
            context.state[VALIDATION_KEY] = "APPROVED"
            context.state[APPROVED_KEY] = "true"
            self.assertEqual(provide_final_response(context).parts[0].text, f"Follow {kb_id}.")

        for case in (
            ("My VPN connection times out", ROUTE_WORKFLOW, "KB-008"),
            ("How do I install Outlook?", ROUTE_KNOWLEDGE, "KB-041"),
        ):
            with self.subTest(query=case[0]):
                asyncio.run(verify(*case))

    def test_unverified_or_stale_evidence_cannot_authorize_a_procedure(self) -> None:
        query = "My VPN connection times out"
        for result in (
            evidence("previous request", "KB-008"),
            evidence(query, "KB-041"),
            {"query": query, "retrieval_status": "empty", "results": []},
            {"query": query, "retrieval_status": "failure", "results": []},
        ):
            state = {
                CURRENT_REQUEST_KEY: query,
                RETRIEVED_KEY: result,
                KNOWLEDGE_KEY: "RELEVANT: YES\nKB-008",
                APPROVED_KEY: "true",
                VALIDATION_KEY: "APPROVED",
                RESOLUTION_KEY: "Follow KB-008.",
            }
            answer = provide_final_response(SimpleNamespace(state=state))
            self.assertEqual(answer.parts[0].text, NO_KB_EVIDENCE_RESPONSE)

    def test_terminal_api_errors_and_debug_logs_omit_sensitive_details(self) -> None:
        for code, message in (
            (429, "quota or rate limit"),
            (503, "temporarily unavailable"),
        ):
            output = StringIO()
            with redirect_stdout(output):
                report_api_error(SimpleNamespace(code=code))
            self.assertIn(message, output.getvalue())
            self.assertNotIn("Traceback", output.getvalue())

        with self.assertLogs("agentdesk", level="DEBUG") as logs:
            try:
                raise RuntimeError("full diagnostic detail")
            except RuntimeError:
                log_exception_for_debug("Gemini request failed.")
        self.assertIn("RuntimeError", logs.output[0])
        self.assertNotIn("full diagnostic detail", str(logs.output))

    def test_delegated_repeat_and_direct_request_share_one_agent_tree(self) -> None:
        workflow_agents = [
            coordinator_agent,
            knowledge_agent,
            diagnostic_agent,
            resolution_agent,
            validation_agent,
        ]
        scripted_responses = [
            ["VPN issue"],
            ["RELEVANT: YES\nKB-009 supports reconnecting."],
            ["Symptoms suggest a tunnel issue."],
            ["Reconnect following KB-009."],
            ["APPROVED\nEvidence and safety verified."],
        ]
        original_models = [agent.model for agent in workflow_agents]
        original_router_model = root_agent.model
        mocked_models = [
            ScriptedLlm(agent_role=role, responses=responses * 3)
            for role, responses in zip(
                ["coordinator", "knowledge", "diagnostic", "resolution", "validation"],
                scripted_responses,
            )
        ]

        async def run_router():
            session_service = InMemorySessionService()
            await session_service.create_session(
                app_name="router_test",
                user_id="test_user",
                session_id="router_session",
            )
            runner = Runner(
                agent=root_agent,
                app_name="router_test",
                session_service=session_service,
            )
            responses = []
            query_text = "VPN loses its connection during meetings"
            for query in (query_text, query_text, "VPN disconnects during meetings."):
                async for event in runner.run_async(
                    user_id="test_user",
                    session_id="router_session",
                    new_message=types.Content(
                        role="user",
                        parts=[types.Part(text=query)],
                    ),
                    state_delta=workflow_state_delta(query),
                ):
                    if event.is_final_response() and event.content:
                        responses.append(
                            (
                                event.author,
                                "".join(
                                    part.text
                                    for part in event.content.parts
                                    if part.text
                                ),
                            )
                        )
            session = await session_service.get_session(
                app_name="router_test", user_id="test_user", session_id="router_session"
            )
            for event in session.events:
                if event.author != "user":
                    self.assertIsNotNone(root_agent.find_agent(event.author))
            self.assertEqual(root_agent.model.calls, 1)
            return responses

        try:
            root_agent.model = DelegatingLlm()
            for agent, mock_model in zip(workflow_agents, mocked_models):
                agent.model = mock_model
            ScriptedLlm.parallel_barrier = asyncio.Barrier(2)
            with (
                patch.object(MCP_TOOLSET, "get_tools", return_value=[]),
                patch("agents.workflow.call_mcp_tool",
                      side_effect=lambda name, args: evidence(args["query"])),
            ):
                result = asyncio.run(run_router())
        finally:
            ScriptedLlm.parallel_barrier = None
            root_agent.model = original_router_model
            for agent, original_model in zip(workflow_agents, original_models):
                agent.model = original_model

        workflow_responses = [
            text
            for author, text in result
            if author == troubleshooting_workflow.name
        ]
        self.assertEqual(workflow_responses, ["Reconnect following KB-009."] * 3)
        self.assertEqual(sum(len(model.responses) for model in mocked_models), 0)

    def test_router_asks_for_clarification_when_no_agent_is_relevant(self) -> None:
        original_model = root_agent.model

        async def run_router():
            session_service = InMemorySessionService()
            await session_service.create_session(
                app_name="clarification_test",
                user_id="test_user",
                session_id="clarification_session",
            )
            runner = Runner(
                agent=root_agent,
                app_name="clarification_test",
                session_service=session_service,
            )
            responses = []
            async for event in runner.run_async(
                user_id="test_user",
                session_id="clarification_session",
                new_message=types.Content(
                    role="user",
                    parts=[types.Part(text="Can you help me?")],
                ),
                state_delta=workflow_state_delta("Can you help me?"),
            ):
                if (
                    event.author == root_agent.name
                    and event.is_final_response()
                    and event.content
                ):
                    responses.append(
                        "".join(part.text for part in event.content.parts if part.text)
                    )
            return responses

        try:
            root_agent.model = ScriptedLlm(
                agent_role="router",
                responses=["I need more context."],
            )
            result = asyncio.run(run_router())
        finally:
            root_agent.model = original_model

        self.assertEqual(
            result[-1],
            (
                "Could you describe the IT issue or the documented "
                "procedure you need help with?"
            ),
        )

    def test_state_delta_clears_previous_results_and_sets_current_request(self) -> None:
        state_delta = workflow_state_delta(
            "VPN disconnects during meetings",
            session_memory="VPN support",
        )

        self.assertEqual(
            state_delta[CURRENT_REQUEST_KEY],
            "VPN disconnects during meetings",
        )
        for key in WORKFLOW_STATE_KEYS:
            if key != CURRENT_REQUEST_KEY:
                self.assertEqual(state_delta[key], "")
        self.assertEqual(state_delta[SESSION_MEMORY_KEY], "VPN support")
        self.assertNotIn(SESSION_MEMORY_KEY, WORKFLOW_STATE_KEYS)

    def test_approval_requires_exact_marker_and_a_resolution(self) -> None:
        approved_state = {
            VALIDATION_KEY: "APPROVED\nMeets the checks.",
            RESOLUTION_KEY: "1. Reconnect to the VPN.",
        }
        self.assertTrue(is_resolution_approved(approved_state))
        self.assertFalse(
            is_resolution_approved(
                {
                    VALIDATION_KEY: "NOT APPROVED",
                    RESOLUTION_KEY: "Unverified instructions",
                }
            )
        )
        self.assertFalse(
            is_resolution_approved(
                {VALIDATION_KEY: "APPROVED", RESOLUTION_KEY: " "}
            )
        )
        self.assertEqual(validation_outcome("REJECTED\nNeeds evidence."), "REJECTED")
        self.assertEqual(validation_outcome("unclear"), "UNKNOWN")

    def test_instruction_providers_use_shared_workflow_state(self) -> None:
        context = SimpleNamespace(
            state={
                CURRENT_REQUEST_KEY: "Outlook will not sync",
                CLASSIFICATION_KEY: "Outlook synchronization",
                KNOWLEDGE_KEY: "RELEVANT: YES\nKB-028: Outbox guidance",
                DIAGNOSTIC_KEY: "The reported symptom suggests a sync issue.",
                RESOLUTION_KEY: "Check connection status and retry.",
                VALIDATION_KEY: "REJECTED\nAdd an escalation criterion.",
            }
        )

        self.assertIn("Outlook synchronization", knowledge_instructions(context))
        self.assertIn("KB-028: Outbox guidance", resolution_instructions(context))
        self.assertIn("REJECTED", resolution_instructions(context))
        self.assertIn(
            "simulated diagnostic results separately",
            resolution_instructions(context),
        )
        self.assertIn(
            "exact returned status and message",
            diagnostic_instructions(context),
        )
        self.assertIn(
            "diagnostics separately",
            validation_instructions(context),
        )
        self.assertIn(
            "do not provide troubleshooting steps",
            resolution_instructions(
                SimpleNamespace(
                    state={
                        CURRENT_REQUEST_KEY: "VPN issue",
                        KNOWLEDGE_KEY: (
                            "RELEVANT: NO\nNo relevant article was found."
                        ),
                        DIAGNOSTIC_KEY: "",
                        CLASSIFICATION_KEY: "VPN",
                        VALIDATION_KEY: "",
                    }
                )
            ),
        )
        self.assertIn(
            "approve only a response",
            validation_instructions(context),
        )
        self.assertIn(
            "Check connection status and retry.",
            validation_instructions(context),
        )

    def test_simulated_diagnostic_result_is_shown_from_tool_response(self) -> None:
        result = check_vpn_status()

        check = ("VPN", result)
        answer = "Try reconnecting the VPN."
        final_text = include_simulated_diagnostics(answer, [check, check])
        self.assertEqual(final_text.count("not_checked"), 1)
        self.assertEqual(final_text.count(result["message"]), 1)
        self.assertEqual(include_simulated_diagnostics(final_text, [check]), final_text)
        self.assertEqual(include_simulated_diagnostics(answer, []), answer)
        partial = include_simulated_diagnostics("VPN status: not_checked", [check])
        self.assertEqual(partial.count("not_checked"), 1)
        self.assertIn(result["message"], partial)

    def test_distinct_services_keep_their_status_and_share_one_disclaimer(self) -> None:
        checks = [(name, check_service_status(name)) for name in ("Outlook", "Network")]
        response = include_simulated_diagnostics("", checks)
        self.assertIn("Outlook status: not_checked", response)
        self.assertIn("Network status: not_checked", response)
        self.assertEqual(response.count("Simulated diagnostic only."), 1)

    def test_approved_validation_marks_state_and_escalates_loop(self) -> None:
        context = SimpleNamespace(
            state={
                VALIDATION_KEY: "APPROVED\nSafe and supported.",
                RESOLUTION_KEY: "Follow KB-009 and reconnect.",
            },
            actions=SimpleNamespace(escalate=False),
        )

        stop_loop_when_approved(context)

        self.assertEqual(context.state[APPROVED_KEY], "true")
        self.assertTrue(context.actions.escalate)

    def test_rejected_validation_does_not_escalate_or_show_proposal(self) -> None:
        context = SimpleNamespace(
            state={
                APPROVED_KEY: "",
                VALIDATION_KEY: "REJECTED\nThe steps lack evidence.",
                RESOLUTION_KEY: "Unverified instructions.",
            },
            actions=SimpleNamespace(escalate=False),
        )

        stop_loop_when_approved(context)
        response = provide_final_response(context)

        self.assertFalse(context.actions.escalate)
        self.assertEqual(response.parts[0].text, NOT_VALIDATED_RESPONSE)
        self.assertNotIn("Unverified instructions", response.parts[0].text)

    def test_final_response_returns_proposal_only_after_approval(self) -> None:
        context = SimpleNamespace(
            state={
                APPROVED_KEY: "true",
                VALIDATION_KEY: "APPROVED\nSafe and supported.",
                RESOLUTION_KEY: "1. Follow KB-009 and reconnect.",
                CLASSIFICATION_KEY: "VPN",
                CURRENT_REQUEST_KEY: "VPN issue",
                RETRIEVED_KEY: evidence("VPN issue"),
                KNOWLEDGE_KEY: "RELEVANT: YES\nKB-009: reconnect guidance",
                DIAGNOSTIC_KEY: "Reported symptoms suggest a tunnel issue.",
            }
        )

        response = provide_final_response(context)

        self.assertEqual(
            response.parts[0].text,
            "1. Follow KB-009 and reconnect.",
        )
        self.assertEqual(len(response.parts), 1)

    def test_approved_draft_must_cite_only_current_relevant_articles(self):
        for draft in ("Reconnect.", "Follow KB-999.", "Follow KB-009 and KB-999."):
            with self.subTest(draft=draft):
                state = {
                    APPROVED_KEY: "true", VALIDATION_KEY: "APPROVED", RESOLUTION_KEY: draft,
                    CURRENT_REQUEST_KEY: "VPN", RETRIEVED_KEY: evidence("VPN"),
                    KNOWLEDGE_KEY: "RELEVANT: YES\nKB-009",
                }
                response = provide_final_response(SimpleNamespace(state=state))
                self.assertEqual(response.parts[0].text, NO_KB_EVIDENCE_RESPONSE)

    def test_approved_resolution_without_relevant_kb_reference_is_abstained(self) -> None:
        context = SimpleNamespace(
            state={
                APPROVED_KEY: "true",
                VALIDATION_KEY: "APPROVED\nSafe and supported.",
                RESOLUTION_KEY: "Use an invented company VPN reset procedure.",
                KNOWLEDGE_KEY: (
                    "RELEVANT: NO\nKB-099 is unrelated to the request."
                ),
            }
        )

        response = provide_final_response(context)

        self.assertEqual(response.parts[0].text, NO_KB_EVIDENCE_RESPONSE)
        self.assertNotIn("invented company VPN", response.parts[0].text)

    def test_mocked_runner_preserves_history_and_rejects_stale_results(self) -> None:
        agents = [
            coordinator_agent,
            knowledge_agent,
            diagnostic_agent,
            resolution_agent,
            validation_agent,
        ]
        scripted_responses = [
            ["VPN", "Outlook"],
            [
                "RELEVANT: YES\nKB-009 applies.",
                "RELEVANT: YES\nKB-028 applies.",
            ],
            ["VPN tunnel symptoms.", "Outlook sync symptoms."],
            [
                "First approved steps with KB-009.",
                "Unverified second-turn proposal A.",
                "Unverified second-turn proposal B.",
            ],
            [
                "APPROVED\nSafe and supported.",
                "REJECTED\nMissing evidence.",
                "REJECTED\nStill unsupported.",
            ],
        ]
        original_models = [agent.model for agent in agents]
        mock_models = [
            ScriptedLlm(agent_role=role, responses=responses)
            for role, responses in zip(
                ["coordinator", "knowledge", "diagnostic", "resolution", "validation"],
                scripted_responses,
            )
        ]

        async def run_two_turns():
            session_service = InMemorySessionService()
            await session_service.create_session(
                app_name="workflow_test",
                user_id="test_user",
                session_id="test_session",
            )
            runner = Runner(
                agent=troubleshooting_workflow,
                app_name="workflow_test",
                session_service=session_service,
            )
            final_responses = []
            validation_traces = []
            user_requests = [
                "VPN disconnects during meetings",
                "Outlook is not synchronizing",
            ]
            for turn_index, user_input in enumerate(user_requests):
                loop_iteration = 0
                if turn_index:
                    ScriptedLlm.parallel_barrier = None
                message = types.Content(
                    role="user",
                    parts=[types.Part(text=user_input)],
                )
                async for event in runner.run_async(
                    user_id="test_user",
                    session_id="test_session",
                    new_message=message,
                    state_delta=workflow_state_delta(user_input),
                ):
                    trace, loop_iteration, _ = trace_agent_event(
                        event,
                        loop_iteration,
                    )
                    if trace and "Validation:" in trace:
                        validation_traces.append(trace)
                    if (
                        event.author == troubleshooting_workflow.name
                        and event.is_final_response()
                        and event.content
                    ):
                        final_responses.append(
                            "".join(
                                part.text
                                for part in event.content.parts
                                if part.text
                            )
                        )

            session = await session_service.get_session(
                app_name="workflow_test",
                user_id="test_user",
                session_id="test_session",
            )
            if session is None:
                raise AssertionError("The workflow session was not retained.")
            return final_responses, validation_traces, session

        try:
            ScriptedLlm.parallel_barrier = asyncio.Barrier(2)
            ScriptedLlm.parallel_arrivals = 0
            for agent, mock_model in zip(agents, mock_models):
                agent.model = mock_model
            with (
                patch.object(MCP_TOOLSET, "get_tools", return_value=[]),
                patch("agents.workflow.call_mcp_tool",
                      side_effect=lambda name, args: evidence(args["query"])),
            ):
                final_responses, validation_traces, session = asyncio.run(run_two_turns())
        finally:
            ScriptedLlm.parallel_barrier = None
            for agent, original_model in zip(agents, original_models):
                agent.model = original_model

        self.assertEqual(ScriptedLlm.parallel_arrivals, 2)
        self.assertEqual(
            validation_traces,
            [
                "[trace] Validation: APPROVED (iteration 1)",
                "[trace] Validation: REJECTED (iteration 1)",
                "[trace] Validation: REJECTED (iteration 2)",
            ],
        )
        self.assertEqual(final_responses[0], "First approved steps with KB-009.")
        self.assertEqual(final_responses[1], NOT_VALIDATED_RESPONSE)
        self.assertEqual(
            session.state[CURRENT_REQUEST_KEY],
            "Outlook is not synchronizing",
        )
        self.assertEqual(session.state[APPROVED_KEY], "")
        self.assertEqual(
            session.state[RESOLUTION_KEY],
            "Unverified second-turn proposal B.",
        )
        self.assertEqual(
            session.state[DIAGNOSTIC_KEY],
            "Outlook sync symptoms.",
        )
        self.assertEqual(
            len([event for event in session.events if event.author == "user"]),
            2,
        )
        self.assertEqual(
            len(
                [
                    event
                    for event in session.events
                    if event.author == troubleshooting_workflow.name
                    and event.is_final_response()
                ]
            ),
            2,
        )
        self.assertEqual(len(mock_models[3].responses), 0)
        self.assertEqual(len(mock_models[4].responses), 0)


if __name__ == "__main__":
    unittest.main()
