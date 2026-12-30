import asyncio
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from mcp.client import stdio

import mcp_server
from mcp_integration import (
    MCP_SERVER_PATH,
    MCP_TIMEOUT_SECONDS,
    READ_ONLY_MCP_TOOLS,
    RETRIEVAL_TIMEOUT_SECONDS,
    mcp_connection,
    call_mcp_tool,
    create_mcp_toolset,
    initialize_mcp_connections,
    mcp_request,
    run_workflow_tool,
)


class McpTests(unittest.TestCase):
    def test_text_fallback_and_malformed_responses_do_not_reuse_old_evidence(self):
        tool = AsyncMock()
        tool.name = "retrieve_knowledge"
        payload = {"results": [{"metadata": {"kb_id": "KB-008"}}]}
        tool.run_async.side_effect = [
            {"content": [{"text": json.dumps(payload)}]},
            {"content": [{"text": "invalid JSON"}]},
            {"isError": True, "structuredContent": payload},
        ]

        async def verify():
            with mcp_request():
                for query in ("VPN", "Outlook", "Windows"):
                    result = await run_workflow_tool(tool, {"query": query}, None)
                    if query == "VPN":
                        self.assertEqual(result, payload)
                    else:
                        self.assertEqual(result["status"], "mcp_error")
                        self.assertNotIn("results", result)
        asyncio.run(verify())

    @staticmethod
    def _structured_result(result: object) -> dict:
        if isinstance(result, list) and result:
            text = getattr(result[0], "text", None)
            if isinstance(text, str):
                return json.loads(text)
        if isinstance(result, dict):
            return result
        raise AssertionError("MCP returned no structured JSON result.")

    def test_stdio_toolset_uses_current_interpreter_and_absolute_paths(self) -> None:
        toolset = create_mcp_toolset()
        params = toolset.connection_params

        self.assertEqual(params.server_params.command, sys.executable)
        self.assertEqual(params.server_params.args, [str(MCP_SERVER_PATH)])
        self.assertEqual(params.server_params.cwd, MCP_SERVER_PATH.parent)
        self.assertEqual(
            Path(params.server_params.env["HF_HOME"]).is_absolute(),
            True,
        )
        self.assertEqual(toolset.tool_filter, READ_ONLY_MCP_TOOLS)
        self.assertNotIn("create_ticket", toolset.tool_filter)
        self.assertNotIn("update_ticket", toolset.tool_filter)

    def test_server_discovers_only_read_only_tools(self) -> None:
        tools = asyncio.run(mcp_server.mcp.list_tools())
        names = {tool.name for tool in tools}

        self.assertEqual(
            names,
            {
            "retrieve_knowledge",
            "check_vpn_status",
            "check_service_status",
            "get_ticket_status",
            "list_tickets",
            },
        )
        self.assertTrue(names.isdisjoint({"create_ticket", "update_ticket"}))

    def test_server_invokes_existing_knowledge_logic(self) -> None:
        expected = {
            "query": "VPN issue",
            "results": [],
            "error": "No relevant articles.",
        }
        with patch.object(
            mcp_server,
            "existing_retrieve_knowledge",
            return_value=expected,
        ) as retrieve:
            result = asyncio.run(
                mcp_server.mcp.call_tool(
                    "retrieve_knowledge",
                    {"query": "VPN issue", "top_k": 3},
                )
            )

        retrieve.assert_called_once_with("VPN issue", 3)
        self.assertEqual(self._structured_result(result), expected)

    def test_retrieval_failure_is_distinct_from_empty_results(self) -> None:
        failure = {
            "query": "VPN",
            "results": [],
            "error": "The knowledge base is missing.",
        }
        empty = {
            "query": "unrelated topic",
            "results": [],
            "error": None,
        }
        with patch.object(
            mcp_server,
            "existing_retrieve_knowledge",
            side_effect=[failure, empty],
        ):
            failure_result = asyncio.run(
                mcp_server.mcp.call_tool(
                    "retrieve_knowledge",
                    {"query": "VPN", "top_k": 3},
                )
            )
            empty_result = asyncio.run(
                mcp_server.mcp.call_tool(
                    "retrieve_knowledge",
                    {"query": "unrelated topic", "top_k": 3},
                )
            )

        self.assertEqual(
            self._structured_result(failure_result)["retrieval_status"],
            "failure",
        )
        self.assertEqual(
            self._structured_result(empty_result)["retrieval_status"],
            "empty",
        )

    def test_concurrent_retrievals_are_scoped_to_one_request(self) -> None:
        tool = AsyncMock()
        tool.name = "retrieve_knowledge"
        tool.run_async.return_value = {"structuredContent": {"results": ["KB-009"]}}

        async def verify():
            with mcp_request():
                first, second = await asyncio.gather(
                    run_workflow_tool(tool, {"query": "VPN"}, None),
                    run_workflow_tool(tool, {"top_k": 3, "query": "VPN"}, None),
                )
                self.assertEqual(first, second)
                self.assertEqual(first["results"], ["KB-009"])
                self.assertEqual(tool.run_async.await_count, 1)
                await run_workflow_tool(tool, {"query": "VPN", "top_k": 2}, None)
            with mcp_request():
                await run_workflow_tool(tool, {"query": "VPN"}, None)
            self.assertEqual(tool.run_async.await_count, 3)

        asyncio.run(verify())

    def test_server_invokes_existing_simulated_diagnostic_logic(self) -> None:
        result = asyncio.run(
            mcp_server.mcp.call_tool("check_vpn_status", {})
        )

        structured = self._structured_result(result)
        self.assertTrue(structured["simulated"])
        self.assertEqual(structured["status"], "not_checked")

    def test_invalid_mcp_input_returns_structured_failure(self) -> None:
        result = asyncio.run(
            mcp_server.mcp.call_tool(
                "check_service_status",
                {"service_name": ""},
            )
        )

        structured = self._structured_result(result)
        self.assertFalse(structured["ok"])
        self.assertIn("service_name", structured["error"])

    def test_toolset_cleanup_is_safe_and_idempotent(self) -> None:
        toolset = create_mcp_toolset()

        asyncio.run(toolset.close())
        asyncio.run(toolset.close())

    def test_cold_discovery_reuses_and_closes_one_real_subprocess(self) -> None:
        children = []
        spawn = stdio._create_platform_compatible_process

        async def track_process(*args, **kwargs):
            process = await spawn(*args, **kwargs)
            children.append(process)
            return process

        async def verify():
            toolset = create_mcp_toolset()
            with patch.object(stdio, "_create_platform_compatible_process", track_process):
                async with mcp_connection(toolset):
                    names = {tool.name for tool in await toolset.get_tools()}
                    self.assertEqual(names, set(READ_ONLY_MCP_TOOLS))
                    for _ in range(2):
                        result = await call_mcp_tool("check_vpn_status", {})
                        self.assertTrue(result["simulated"])
                        self.assertEqual(result["status"], "not_checked")
                    self.assertEqual(len(children), 1)
                    self.assertIsNone(children[0].returncode)
                self.assertIsNotNone(children[0].returncode)

        asyncio.run(verify())

    def test_real_stdio_client_invokes_ticket_read_and_handles_failure(self) -> None:
        async def verify() -> tuple[dict, dict]:
            listed = await call_mcp_tool("list_tickets", {"limit": 5})
            missing = await call_mcp_tool(
                "get_ticket_status",
                {"ticket_id": "TKT-NOT-A-VALID-ID"},
            )
            return listed, missing

        listed, missing = asyncio.run(verify())

        self.assertTrue(listed["ok"])
        self.assertIsInstance(listed["tickets"], list)
        self.assertFalse(missing["ok"])
        self.assertIn("ticket_id", missing["error"].lower())

    def test_real_stdio_client_invokes_rag_read_tool_offline(self) -> None:
        async def verify() -> dict:
            return await call_mcp_tool(
                "retrieve_knowledge",
                {"query": "", "top_k": 3},
            )

        result = asyncio.run(verify())

        self.assertIsInstance(result, dict)
        self.assertEqual(result["results"], [])
        self.assertIn("non-empty", result["error"])

    def test_mcp_startup_failure_returns_structured_error(self) -> None:
        with patch(
            "mcp_integration.McpToolset.get_tools",
            side_effect=OSError("startup failure"),
        ) as start:
            result = asyncio.run(
                call_mcp_tool("check_vpn_status", {})
            )

        self.assertFalse(result["ok"])
        self.assertIn("check_vpn_status", result["error"])
        self.assertEqual(start.await_count, 2)

    def test_cold_retrieval_has_a_longer_bounded_timeout(self) -> None:
        toolset = create_mcp_toolset()
        self.assertEqual(toolset.connection_params.timeout, RETRIEVAL_TIMEOUT_SECONDS)
        self.assertEqual(RETRIEVAL_TIMEOUT_SECONDS, 120.0)
        self.assertEqual(MCP_TIMEOUT_SECONDS, 60.0)

    def test_slow_tool_times_out_without_duplicate_execution(self) -> None:
        tool = AsyncMock()
        tool.name = "retrieve_knowledge"

        async def slow(**kwargs):
            await asyncio.sleep(5)

        tool.run_async.side_effect = slow
        with patch("mcp_integration.RETRIEVAL_TIMEOUT_SECONDS", 0.01):
            result = asyncio.run(run_workflow_tool(tool, {"query": "VPN"}, None))
        self.assertEqual(result["status"], "timeout")
        tool.run_async.assert_awaited_once()

    def test_mcp_is_prewarmed_before_parallel_execution(self) -> None:
        async def verify() -> tuple[bool, int]:
            toolset = create_mcp_toolset()
            with patch.object(
                toolset,
                "get_tools",
                side_effect=AsyncMock(return_value=[object(), object()]),
            ) as get_tools:
                ready = await initialize_mcp_connections(toolset)
                await toolset.close()
            return ready, get_tools.await_count

        ready, calls = asyncio.run(verify())
        self.assertTrue(ready)
        self.assertEqual(calls, 1)

    def test_concurrent_read_only_calls_finish_offline(self) -> None:
        async def verify() -> list[dict]:
            async with mcp_connection(create_mcp_toolset()):
                return await asyncio.gather(
                    call_mcp_tool("check_vpn_status", {}),
                    call_mcp_tool("check_vpn_status", {}),
                    call_mcp_tool("list_tickets", {"limit": 2}),
                )

        results = asyncio.run(verify())

        self.assertTrue(results[0]["simulated"])
        self.assertTrue(results[1]["simulated"])
        self.assertTrue(results[2]["ok"])

    def test_timeout_retry_is_bounded_and_reconnects(self) -> None:
        with patch(
            "mcp_integration.McpToolset.get_tools",
            side_effect=TimeoutError("startup failure"),
        ) as start:
            result = asyncio.run(
                call_mcp_tool("check_vpn_status", {})
            )

        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(start.call_count, 2)


if __name__ == "__main__":
    unittest.main()
