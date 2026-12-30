# AgentDesk AI v1.0.0

**Draft · Unreleased**

AgentDesk AI demonstrates a service desk workflow from the initial question through evidence review and optional ticket creation. All enterprise knowledge and diagnostics are simulated. Ticket writes affect only the local demonstration database.

## Try the demo

Follow the [Windows setup](README.md#quick-start), then run `python -m streamlit run streamlit_app.py`. No API key is needed for local mode.

1. Ask `Check VPN status` and inspect the simulated MCP result and timing.
2. Review a ticket proposal, reject it and verify that the queue is unchanged. Approve a new proposal and use its ID to check status.
3. With optional Gemini processing configured and the KB ingested, ask `My VPN connection times out`. Compare the retrieved evidence with the validation outcome.

## Verification snapshot

- Windows, Python 3.14.3 and CPU PyTorch 2.16.0. All 97 offline tests passed. Dependency checks and compilation of 23 Python files passed.
- A separate offline smoke test used the cached embedding model and a real local MCP subprocess. The VPN query ranked KB-008 first and `How do I install Outlook?` ranked KB-041 first. Repeated calls reused the current request's results.
- Session isolation, approval replay protection, Streamlit reruns, MCP connection reuse and child-process exit were exercised locally.
- The CI workflow was inspected locally. Hosted CI and live Gemini responses were not tested in this pass.

## Before use

Keep the app on localhost and use fictional ticket data. The queue is shared, lacks authentication and displays up to 100 records. Bulk changes are unsupported. Cold retrieval can delay other sessions. Local mode cannot generate agent resolutions. Optional cloud processing sends context and evidence to Gemini and depends on provider access and quota.

The [README](README.md) covers architecture, configuration and limitations. See the [changelog](CHANGELOG.md) for fixes.
