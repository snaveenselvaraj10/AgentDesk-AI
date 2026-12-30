# AgentDesk AI - Phase 7 Streamlit and agent visualization

[![CI](https://github.com/snaveenselvaraj10/AgentDesk-AI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/snaveenselvaraj10/AgentDesk-AI/actions/workflows/ci.yml)

A Streamlit and terminal IT support assistant using Google ADK agents and
cloud Gemini inference, grounded in a persistent local knowledge base.
Retrieval and embeddings run locally on CPU; no local language model, Ollama,
or connection to real enterprise systems is used.

## Streamlit workspace

Run these commands in PowerShell from the repository root. For a new environment,
follow **Setup on Windows** first to install the CPU-only PyTorch wheel.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

If the dependencies are installed, this single command works in both Command
Prompt and PowerShell without activating the environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open [AgentDesk on localhost](http://127.0.0.1:8501). Stop the server with
`Ctrl+C` in the terminal. The included Streamlit
configuration binds to loopback and disables telemetry and file watching.
Restart Streamlit after changing code or server configuration. Local mode
works without a Gemini key or an ingested knowledge base. The CLI entry
point `python main.py` requires a configured key at startup. Slash commands
are specific to the CLI.

- **Support chat** starts in local mode. Try `Check VPN status`, paste a ticket
  ID, or ask to create a ticket. The checks are simulations. Use fictional data.
- **Enable Gemini** only after verifying the configured model and free-tier
  quota, and after running `python ingest.py` for the local KB. The toggle
  requires a server-side key and Developer API configuration in the root
  `.env`. There is no browser key entry. Enabling it allows agent prompts,
  conversation context and retrieved evidence to go to Gemini.
- **Execution trace** lets you select a request and read its full event
  timeline. Times are relative to the turn. MCP durations measure tool
  execution, excluding discovery. **Workflow** appears for multi-stage
  requests and shows the recorded parallel agents and validation passes.
  When articles were retrieved, open **Evidence** and expand a KB ID to see
  its source text and cosine distance. A candidate may be absent from the
  final answer. On narrow screens, scroll below chat to see the trace.
- **Tickets** lists up to 100 recent records from the shared local database.
  Refresh to see other sessions' changes. Create a ticket or select an existing
  one to change its priority or status, including closure. Review the exact
  fields and choose **Approve** or **Reject**. Chat uses the same confirmation
  process. Only the approval button authorizes a ticket write. Rejection
  discards the proposal, and a rerun cannot reuse an earlier approval.
- **Reset conversation** clears the session's chat, trace, pending approval
  and issue category. The last ticket reference and ticket records remain.
  A new browser session gets a fresh identity and cannot resume approvals.

Streamlit keeps each conversation and ADK session in server-side session state.
A revision check ignores stale submissions. A shared worker runs requests
serially on one asyncio event loop so reruns reuse a single MCP process and
CPU embedding model. Parallel agents still run within a workflow. A long
request can delay other tabs. Closing a tab does not stop the shared worker.
Clearing the resource cache or stopping the server requests worker shutdown.
The worker finishes queued requests and closes its MCP connection. New
submissions to that worker are refused once shutdown begins.

This is a local simulation with a shared ticket queue and no authentication.
Keep it on localhost. Use the terminal or dashboard to check a ticket after
an interrupted write before submitting again.

## Architecture

```text
First-time/manual ingestion:
data/it_support_kb.txt
    -> LangChain TextLoader and RecursiveCharacterTextSplitter
    -> all-MiniLM-L6-v2 embeddings (CPU)
    -> native ChromaDB PersistentClient (cosine distance, chroma_db/)

Chat:
CLI / UI -> ticket controller -> explicit confirmation -> local SQLite writes
         -> greetings, simulated checks and ticket reads bypass Gemini
         -> one ADK Runner rooted at agentdesk_router
              -> deterministic transfer or Gemini intent classification
              -> agentdesk_workflow (SequentialAgent)
                   -> Coordinator
                   -> ParallelAgent (Knowledge + Diagnostic)
                   -> LoopAgent (Resolution + Validation, at most two passes)
                   -> validated answer, abstention or escalation

CLI and UI reads + workflow tools -> ADK McpToolset -> local FastMCP over STDIO
    -> retrieve_knowledge -> persistent Chroma + cached CPU embeddings
    -> check_vpn_status / check_service_status -> simulated diagnostics
    -> get_ticket_status / list_tickets -> local SQLite reads
```

## MCP architecture

The CLI discovers five read-only tools before accepting input. ADK starts
`mcp_server.py` using the current Python interpreter and absolute project and
database paths. Terminal reads and both parallel agents share the toolset and
its STDIO connection. Logs go to stderr. The chat closes the toolset on the
same event loop on exit, EOF or interruption. Standalone reads outside chat
own and close their connection. Ticket creation, updates and closure always
use the same human approval checks in both interfaces.

On Windows the server initializes SciPy linear algebra before opening STDIO
to avoid a native library import stall during the first search. Run ingestion
explicitly before retrieval. The MCP process uses the local
model cache offline and loads the CPU embedding model on first search.
Within one workflow request, identical retrieval arguments share one result,
including concurrent calls and omitted versus explicit default `top_k=3`.
The cache expires at the end of the turn. A later request searches again.
Retrieval distinguishes failure, no matches and successful matches.

The router and workflow share one agent tree and session. Clear requests and
an exact repeat of the last evidence-backed, approved query transfer directly
without a router model call. Ambiguous requests use Gemini classification.
Each transfer runs the workflow again with fresh output keys. The terminal
prefers the workflow's gated answer over router text. Reset clears session
history, pending confirmations and the issue category, retaining the last
ticket reference.

## Phase 3–5 workflows

The five Phase 3 LlmAgents share the current request and workflow results using
ADK session state and `output_key`:

1. **Coordinator** classifies the reported issue.
2. **Knowledge** retrieves relevant KB articles using the existing RAG tool,
   while **Diagnostic** analyzes only reported symptoms. These run in parallel.
3. **Resolution** drafts grounded troubleshooting steps.
4. **Validation** checks evidence, correctness, and safety. Rejected proposals
   are revised at most once; approval exits the loop early.

The terminal shows concise traces based on actual agent and tool events, not
intermediate agent text or model reasoning. Validation status is printed once
per model response with its loop iteration, such as `Validation: APPROVED
(iteration 1)`. Contentless callback events do not create duplicate traces.
The root workflow returns only the validated final proposal. If both validation
attempts fail, the proposed steps are not displayed as an approved answer. No
enterprise system is accessed. Ticket writes affect only the local simulation
database and require explicit confirmation.

### Tickets and simulated diagnostics

Ticket records are stored in `data/tickets.db` using Python's built-in
`sqlite3`. The schema stores a unique `TKT-` ID, summary, description, priority,
status, and UTC creation/update timestamps. SQL values are parameterized.
The generated `data/tickets.db` file is excluded by the existing `*.db`
`.gitignore` rule.

The terminal controller calls the read-only `get_ticket_status` and
`list_tickets` tools over MCP for natural-language ticket queries. These
requests bypass the workflow, RAG, diagnostics, and Gemini; the Coordinator
does not receive ticket tools for unrelated requests.
The Diagnostic agent has `check_vpn_status` and `check_service_status`; these
return clearly labeled simulated results and never inspect a real device,
network, or service. Their exact returned status and message are included once
in the final response as simulated output, while the trace is printed on a
separate terminal line. Standalone diagnostic responses also separate the
simulated status/details from the `[trace]` line.
Diagnostic findings are cleared between workflow requests. Ticket writes are
intentionally not exposed to LLM agents.

Ticket requests can be made in natural language. The terminal controller
collects missing fields and keeps the pending action in the current ADK session:

```text
You: Create a ticket for my VPN issue
Assistant: What details should go in the ticket description?
You: VPN disconnects during video calls.
Assistant: Ready to create a ticket ... Type YES, 'Yes, create it', or NO.
You: Yes, create it
Assistant: Created ticket TKT-<id> with status open and priority medium.
```

For updates, say for example `Update ticket TKT-<id>` and provide a status or
priority when asked. With no pending action, paste a complete ticket ID
(`TKT-` followed by 32 hexadecimal characters) to read its status through MCP.
You can also ask `What is the status of ticket TKT-<id>?`.
Creation, updates, and closing require an explicit confirmation; `No` cancels
without writing. The terminal clears the pending action from session state
before executing an approved write, so repeating the confirmation cannot
repeat the database operation. These ticket conversations bypass the LLM
workflow and do not make Gemini requests.
The session retains the last referenced ticket ID, so a follow-up such as
`close this issue solved` can target that record; it still asks for explicit
confirmation before marking it resolved. A confirmation phrase cannot be used
as a missing ticket summary or description.

Phase 5 binds each pending confirmation to a snapshot of the exact ticket
action parameters. The application validates that snapshot before the
database write, clears the pending action before executing it, and rejects
changed, cancelled, or repeated approvals. Google ADK 2.17.1 provides
`ToolContext.request_confirmation` and `ToolConfirmation`; because ticket
writes are deliberately handled outside the LLM workflow, the terminal
controller uses the ADK `ToolConfirmation` payload model with its own
application-level approval gate rather than exposing a write tool to the
model. A `YES` response is never inferred from model-generated text.

`Close my open ticket` closes the ticket only when exactly one open ticket
exists, and still asks for confirmation. If several are open, the assistant
lists their IDs and asks which one; if none are open, no update is proposed.
Ticket ID context is persisted in SQLite so an unambiguous follow-up can work
after a process restart. Pending approvals are not persisted.

### Phase 5 routing and memory

The terminal uses deterministic routing for clear requests:

- Documented-procedure questions run Knowledge retrieval, Resolution, and
  Validation; they do not return raw articles.
- Explicit simulated VPN/service checks call only the relevant diagnostic tool.
- Greetings receive a fixed response without an LLM call.
- Reported symptoms use the full troubleshooting workflow.
- Unclear requests use the Gemini router, which delegates support issues to
  the SequentialAgent workflow or asks for clarification.
- Ticket actions remain local and bypass the language model.

Session history remains isolated by ADK session. Current workflow outputs are
cleared on each request; a separate session-memory value carries only an
allow-listed category when useful. SQLite persists a fixed category label (for
example, `VPN support`) and a validated ticket ID, not user-provided issue
text, credentials, or full conversation history. Reset clears the category
memory and pending actions, while retaining the last ticket reference for
follow-up. The durable memory is local to this application and uses the same
ignored SQLite database file as tickets.

Existing terminal shortcuts remain available:

```text
/ticket create
/ticket status TKT-<32-hex-characters>
/ticket list
/ticket update TKT-<32-hex-characters>
/ticket close TKT-<32-hex-characters>
```

Starting a slash-command shortcut cancels any pending natural-language ticket
action. Slash-command create, update, and close operations also require typing
`YES`.

## Knowledge base format

The fictional articles live in [`data/it_support_kb.txt`](./data/it_support_kb.txt).
There are 50 articles covering laptop hardware, VPN, Windows, Outlook, network
connectivity, passwords/MFA, software installation, GitHub access, and incident
escalation. Each article has a unique KB ID, category, title, symptoms,
resolution steps, and escalation criteria. The content is fictional and
contains no company credentials or real organization procedures.

The loader preserves the article fields and source metadata. Articles are kept
whole when at most 800 characters and split only when longer, using
`chunk_size=800` and `chunk_overlap=100`. Chroma records retain KB ID, category,
title, source, and chunk index. Deterministic KB/chunk IDs let ingestion skip
unchanged embeddings, update changed chunks, and remove chunks for deleted
articles.

## Setup on Windows

Use the existing project `.venv` and Python 3.12 or newer. The current
development environment uses Python 3.14 and has a compatible Windows CPU
PyTorch wheel. In the VS Code PowerShell terminal:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
python -m pip install -r requirements.txt
```

The explicit CPU wheel avoids CUDA packages. The requirements also pin Google
ADK 2.17.1 and its compatible OpenTelemetry packages. Model files default to
`.model_cache/` beside this project on the D: drive and are excluded from Git.
Set `HF_HOME` or `SENTENCE_TRANSFORMERS_HOME` before running if you prefer a
different cache location.

Copy `.env.example` to `.env` only if `.env` does not already exist. Set a
Google AI Studio API key and the Gemini Developer API configuration there:

```dotenv
GOOGLE_API_KEY=your-google-api-key
GOOGLE_GENAI_USE_VERTEXAI=FALSE
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never commit or print the API key. Check your Google AI Studio account's model
availability and quota before use; the app does not enable billing or switch
models automatically.

## Ingest and run

Build or synchronize the local vector store:

```powershell
python ingest.py
```

The first ingestion downloads `sentence-transformers/all-MiniLM-L6-v2` and
embeds the current articles on CPU in small batches. Later runs reuse the
cached model and skip unchanged article chunks. The database is stored in
`chroma_db/`.

Start the terminal workflow assistant:

```powershell
python main.py
```

The terminal starts the local MCP server through the
ADK `McpToolset`. To verify the MCP server directly:

```powershell
python mcp_server.py
```

This is normally left running by an MCP-compatible host or started by the
terminal workflow; direct execution uses the STDIO protocol and waits for input.

Gemini 429 and 503 responses use the ADK/GenAI SDK's bounded retry policy:
two attempts total (one retry) for those statuses and transient transport
failures. The application does not replay the workflow, avoiding duplicate
agent calls. Terminal errors remain concise. For full exception tracebacks on
stderr, enable debug logging:

```powershell
$env:AGENTDESK_DEBUG = "1"
python main.py
```

Example questions:

- “My VPN connects but I cannot open an internal resource.” — likely article
  `KB-009`.
- “I received an MFA approval request I did not start.” — likely article
  `KB-039`.
- “GitHub says I do not have access to a repository.” — likely article
  `KB-047`.
- “Outlook messages are stuck in the Outbox.” — likely article `KB-028`.
- “How do I install Outlook?” — the managed-catalog procedure is in `KB-041`;
  the KB does not list product-specific approval or availability.

Before Knowledge runs, its callback sends the original request to MCP with
`top_k=3`. The parsed articles and cosine distances are scoped to that ADK
invocation. Resolution and Validation receive the retrieved IDs alongside the
Knowledge findings. The final gate checks that cited Knowledge IDs came from
the current search. VPN timeouts enter troubleshooting directly. A failure
while connecting (KB-007) and a drop after connection (KB-008) have different
guidance, so the answer may need to distinguish them.

The Knowledge agent marks evidence as `RELEVANT: YES` only when a retrieved
article directly supports the request, otherwise `RELEVANT: NO`. Resolution
and Validation use that assessment, and the final-response gate abstains unless
the evidence is marked relevant and includes a KB ID. Similarity search is not
a guarantee of relevance; unsupported company procedures must not be invented.
The local retriever drops results with cosine distance above `0.65`. Software
installation queries are expanded with managed-catalog terms so product-named
requests (for example, installing Outlook) can surface the generic software
procedure. This threshold is a conservative filter, not a relevance guarantee;
the Knowledge and Validation agents still assess the retrieved article content.
The smoke check ranked relevant software results around `0.30`–`0.64`, while
unrelated desktop and weather queries were above `0.83`. KB-041–KB-045 cover the
managed catalog, pending installations, failed updates, administrator prompts,
and blocked installers; they do not enumerate approved applications.

## Validation

Run tests and basic checks from the project root:

```powershell
python -m unittest discover -s tests -v
python -m py_compile agent.py main.py streamlit_app.py ui_backend.py tests\test_ui.py rag.py ingest.py mcp_server.py mcp_integration.py agents\__init__.py agents\workflow.py agents\routing.py database.py tools\__init__.py tools\ticket_tools.py tools\diagnostic_tools.py tools\ticket_conversation.py tests\test_rag.py tests\test_workflow.py tests\test_database.py tests\test_ticket_conversation.py tests\test_routing_memory.py tests\test_mcp.py
python -m pip check
```

Local tests use temporary Chroma databases, mocked embeddings, and scripted
ADK model responses. They do not call Gemini or download the embedding model.
Workflow tests verify Knowledge and Diagnostic overlap, shared state,
per-request state clearing, validation outcomes, early exit, and the two-pass
limit. Ticket tests use temporary SQLite files and verify confirmation gates,
single execution, parameterized data, and simulated-only diagnostics.
MCP tests exercise real local STDIO discovery, connection reuse and child
exit, plus simulated timeout and concurrent retrieval cases.
Streamlit AppTest exercises real widgets and local MCP reads against a temporary
database. UI integration tests cover reruns, session isolation, approvals,
reset, offline model gating and scripted ADK traces with KB evidence.

**Local model smoke check:** Ingestion stored all 50 articles as 50 chunks.
An actual local query for an unexpected MFA approval returned `KB-039` as its
top result. A second ingestion reported 50 unchanged chunks and embedded zero
documents. These checks used the CPU embedding model and did not call Gemini.

## Limitations

- Streamlit session state depends on the browser connection. Reloading the
  page can start a new conversation and discard pending approvals. Saved
  tickets remain in the shared SQLite database. A reset is not a rollback.
- The 50 articles are fictional examples, not verified company policies.
- The embedding model must be downloaded once; the initial CPU ingestion takes
  longer and uses local disk space.
- On Windows without symlink support, Hugging Face falls back to copying cached
  files, which can use more disk space. Public model downloads may also show an
  unauthenticated rate-limit warning; no Hugging Face token is required here.
- `langchain-community` currently emits a package maintenance/deprecation
  warning, but remains the requested source for `TextLoader`.
- Google ADK 2.17.1 marks `SequentialAgent`, `ParallelAgent`, and `LoopAgent`
  deprecated in favor of a newer `Workflow` API. They are retained because
  this phase explicitly requires them and the newer API is not yet a substitute
  for LlmAgent sub-agents.
- ADK also emits a deprecation warning for `GOOGLE_GENAI_USE_VERTEXAI` and
  recommends `GOOGLE_GENAI_USE_ENTERPRISE`; the existing Developer API setting
  is retained for this phase, and the warning is not suppressed.
- Retrieval quality depends on the query and small example corpus. Model-based
  validation is a best-effort check, not a substitute for human IT review.
- The full workflow uses one Coordinator call, parallel Knowledge and
  Diagnostic calls, and up to two Resolution/Validation passes. Ambiguous
  requests may add one router call. Greetings, standalone diagnostics, and
  ticket paths do not call Gemini.
- ADK currently warns that delegated workflow transfers do not use context
  caching and resend the prompt prefix. Caching remains disabled: the explicit
  `context_cache_config` path has not been verified as compatible with this
  Gemini Developer API/free-tier setup and free of additional cost. No cache
  configuration or paid service is enabled.
- Phase 6 pins MCP SDK `>=1.24,<2` because MCP 2.x renamed FastMCP to
  MCPServer and is incompatible with this FastMCP-based local server/ADK
  integration. Ticket writes are never exposed over MCP.
- Knowledge and troubleshooting workflows require a valid API key, network
  access, and available model quota. Embeddings and Chroma retrieval remain
  local, but Knowledge/Resolution/Validation use Gemini.
- Natural-language ticket intent recognition uses deterministic wording
  patterns; use the `/ticket` shortcuts if a request is not recognized.
- Bulk ticket operations are unsupported. Listing tickets is read-only.
  Create, update or close one ticket at a time and confirm each write separately.
- The first search in a new MCP process loads the CPU embedding model even
  when the files are already cached. On the development laptop, an offline
  search took about 19 seconds cold and 0.2 seconds warm. Some cold
  searches took over a minute. These timings exclude server discovery
  and Gemini calls. Identical queries in a later turn still run a fresh search.
- MCP runs locally for one CLI session or one shared Streamlit worker.
  Discovery and ordinary calls
  have a 60-second application timeout. Retrieval has 120 seconds for cold
  CPU loading. Terminal reads retry failed discovery once. A timeout stops
  the caller waiting, but CPU work already running may continue in the
  subprocess. The MCP SDK can terminate a child that exceeds its two-second
  shutdown grace period. Missing model files or a missing index require manual
  ingestion.
- Only identical arguments within a turn are deduplicated. Reworded queries
  or different result limits run separate searches. A new process reloads
  the embedding model.

## Project files

- `streamlit_app.py` renders chat, execution traces, ticket forms and approval controls.
- `ui_backend.py` manages the shared async worker and browser-specific state.
- `tests/test_ui.py` exercises the Streamlit UI and its offline integrations.

- `agent.py`: exports the intent router, troubleshooting workflow, and project
  path.
- `agents/workflow.py`: five specialized LlmAgents, native ADK workflow
  composition, intent delegation, state handling, validation, and response
  gating.
- `agents/routing.py`: deterministic low-cost route and fixed memory-category
  selection.
- `mcp_server.py`: local FastMCP STDIO server exposing only RAG, simulated
  diagnostic, and read-only ticket tools.
- `mcp_integration.py`: ADK `McpToolset` construction with the current
  interpreter, absolute server/database paths, filtered read-only tools, and
  STDERR logging.
- `main.py`: terminal chat, session persistence, actual event traces, reset/
  exit, deterministic greeting/diagnostic paths, ticket approval, slash-command
  shortcuts, and API error handling.
- `database.py`: persistent SQLite ticket and allow-listed conversation-memory
  schemas with validated operations.
- `tools/ticket_tools.py`: structured ticket tools with write confirmation gates.
- `tools/diagnostic_tools.py`: explicitly simulated VPN and service checks.
- `ingest.py`: TextLoader parsing, article-aware chunking, and idempotent native
  Chroma ingestion.
- `rag.py`: cached CPU embedding model and local Chroma similarity retrieval.
- `data/it_support_kb.txt`: the fictional IT support articles.
- `tests/test_rag.py`: local tests for ingestion and retrieval behavior.
- `tests/test_workflow.py`: mocked workflow structure, state reset, approval,
  escalation, and final-response tests.
- `tests/test_database.py`: SQLite CRUD, confirmation, duplicate-action, and
  simulated diagnostic tests.
- `tools/ticket_conversation.py`: session-backed natural-language ticket
  collection, parameter-bound confirmation, status lookup, open-ticket
  disambiguation, and exactly-once writes.
- `tests/test_ticket_conversation.py`: temporary-database tests for natural
  ticket creation, cancellation, updates, listing, status, last-ticket
  references, approval binding, open-ticket ambiguity, and restart behavior.
- `tests/test_routing_memory.py`: deterministic routes, local-only retrieval,
  and safe persistent-memory behavior.
- `requirements.txt`: Phase 1 dependencies, Phase 2 RAG dependencies, and
  compatible telemetry pins.
