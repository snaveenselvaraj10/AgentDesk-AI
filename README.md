# AgentDesk AI

[![CI](https://github.com/snaveenselvaraj10/AgentDesk-AI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/snaveenselvaraj10/AgentDesk-AI/actions/workflows/ci.yml)

[Changelog](CHANGELOG.md) · [v1.0.0 release notes](RELEASE_NOTES.md)

A Python service desk simulator that demonstrates how to combine retrieval, multi-agent troubleshooting and human approval. Try ticket handling and simulated checks locally without an API key. Optional Gemini processing adds evidence-backed troubleshooting.

**All enterprise policies, knowledge articles and diagnostics are fictional.** Ticket changes modify a local SQLite file. No corporate service is contacted or changed. Use fictional examples only. Never enter credentials, one-time codes or confidential data.

![Streamlit dashboard with ticket counts, status bars, priority distribution and ticket editor](docs/screenshots/dashboard.png)

*Browser capture of the running app with 15 sample tickets. The dashboard calculates counts from the latest snapshot of up to 100 shared tickets. Finished includes resolved and closed records.*

## Quick start

Use Python 3.12 or newer and PowerShell from the repository root. The tested environment uses Python 3.14 and CPU-only PyTorch. Reuse the project environment if it exists.

```powershell
if (!(Test-Path .\.venv)) { py -3.14 -m venv .venv }
.\.venv\Scripts\Activate.ps1
python -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run streamlit_app.py
```

Open [localhost:8501](http://127.0.0.1:8501). Stop with `Ctrl+C`. File watching is disabled, so restart after code or configuration changes. Without activation, launch with `.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py`.

### Two-minute local demo

1. In **Support chat**, leave **Enable Gemini** off. Ask `Check VPN status`. Inspect the simulated result and elapsed MCP time in **Execution trace**.
2. Choose **Create a ticket** and supply a fictional summary and description. Review the proposed fields. **Reject** discards them. Repeat and select **Approve** to write once.
3. Open **Tickets**, refresh the queue and choose **Update**. Change a priority or status and review the proposed update. Closing a ticket also requires approval.
4. Paste the complete ticket ID into chat to read its status. **Reset conversation** clears chat, traces, the issue category and pending approvals. The last ticket reference and existing tickets remain.

### Optional retrieval and Gemini

Run `python ingest.py` before troubleshooting and whenever [the knowledge base](data/it_support_kb.txt) changes. The first run needs internet access for the CPU embedding model. Later runs reuse unchanged chunks and update or remove changed records. Keep the default `.model_cache/` and `chroma_db/` directories available to MCP.

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Edit the root `.env` privately. Set `GOOGLE_API_KEY`, keep `GOOGLE_GENAI_USE_VERTEXAI=FALSE` and choose `GEMINI_MODEL` only after confirming model availability and free-tier quota for your account. The example value is a placeholder. The app does not verify quota or switch models automatically.

Restart Streamlit and enable Gemini only if you intend to send prompts, session context and retrieved evidence to the provider. The key stays on the server. The CLI requires a configured key at startup.

```powershell
python main.py
```

| Example | What to inspect |
| --- | --- |
| My VPN connection times out | Compare initial connection failure (KB-007) with disconnection after connecting (KB-008). |
| How do I install Outlook? | KB-041 describes the managed catalog. Product availability is unspecified. |
| Outlook messages are stuck in the Outbox | Inspect KB-028 in the evidence panel if retrieved. |
| Show my tickets | Reads the shared simulation queue. |
| Close that ticket | Check the referenced ID before approving. |

CLI shortcuts include `/ticket create`, `/ticket list [limit]`, `/ticket status <ID>`, `/ticket update <ID>` and `/ticket close <ID>`. Replace `<ID>` with `TKT-` followed by 32 hexadecimal characters. Starting a ticket shortcut cancels any pending conversational proposal. Type `YES` to authorize a CLI write. Use `reset` or `exit` to clear the conversation or quit.

## Frequently asked questions

### 1. What real-world business problem does AgentDesk AI solve?

IT teams spend time answering recurring questions while employees wait for help. AgentDesk AI demonstrates how employees can find documented troubleshooting steps, check ticket status and open a support request in one place.

### 2. How does AgentDesk AI handle an employee reporting a VPN or laptop issue?

With Gemini enabled, the app reviews the reported symptoms and searches the fictional knowledge base for a match, such as a VPN that keeps disconnecting or a laptop that won’t power on. It checks the proposed steps against the articles before showing them. Any diagnostics are simulated, and the app cannot inspect the employee’s device.

### 3. Why might an agent’s first proposed solution be rejected, and what happens next?

A review agent can reject a draft if it suggests an undocumented fix or asks for a password. The agent that wrote the draft uses the feedback to revise it once. If the second review fails, the app withholds the advice and directs the employee to the IT help desk.

### 4. Can the AI create, update or close a support ticket without human approval?

No. The user must review and confirm each proposed change before the app saves it to the local database. Approving a troubleshooting answer never authorizes a ticket change.

### 5. How could AgentDesk AI integrate with an existing .NET enterprise system?

The current app stores tickets locally and has no .NET integration. A future version could use an ASP.NET Core API to read ticket status and submit changes after human approval. The API could verify the employee’s identity, enforce permissions and record each change for audit.

## Architecture

```mermaid
flowchart LR
    arch1["Streamlit"] --> arch2["Serialized async worker"]
    arch2 --> arch3["Shared turn handler"]
    arch4["Terminal"] --> arch3
    arch3 --> arch5["Google ADK Runner"]
    arch5 --> arch6["Optional Gemini inference"]
    arch3 --> arch7["Ticket controller"]
    arch7 --> arch8{"Human approval"}
    arch8 -->|"Confirmed"| arch9[("SQLite tickets")]
    arch3 --> arch10[("SQLite category and last ticket ID")]
    arch5 --> arch11["ADK MCP toolset"]
    arch7 -->|"Reads"| arch11
    arch3 -->|"Simulated checks"| arch11
    arch11 -->|"Local STDIO"| arch12["FastMCP"]
    arch12 -->|"Read only"| arch9
    arch12 --> arch13["Simulated diagnostics"]
    arch12 --> arch14["CPU retrieval"]
    arch14 --> arch15[("Chroma")]
    arch16["50 fictional articles"] --> arch17["Manual ingestion"]
    arch17 --> arch15
```

| Component | Responsibility |
| --- | --- |
| `streamlit_app.py`, `ui_backend.py` | Native Streamlit views, session state, submission revisions and worker lifecycle |
| `main.py`, `agent.py` | CLI, shared turns, ADK sessions, event traces and agent exports |
| `agents/routing.py`, `agents/workflow.py` | Deterministic routing, delegation, parallel work and bounded validation |
| `mcp_integration.py`, `mcp_server.py` | Read-only tool discovery, timing, request caching and subprocess cleanup |
| `ingest.py`, `rag.py` | LangChain text loading and splitting, Sentence Transformers embeddings and cosine search |
| `tools/`, `database.py` | Simulations, proposal handling, parameterized ticket operations and minimal memory |

## How a troubleshooting request runs

```mermaid
flowchart TD
    step1["User message"] --> step2{"Route"}
    step2 -->|"Greeting, tickets or explicit check"| step3["Local handler"]
    step2 -->|"Ambiguous"| step4["Gemini intent router"]
    step4 -->|"Unclear"| step5["Ask for clarification"]
    step4 -->|"Delegate"| step6["Coordinator"]
    step2 -->|"Clear issue or verified repeat"| step6
    step6 --> step7["Knowledge and retrieval"]
    step6 --> step8["Diagnostic analysis"]
    step7 --> step9["Resolution"]
    step8 --> step9
    step9 --> step10{"Validation"}
    step10 -->|"Rejected on first pass"| step9
    step10 -->|"Still rejected"| step11["Escalate"]
    step10 -->|"Approved"| step12{"Current relevant citations"}
    step12 -->|"Yes"| step13["Present resolution"]
    step12 -->|"No"| step14["Abstain"]
```

The agent path requires Gemini. The two parallel agents share one request. Validation can end the loop early or request a second draft. A model approval applies only to the proposed answer. **Only the user can authorize a ticket write.**

![Support chat showing a VPN example and parallel agent execution with a rejected validation pass](docs/screenshots/flow.png)

*Browser capture with a scripted offline turn illustrating how a rejected pass appears. During use, the graph reflects observed stages. The timeline measures time from the start of the turn. MCP durations exclude discovery. Expand Evidence to inspect candidate articles, sources and distances.*

### Retrieval and runtime trade-offs

- The loader keeps article metadata and splits long articles at 800 characters with 100 characters of overlap. CPU embeddings use `all-MiniLM-L6-v2` in batches of eight.
- Search defaults to three candidates. Lower cosine distance is closer. Results above 0.65 are excluded. Installation queries add catalog terms. Similarity alone cannot establish policy relevance.
- Knowledge must mark evidence relevant and cite current results. The final draft must cite at least one of those IDs and cannot introduce other KB IDs. A repeat runs fresh retrieval. Identical arguments within one request share a result, including an omitted or explicit default `top_k=3`.
- Five MCP tools cover retrieval, VPN and service simulation, ticket lookup and listing. Ticket writes stay outside MCP. Cold startup includes discovery and the first model load. Discovery and ordinary calls have 60-second application timeouts, retrieval 120 seconds. These are per-operation limits.
- Streamlit serializes requests through one worker to share the subprocess and CPU model on an 8 GB laptop. Long requests can delay other tabs. Closing a tab leaves the shared worker running. Server shutdown or resource-cache cleanup requests its closure.

## Safety and limitations

- Keep the app on loopback. There is no authentication or ticket-level access control. Each browser session has separate conversation state, but the queue is shared. Local SQLite stores ticket fields in plaintext.
- Conversation memory persists only an allow-listed category and the last ticket ID per identity, plus housekeeping metadata. A fresh browser session gets a new identity. Pending approvals are never restored after restart.
- Approval checks reject changed proposals and stale reruns. After an interrupted write, check the ticket list before retrying. Bulk ticket operations are unsupported.
- A matching citation does not prove that every generated step is correct. Review the source. Missing evidence can lead to abstention. Diagnostics cannot determine real service health.
- If search fails, check the model cache and run ingestion again. For CLI diagnostics, `AGENTDESK_DEBUG=1` enables operation and exception-type logging. Keep logs private. Never commit local configuration, databases, caches or credentials.

## Offline verification

Run from the activated environment. The offline setting below applies to the current shell. Use a fresh terminal before a first-time model download.

```powershell
$env:HF_HUB_OFFLINE = "1"
python -m pip check
$files = Get-ChildItem -Path *.py, agents\*.py, tools\*.py, tests\*.py
python -m py_compile $files.FullName
python -m unittest discover -s tests -v
```

Tests use temporary stores, scripted ADK responses, fake embeddings, real local STDIO processes and Streamlit AppTest. They exercise routing, evidence, loop limits, user isolation, approval replay, shutdown and failures without calling Gemini. [GitHub Actions](.github/workflows/ci.yml) runs dependency, syntax and test checks on Ubuntu with Python 3.14 for pushes and pull requests targeting `main`.

## Author and usage rights

**Project author** — Naveen

**© 2026 Naveen. All Rights Reserved.**

The [copyright notice](LICENSE) covers only Naveen’s original, human-authored contributions to the extent protected by copyright and owned by Naveen. Naveen claims no ownership of third-party materials, other contributors’ work, or entirely AI-generated code or content.

Obtain Naveen’s written permission before copying, modifying, redistributing, publishing, sublicensing or commercially exploiting the covered work, unless applicable law, platform terms or separate authorization permit it.

AgentDesk AI uses third-party libraries and a separately downloaded embedding model. Their own licenses continue to apply. See [third-party acknowledgments and license terms](THIRD_PARTY_NOTICES.md).
