# AgentDesk AI — Phase 3: Agentic RAG Workflow

[![CI](https://github.com/snaveenselvaraj10/AgentDesk-AI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/snaveenselvaraj10/AgentDesk-AI/actions/workflows/ci.yml)

A terminal-based IT support assistant using Google ADK workflow agents and
cloud Gemini inference, grounded in a persistent local knowledge base.
Retrieval and embeddings run locally on CPU; no local language model, Ollama,
or connection to real enterprise systems is used.

## Architecture

```text
First-time/manual ingestion:
data/it_support_kb.txt
    -> LangChain TextLoader and RecursiveCharacterTextSplitter
    -> all-MiniLM-L6-v2 embeddings (CPU)
    -> native ChromaDB PersistentClient (cosine distance, chroma_db/)

Chat:
Terminal -> ADK Runner -> SequentialAgent
                            -> Coordinator
                            -> ParallelAgent: Knowledge + Diagnostic
                            -> LoopAgent (max 2): Resolution + Validation
                            -> validated response -> terminal

Knowledge -> retrieve_knowledge function tool
          -> local ChromaDB + cached CPU embeddings
All LlmAgents -> Gemini Developer API
```

Ingestion is run explicitly, not on application startup. `InMemorySessionService`
preserves chat history within a conversation; each request clears the prior
workflow output keys without replacing the session. `reset` starts a fresh
session and `exit` quits. Retrieval does not call Gemini. A final response is
shown only when the Validation agent approves a non-empty proposal; otherwise
the assistant reports that it could not validate the proposed steps and
recommends contacting the IT help desk.

## Phase 3 workflow

Five specialized LlmAgents share the current request and workflow results using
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
ticket, account, device, or network operation is performed.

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

Example questions:

- “My VPN connects but I cannot open an internal resource.” — likely article
  `KB-009`.
- “I received an MFA approval request I did not start.” — likely article
  `KB-039`.
- “GitHub says I do not have access to a repository.” — likely article
  `KB-047`.
- “Outlook messages are stuck in the Outbox.” — likely article `KB-028`.

The agent should use the retrieval tool and cite relevant KB IDs. Similarity
search is not a guarantee of relevance; if no relevant article is found, the
agent should say so and clearly label any general troubleshooting advice.

## Validation

Run tests and basic checks from the project root:

```powershell
python -m unittest discover -s tests -v
python -m py_compile agent.py main.py rag.py ingest.py agents\__init__.py agents\workflow.py tests\test_rag.py tests\test_workflow.py
python -m pip check
```

Local tests use temporary Chroma databases, mocked embeddings, and scripted
ADK model responses. They do not call Gemini or download the embedding model.
Workflow tests verify Knowledge and Diagnostic overlap, shared state,
per-request state clearing, validation outcomes, early exit, and the two-pass
limit.

**Local model smoke check:** Ingestion stored all 50 articles as 50 chunks.
An actual local query for an unexpected MFA approval returned `KB-039` as its
top result. A second ingestion reported 50 unchanged chunks and embedded zero
documents. These checks used the CPU embedding model and did not call Gemini.

## Limitations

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
- Retrieval quality depends on the query and small example corpus. Model-based
  validation is a best-effort check, not a substitute for human IT review.
- Each request may use multiple Gemini calls: one classification, parallel
  knowledge and diagnostic runs, then up to two resolution/validation passes.
- Gemini chat still requires a valid API key, network access, and available
  model quota. Retrieval alone makes no Gemini request.

## Project files

- `agent.py`: exports the configured root workflow and project path.
- `agents/workflow.py`: five specialized LlmAgents, native ADK workflow
  composition, state handling, validation, and final-response gating.
- `main.py`: terminal chat, session persistence, actual event traces, reset/
  exit, and API error handling.
- `ingest.py`: TextLoader parsing, article-aware chunking, and idempotent native
  Chroma ingestion.
- `rag.py`: cached CPU embedding model and local Chroma similarity retrieval.
- `data/it_support_kb.txt`: the fictional IT support articles.
- `tests/test_rag.py`: local tests for ingestion and retrieval behavior.
- `tests/test_workflow.py`: mocked workflow structure, state reset, approval,
  escalation, and final-response tests.
- `requirements.txt`: Phase 1 dependencies, Phase 2 RAG dependencies, and
  compatible telemetry pins.
