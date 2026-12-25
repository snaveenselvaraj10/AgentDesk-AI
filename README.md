# AgentDesk AI — Phase 1

A terminal-based IT support assistant built with Google ADK and the Gemini
Developer API. Model inference runs in Google's cloud; no local LLM or
enterprise system integration is used.

## Phase 1 architecture

```text
Terminal input
    -> Google ADK Runner
        -> LlmAgent (IT support instructions)
            -> Gemini Developer API (gemini-3.5-flash-lite)
    -> Terminal response
```

`InMemorySessionService` retains conversation history for the current run.
Typing `reset` replaces the session; typing `exit` quits. The project reads
`GOOGLE_API_KEY`, `GOOGLE_GENAI_USE_VERTEXAI`, and `GEMINI_MODEL` from the
project-root `.env` file using python-dotenv. There are no tools, retrieval,
databases, UI frameworks, or multi-agent workflows in this phase.

## Model and API configuration

The working project configuration is:

```dotenv
GOOGLE_GENAI_USE_VERTEXAI=FALSE
GEMINI_MODEL=gemini-3.5-flash-lite
```

Set `GOOGLE_API_KEY` to a Google AI Studio API key in `.env`; do not commit or
print it. Google lists `gemini-3.5-flash-lite` as a stable model with free-tier
access. Availability and quotas depend on the account.

**Live smoke test:** The project maintainer confirmed that the terminal app
received a successful live Gemini response using the configured model. This
commit-preparation pass did not repeat the API request.

## Setup on Windows

Use Python 3.12 or newer. From the project folder in the VS Code PowerShell
terminal:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env } else { Write-Output ".env exists; leaving it unchanged." }
```

If creating `.env`, add your key and settings:

```dotenv
GOOGLE_API_KEY=your-google-api-key
GOOGLE_GENAI_USE_VERTEXAI=FALSE
GEMINI_MODEL=gemini-3.5-flash-lite
```

The requirements pin Google ADK 2.17.1 and compatible OpenTelemetry packages.
This prevents the telemetry API and semantic-conventions mismatch observed
with newer versions in the development environment.

Start the app:

```powershell
python main.py
```

Ask an IT support question, type `reset` to start a fresh conversation, or
type `exit` to quit. The app reports authentication, quota/rate-limit, and
network failures without displaying the API key. It does not enable billing
or switch models automatically.

## Project files

- `agent.py` defines the `LlmAgent`, model configuration, and IT support safety
  instructions.
- `main.py` creates the in-memory session and ADK `Runner`, runs the terminal
  conversation, and handles reset/exit and common API errors.
- `requirements.txt` lists ADK, dotenv, the directly used HTTP client, and
  compatible telemetry package versions.
- `.env.example` provides safe configuration placeholders.
- `.gitignore` excludes local credentials, virtual environments, caches,
  build outputs, vector-store folders, and local databases.

The assistant provides guidance only. It must not ask for passwords,
one-time codes, or confidential credentials, and it cannot perform actual
enterprise operations.
