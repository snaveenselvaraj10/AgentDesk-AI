# Changelog

## v1.0.0 (unreleased)

First portfolio release candidate. See the [release notes](RELEASE_NOTES.md) for the demo and verification scope.

### Added

- Streamlit chat, ticket dashboard, execution timeline, workflow graph and expandable retrieval evidence alongside the terminal interface.
- Deterministic routing and Google ADK orchestration with parallel knowledge and diagnostic agents and up to two resolution and validation passes.
- Incremental CPU indexing of 50 fictional articles, local Chroma search and read-only FastMCP tools over STDIO.
- Local SQLite tickets, session-scoped proposals, explicit confirmation and minimal conversation memory.

### Fixed

- Repeated supported questions run through the workflow again. Identical retrieval arguments share one execution within a request.
- A standalone ticket ID routes to status. Stale and repeated UI actions cannot authorize a replacement proposal.
- The final answer now abstains when a validated draft omits KB citations or introduces IDs outside the current relevant evidence.

### Security and verification

- The example API key and blank values no longer count as configured credentials.
- Application exception logging retains the operation and exception type and omits raw exception messages and tracebacks.
- Git ignores SQLite journals, shared memory and write-ahead logs alongside local databases.
- Eight additional offline regression tests cover retrieval, MCP parsing, routing, memory, approval replay, dashboard state, credentials and citations.
