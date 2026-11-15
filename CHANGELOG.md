# Changelog

## 0.1.0 (2026-11-15)

First release.

- Seven LangChain tools over the Tensorust Ontology, each with a typed input schema and sync and
  async paths: `TensorustLookupOrganization`, `TensorustWhoOwnsHome`, `TensorustLenderMarks`,
  `TensorustContractorCredit`, `TensorustSanctionsScreen`, `TensorustIDROffer`,
  `TensorustDatasetSearch`.
- `TensorustToolkit` returns them sharing one client; `include=` picks a subset.
  `aget_mcp_tools()` loads every tool on the Tensorust MCP server through
  `langchain-mcp-adapters` (extra `mcp`).
- Keyless by default (free previews). `TENSORUST_API_KEY` sends a bearer token and asks for full
  records. The endpoint must be https (http only for localhost).
- Errors (bad input, 401, 402, 429, tool errors) come back to the agent as text instead of
  raising.
- Passes the LangChain standard tool tests (`langchain-tests`) for every tool.
