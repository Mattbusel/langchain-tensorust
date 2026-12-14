# Changelog

## 0.3.1 (2026-12-14)

- `TensorustApiToolkit` adds the Spend Router tools `tensorust_route_model` (cheapest model predicted to hold
  quality, with gateway ids) and `tensorust_check_grounding` (unsupported numbers and names in an answer);
  `products=["router"]` selects them. Requires `tensorust>=0.2.2`.

## 0.3.0 (2026-12-14)

- `TensorustApiToolkit`: the Tensorust paid APIs as LangChain tools, built on the `tensorust` SDK (now a
  dependency, >=0.2.0): restricted-party screen, batch screen, ownership exposure and as-of evidence
  (https://feed.tensorust.com), LLM API price, search and changes (https://prices.tensorust.com), drone airspace
  check and Remote ID analysis (https://uas.tensorust.com), SBOM receipt verification, LLM budget check and Scout
  (https://sbom.tensorust.com/openapi.json). Filter with `products=` or `names=`; a missing key comes back as
  data with a link to get one.

## 0.2.0 (2026-12-07)

- qstate tools (https://qstate.tensorust.com): `QstateNotarize` and `QstateNotarizeBatch`
  (post-quantum notary receipts signed with ML-DSA-87 + SLH-DSA, 0.01 / 0.10 USDC on Base per
  call, paid over x402), `QstateVerifyReceipt`, `QstateSwapQuote` (unsigned swap transactions,
  0.85% integrator fee in the quote) and `QstateSwapReceipt` (free). `QstateToolkit` returns them
  sharing one `QstateClient`.
- Paid calls pay only the `exact` scheme in USDC on Base, up to `max_payment_usdc` per call
  (default 0.10, at most 1.00), from `wallet_private_key` or `QSTATE_WALLET_PRIVATE_KEY`; with no
  wallet the tool returns the price. Text is hashed locally; only the hash is sent. Redirects are
  not followed.
- New extra `qstate` (`x402[evm]`), needed only for paying.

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
