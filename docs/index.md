# Tensorust tools for LangChain

`langchain-tensorust` gives LangChain agents ownership, private credit and compliance lookups
built from US public records: SEC subsidiary lists and BDC schedules of investments, state
business registries, county property rolls, FCC licensing, federal awards, OFAC and the CMS
Federal IDR public use file. The data comes from the [Tensorust Ontology](https://tensorust.com).

## Overview

| Class | Package | Serializable | JS support | Version |
|---|---|---|---|---|
| `TensorustToolkit` | `langchain-tensorust` | no | no | 0.2.0 |
| `QstateToolkit` | `langchain-tensorust[qstate]` | no | no | 0.2.0 |

### Tools

| Tool | Remote tool | What it answers |
|---|---|---|
| `TensorustLookupOrganization` | `lookup_organization` | Who owns or controls a company: parent, control group, subsidiaries, homes, FCC licenses, federal awards, and the federal rules that apply to it |
| `TensorustWhoOwnsHome` | `who_owns_home` | Owner of record of a US single-family home and its parent control group (17 large counties) |
| `TensorustLenderMarks` | `lender_marks` | What each BDC lender marks a private company's first-lien loan at in its latest 10-Q, and the spread between lenders |
| `TensorustContractorCredit` | `contractor_credit` | Credit health of a federal contractor: obligations by agency, lender marks and their trend, headcount |
| `TensorustSanctionsScreen` | `query_ontology` + `exposure_screen_purchases` | OFAC match plus DoD 1260H, Section 889, FCC Covered List, UFLPA and BIOSECURE screen, with the rule and citation |
| `TensorustIDROffer` | `idr_offer` | No Surprises Act arbitration outcomes for a CPT/HCPCS code, payer and state |
| `TensorustDatasetSearch` | `list_datasets` | Search 145 entity-level datasets (money owed, at risk, unclaimed, about to expire) |

Every tool has a typed input schema and both sync (`invoke`) and async (`ainvoke`) paths.

## Setup

```bash
pip install -U langchain-tensorust
# every tool on the Tensorust MCP server, through langchain-mcp-adapters:
pip install -U "langchain-tensorust[mcp]"
```

### Credentials

None needed to start. Without a key every tool returns a free preview (counts, the top
matches, the headline numbers). With a Tensorust key the tools ask for the full record:

```bash
export TENSORUST_API_KEY="tdk_..."
```

or pass it in code: `TensorustToolkit(api_wrapper=TensorustAPIWrapper(api_key="tdk_..."))`.
Keys: https://tensorust.com. `TENSORUST_API_URL` overrides the endpoint (it must be https;
plain http is allowed only for localhost).

## Instantiation

```python
from langchain_tensorust import TensorustToolkit

toolkit = TensorustToolkit()
tools = toolkit.get_tools()

# only some of them
toolkit = TensorustToolkit(include=["tensorust_lender_marks", "tensorust_sanctions_screen"])
```

## Invocation

```python
from langchain_tensorust import TensorustLenderMarks, TensorustSanctionsScreen

TensorustLenderMarks().invoke({"company": "Pluralsight"})
# {"company": "Pluralsight LLC", "as_of": "2026-06-30", "lowest_mark": 0.808, "lowest_manager": "Blackrock", ...}

TensorustSanctionsScreen().invoke({"name": "Hikvision"})
# {"sanctions": {"total": 1, ...}, "restricted_vendor_lists": {"by_vendor": {"hikvision": {"lists": ["1260H", "FCC_COVERED", "SEC889"]}}, "flags": [...]}}
```

Tools return JSON strings. Errors (empty input, 401 bad key, 402 paid call, 429 rate limit, no
match) come back to the model as text, so the agent can correct itself instead of crashing.

## Use within an agent

```python
from langchain.agents import create_agent
from langchain_tensorust import TensorustToolkit

agent = create_agent(
    "anthropic:claude-sonnet-4-6",
    tools=TensorustToolkit().get_tools(),
    system_prompt="You are a counterparty analyst. Cite the numbers the tools return.",
)
agent.invoke({"messages": [("user", "Run a counterparty check on Peraton.")]})
```

See [`examples/kyb_agent.py`](../examples/kyb_agent.py).

## Every tool on the MCP server

The Tensorust endpoint is also an MCP server with about 40 tools (FCC Upper C-band
clearinghouse checks, E-Rate deadlines, the ROAD Act investor screen, research-security
exposure by institution, small-business set-aside performance, aircraft owners and more).
`aget_mcp_tools()` loads all of them through `langchain-mcp-adapters`, with your key attached:

```python
import asyncio
from langchain_tensorust import TensorustToolkit

tools = asyncio.run(TensorustToolkit().aget_mcp_tools())
```

`toolkit.mcp_connection()` returns the connection dict if you already run a
`MultiServerMCPClient` with other servers.

## qstate: post-quantum notary receipts and swap quotes

`QstateToolkit` (new in 0.2.0) puts [qstate](https://qstate.tensorust.com) in an agent: receipts
that prove data existed unchanged at a given time, signed with ML-DSA-87 (FIPS 204) **and**
SLH-DSA-SHAKE-256f (FIPS 205) by the open-source [qstate](https://github.com/Mattbusel/qstate)
crate (checked against NIST ACVP vectors, fuzzed in CI), plus non-custodial swap quotes.

| Tool | What it does | Price |
|---|---|---|
| `QstateNotarize` | Receipt for text (hashed locally with SHA-256) or a hex hash, with an optional context label | 0.01 USDC on Base |
| `QstateNotarizeBatch` | One receipt for up to 1,000 texts or hashes over their RFC 9162 Merkle root, with an inclusion proof per item | 0.10 USDC on Base |
| `QstateVerifyReceipt` | Checks both signatures of a receipt and, for a batch item, its proof | free |
| `QstateSwapQuote` | Best-price quote and an unsigned transaction for the taker's own wallet (0x, KyberSwap, Velora, CoW, Jupiter, Relay, LI.FI, deBridge, THORChain; EVM, Solana, cross-chain incl. BTC) | free; the quote includes Tensorust's 0.85% integrator fee, itemised |
| `QstateSwapReceipt` | Receipt of a swap after the taker sent it, read from the chain | free |

```bash
pip install -U "langchain-tensorust[qstate]"
export QSTATE_WALLET_PRIVATE_KEY="0x..."  # only for the two notarize tools
```

The notarize tools pay over [x402](https://x402.org): the API answers 402 with its terms and
the client signs one USDC transfer authorization on Base (no ETH needed) for that call. It pays
only the `exact` scheme in USDC on Base and only up to `max_payment_usdc` (default 0.10, at most
1.00); without a wallet it returns the price instead of paying. Use a dedicated wallet holding a
few dollars of USDC.

```python
from langchain.agents import create_agent
from langchain_tensorust import QstateClient, QstateToolkit

client = QstateClient(max_payment_usdc="0.10")  # wallet from QSTATE_WALLET_PRIVATE_KEY
agent = create_agent("anthropic:claude-sonnet-4-6", tools=QstateToolkit(client=client).get_tools())
agent.invoke(
    {"messages": [("user", "Notarize the text 'Q3 board minutes, final' as minutes-q3.pdf.")]}
)
```

Keep receipts exactly as issued. `QstateVerifyReceipt` (or `POST https://qstate.tensorust.com/api/verify`)
checks them later; the qstate crate verifies them offline against the key at
https://qstate.tensorust.com/api/key. Swap quotes never move funds: the taker signs the returned
transaction with their own wallet, and sanctioned wallets are refused.

## Tensorust paid APIs

`TensorustApiToolkit` exposes the Tensorust paid APIs through the `tensorust` SDK. Set the key for each
product you use (`TENSORUST_FEED_API_KEY`, `TENSORUST_PRICES_API_KEY`, `TENSORUST_UAS_API_KEY`,
`TENSORUST_SBOM_API_KEY`, `TENSORUST_BUDGET_API_KEY`, `TENSORUST_SCOUT_API_KEY`, or `TENSORUST_API_KEY`).

```python
from langchain.agents import create_agent
from langchain_tensorust import TensorustApiToolkit

tools = TensorustApiToolkit(products=["feed", "prices"]).get_tools()
agent = create_agent("anthropic:claude-sonnet-4-6", tools=tools)
agent.invoke(
    {
        "messages": [
            (
                "user",
                "Is Hikvision on a US restricted list, and what does gpt-4o cost per 1M tokens?",
            )
        ]
    }
)
```

| Tool | Product | Key |
|---|---|---|
| `tensorust_screen_restricted_party`, `tensorust_screen_restricted_parties_batch`, `tensorust_restricted_party_exposure`, `tensorust_restricted_party_as_of` | Restricted parties | [get a key](https://tensorust.com/restricted-parties?channel=agents) |
| `tensorust_llm_price`, `tensorust_llm_price_search`, `tensorust_llm_price_changes` | llm-prices Pro | [get a key](https://prices.tensorust.com/checkout?plan=pro&interval=month&channel=agents) |
| `tensorust_uas_airspace_check`, `tensorust_uas_remote_id_analyze` | UAS Pro | [get a key](https://uas.tensorust.com/api/checkout?plan=pro&channel=agents) |
| `tensorust_sbom_verify_receipt` (no key), `tensorust_budget_check`, `tensorust_scout_before` | Tensorust Pro | [SBOM](https://sbom.tensorust.com/api/checkout?product=sbom&plan=pro&channel=agents) |

## API reference

- `TensorustAPIWrapper(api_key=None, base_url=None, timeout=30.0)`: the client. `call(tool, arguments)` / `acall(...)` call any remote tool by name.
- `TensorustToolkit(api_wrapper=..., include=None)`: `get_tools()`, `aget_mcp_tools()`, `mcp_connection()`.
- `QstateClient(wallet_private_key=None, max_payment_usdc=0.10, base_url=..., timeout=60.0)`: the qstate client; `QstateToolkit(client=...)`: `get_tools()`.
- Source: https://github.com/Mattbusel/langchain-tensorust (MIT).
