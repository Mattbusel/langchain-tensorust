# Tensorust tools for LangChain

`langchain-tensorust` gives LangChain agents ownership, private credit and compliance lookups
built from US public records: SEC subsidiary lists and BDC schedules of investments, state
business registries, county property rolls, FCC licensing, federal awards, OFAC and the CMS
Federal IDR public use file. The data comes from the [Tensorust Ontology](https://tensorust.com).

## Overview

| Class | Package | Serializable | JS support | Version |
|---|---|---|---|---|
| `TensorustToolkit` | `langchain-tensorust` | no | no | 0.1.0 |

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

## API reference

- `TensorustAPIWrapper(api_key=None, base_url=None, timeout=30.0)`: the client. `call(tool, arguments)` / `acall(...)` call any remote tool by name.
- `TensorustToolkit(api_wrapper=..., include=None)`: `get_tools()`, `aget_mcp_tools()`, `mcp_connection()`.
- Source: https://github.com/Mattbusel/langchain-tensorust (MIT).
