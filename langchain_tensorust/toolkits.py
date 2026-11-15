"""TensorustToolkit: the curated tools, or every tool on the Tensorust MCP server."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.tools import BaseTool, BaseToolkit
from pydantic import ConfigDict, Field

from langchain_tensorust._client import TensorustAPIWrapper
from langchain_tensorust.tools import (
    TensorustContractorCredit,
    TensorustDatasetSearch,
    TensorustIDROffer,
    TensorustLenderMarks,
    TensorustLookupOrganization,
    TensorustSanctionsScreen,
    TensorustWhoOwnsHome,
)

_CURATED = (
    TensorustLookupOrganization,
    TensorustWhoOwnsHome,
    TensorustLenderMarks,
    TensorustContractorCredit,
    TensorustSanctionsScreen,
    TensorustIDROffer,
    TensorustDatasetSearch,
)


class TensorustToolkit(BaseToolkit):
    """Ownership, private credit and compliance tools backed by the Tensorust Ontology.

    `get_tools()` returns seven curated tools with typed inputs. `aget_mcp_tools()` loads
    every tool the Tensorust MCP server exposes (about 40, including the FCC clearinghouse,
    E-Rate, ROAD Act and research-security exposure tools) through `langchain-mcp-adapters`;
    install it with `pip install "langchain-tensorust[mcp]"`.

    Both work without a key (free previews). Set `TENSORUST_API_KEY` to a `tdk_...` key for
    full records.

    Setup:
        ```bash
        pip install -U langchain-tensorust
        export TENSORUST_API_KEY="tdk_..."  # optional
        ```

    Instantiate:
        ```python
        from langchain_tensorust import TensorustToolkit

        toolkit = TensorustToolkit()
        tools = toolkit.get_tools()
        ```

    Use within an agent:
        ```python
        from langchain.agents import create_agent

        agent = create_agent("anthropic:claude-sonnet-4-6", tools=toolkit.get_tools())
        agent.invoke({"messages": [("user", "Who controls Invitation Homes?")]})
        ```
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    api_wrapper: TensorustAPIWrapper = Field(default_factory=TensorustAPIWrapper)
    """Client shared by every tool. Reads TENSORUST_API_KEY / TENSORUST_API_URL."""

    include: Sequence[str] | None = None
    """Optional subset of tool names to return from `get_tools()`."""

    def get_tools(self) -> list[BaseTool]:
        """The curated Tensorust tools, sharing this toolkit's client."""
        tools: list[BaseTool] = [cls(api_wrapper=self.api_wrapper) for cls in _CURATED]
        if self.include is not None:
            wanted = set(self.include)
            unknown = wanted - {t.name for t in tools}
            if unknown:
                msg = f"Unknown Tensorust tool names: {sorted(unknown)}"
                raise ValueError(msg)
            tools = [t for t in tools if t.name in wanted]
        return tools

    def mcp_connection(self) -> dict[str, Any]:
        """The `langchain-mcp-adapters` connection for the Tensorust MCP server."""
        headers = {
            k: v
            for k, v in self.api_wrapper.headers().items()
            if k in {"Authorization", "User-Agent"}
        }
        return {
            "transport": "streamable_http",
            "url": self.api_wrapper.base_url,
            "headers": headers,
        }

    async def aget_mcp_tools(self) -> list[BaseTool]:
        """Every tool on the Tensorust MCP server, as LangChain tools.

        Requires `pip install "langchain-tensorust[mcp]"`.
        """
        try:
            from langchain_mcp_adapters.client import MultiServerMCPClient
        except ImportError as e:  # pragma: no cover - exercised only without the extra
            msg = (
                "aget_mcp_tools needs langchain-mcp-adapters: "
                'pip install "langchain-tensorust[mcp]"'
            )
            raise ImportError(msg) from e
        client = MultiServerMCPClient({"tensorust": self.mcp_connection()})  # type: ignore[dict-item]
        return list(await client.get_tools())
