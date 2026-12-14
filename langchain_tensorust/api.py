"""Tensorust paid APIs as LangChain tools.

Restricted-party screening, LLM API prices, drone airspace and Remote ID analysis, SBOM receipt
verification, LLM budgets, Scout and the LLM spend router, with the ``tensorust`` SDK underneath.

Keys come from ``TENSORUST_FEED_API_KEY``, ``TENSORUST_PRICES_API_KEY``, ``TENSORUST_UAS_API_KEY``,
``TENSORUST_SBOM_API_KEY``, ``TENSORUST_BUDGET_API_KEY``, ``TENSORUST_SCOUT_API_KEY`` (or
``TENSORUST_API_KEY``) and ``TENSORUST_ROUTER_API_KEY`` (routing and grounding run as a demo without it). A tool whose key is missing returns the error and a link to get one.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, BaseToolkit
from pydantic import ConfigDict

API_TOOL_NAMES = (
    "tensorust_screen_restricted_party",
    "tensorust_screen_restricted_parties_batch",
    "tensorust_restricted_party_exposure",
    "tensorust_restricted_party_as_of",
    "tensorust_llm_price",
    "tensorust_llm_price_search",
    "tensorust_llm_price_changes",
    "tensorust_uas_airspace_check",
    "tensorust_uas_remote_id_analyze",
    "tensorust_sbom_verify_receipt",
    "tensorust_budget_check",
    "tensorust_scout_before",
    "tensorust_route_model",
    "tensorust_check_grounding",
)


class TensorustApiToolkit(BaseToolkit):
    """Tools for the Tensorust paid APIs.

    Setup:
        ``pip install -U langchain-tensorust`` and set the key for each product you use.

    Instantiate:
        .. code-block:: python

            from langchain_tensorust import TensorustApiToolkit

            tools = TensorustApiToolkit(products=["feed", "prices"]).get_tools()

    Products: ``feed`` (restricted parties), ``prices`` (llm-prices Pro), ``uas`` (UAS Pro),
    ``sbom``, ``budget``, ``scout``, ``router`` (Spend Router: model routing and grounding checks).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    names: list[str] | None = None
    products: list[str] | None = None
    toolbox: Any = None

    def get_tools(self) -> list[BaseTool]:
        from tensorust.integrations.langchain import get_tools

        return get_tools(names=self.names, products=self.products, toolbox=self.toolbox)
