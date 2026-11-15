"""Live calls to the public Tensorust endpoint (keyless previews). Needs network access."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.tools import BaseTool
from langchain_tests.integration_tests import ToolsIntegrationTests

from langchain_tensorust import (
    TensorustDatasetSearch,
    TensorustLenderMarks,
    TensorustLookupOrganization,
    TensorustSanctionsScreen,
    TensorustToolkit,
)


class TestLookupOrganizationLive(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return TensorustLookupOrganization

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"name": "Invitation Homes"}


class TestLenderMarksLive(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return TensorustLenderMarks

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"company": "Pluralsight"}


def test_lookup_finds_the_company() -> None:
    card = json.loads(TensorustLookupOrganization().invoke({"name": "Invitation Homes"}))
    assert card["found"] is True
    assert "Invitation Homes" in card["name"]


def test_screen_flags_hikvision() -> None:
    out = json.loads(TensorustSanctionsScreen().invoke({"name": "Hikvision"}))
    assert out["sanctions"]["total"] >= 1
    assert out["restricted_vendor_lists"]["matched_lines"] >= 1


def test_dataset_search() -> None:
    out = json.loads(TensorustDatasetSearch().invoke({"query": "BDC non-accrual", "limit": 3}))
    assert out["datasets"]


async def test_mcp_tools_load() -> None:
    pytest.importorskip("langchain_mcp_adapters")
    tools = await TensorustToolkit().aget_mcp_tools()
    names = {t.name for t in tools}
    assert {"lookup_organization", "lender_marks", "who_owns_home"} <= names
