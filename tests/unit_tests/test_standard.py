"""LangChain standard unit tests for every curated tool."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_tensorust import (
    TensorustContractorCredit,
    TensorustDatasetSearch,
    TensorustIDROffer,
    TensorustLenderMarks,
    TensorustLookupOrganization,
    TensorustSanctionsScreen,
    TensorustWhoOwnsHome,
)


class _Base(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        raise NotImplementedError

    @property
    def init_from_env_params(self) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        return {"TENSORUST_API_KEY": "tdk_test"}, {}, {}


class TestLookupOrganization(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return TensorustLookupOrganization

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"name": "Invitation Homes"}


class TestWhoOwnsHome(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return TensorustWhoOwnsHome

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"address": "2746 Lofty Elm St", "zip_code": "77494"}


class TestLenderMarks(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return TensorustLenderMarks

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"company": "Pluralsight"}


class TestContractorCredit(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return TensorustContractorCredit

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"company": "Peraton"}


class TestSanctionsScreen(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return TensorustSanctionsScreen

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"name": "Hikvision"}


class TestIDROffer(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return TensorustIDROffer

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"code": "99284", "payer": "uhc.com", "state": "TX"}


class TestDatasetSearch(_Base):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return TensorustDatasetSearch

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"query": "BDC non-accrual"}
