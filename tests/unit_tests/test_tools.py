"""Behaviour of the tools and the client against a fake endpoint."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from langchain_core.tools import ToolException

from langchain_tensorust import (
    DEFAULT_BASE_URL,
    TensorustAPIWrapper,
    TensorustIDROffer,
    TensorustLenderMarks,
    TensorustLookupOrganization,
    TensorustSanctionsScreen,
    TensorustToolkit,
    TensorustWhoOwnsHome,
)

from .conftest import FakeEndpoint, ok


def test_keyless_call_sends_no_auth_and_asks_for_preview(endpoint: FakeEndpoint) -> None:
    out = TensorustLookupOrganization().invoke({"name": " Invitation Homes "})
    assert json.loads(out) == {
        "tool": "lookup_organization",
        "arguments": {"name": "Invitation Homes"},
    }
    request = endpoint.requests[0]
    assert "authorization" not in request.headers
    assert str(request.url) == DEFAULT_BASE_URL
    assert json.loads(request.content)["method"] == "tools/call"


def test_key_from_env_sends_bearer_and_asks_for_full(
    endpoint: FakeEndpoint, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TENSORUST_API_KEY", "tdk_abc")
    TensorustLenderMarks().invoke({"company": "Pluralsight"})
    assert endpoint.requests[0].headers["authorization"] == "Bearer tdk_abc"
    assert endpoint.calls == [("lender_marks", {"name": "Pluralsight", "full": True})]


def test_who_owns_home_maps_zip(endpoint: FakeEndpoint) -> None:
    TensorustWhoOwnsHome().invoke({"address": "2746 Lofty Elm St", "zip_code": "77494"})
    assert endpoint.calls == [("who_owns_home", {"address": "2746 Lofty Elm St", "zip": "77494"})]


def test_idr_offer_drops_empty_fields_and_uppercases_state(endpoint: FakeEndpoint) -> None:
    TensorustIDROffer().invoke({"code": "99284", "payer": " ", "state": "tx", "qpa": 312.5})
    assert endpoint.calls == [("idr_offer", {"code": "99284", "state": "TX", "qpa": 312.5})]


def test_empty_input_is_returned_to_agent_without_a_request(endpoint: FakeEndpoint) -> None:
    out = TensorustLookupOrganization().invoke({"name": "   "})
    assert out == "An organization name is required."
    assert endpoint.requests == []


@pytest.mark.parametrize(
    ("status", "text"),
    [(401, "authentication failed"), (429, "rate limit"), (500, "API error")],
)
def test_http_errors_become_tool_errors(endpoint: FakeEndpoint, status: int, text: str) -> None:
    endpoint.handler = lambda tool, args: httpx.Response(status, text="nope")
    assert text in TensorustLookupOrganization().invoke({"name": "Acme"})
    with pytest.raises(ToolException, match=text):
        TensorustAPIWrapper().call("lookup_organization", {"name": "Acme"})


def test_jsonrpc_and_tool_errors(endpoint: FakeEndpoint) -> None:
    endpoint.handler = lambda tool, args: httpx.Response(
        200, json={"jsonrpc": "2.0", "id": 1, "error": {"code": -32602, "message": "bad name"}}
    )
    assert "bad name" in TensorustLookupOrganization().invoke({"name": "Acme"})
    endpoint.handler = lambda tool, args: httpx.Response(
        200,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"isError": True, "content": [{"type": "text", "text": "no match"}]},
        },
    )
    assert TensorustLookupOrganization().invoke({"name": "Acme"}) == "no match"


def test_sanctions_screen_merges_both_calls(endpoint: FakeEndpoint) -> None:
    def handler(tool: str, args: dict[str, Any]) -> httpx.Response:
        if tool == "query_ontology":
            return ok({"total": 1, "items": [{"name": "HIKVISION"}]})
        return ok(
            {
                "as_of": "2026-11-13",
                "matched_lines": 1,
                "items": [{"flags": [{"list": "SEC889"}]}],
                "funding": "dropped",
            }
        )

    endpoint.handler = handler
    out = json.loads(TensorustSanctionsScreen().invoke({"name": "Hikvision"}))
    assert out["sanctions"]["total"] == 1
    assert out["restricted_vendor_lists"]["flags"] == [{"list": "SEC889"}]
    assert "funding" not in out["restricted_vendor_lists"]
    assert [c[0] for c in endpoint.calls] == ["query_ontology", "exposure_screen_purchases"]


async def test_async_invoke(endpoint: FakeEndpoint) -> None:
    out = await TensorustLenderMarks().ainvoke({"company": "Pluralsight"})
    assert json.loads(out)["tool"] == "lender_marks"
    screen = json.loads(await TensorustSanctionsScreen().ainvoke({"name": "ZTE"}))
    assert screen["name"] == "ZTE"


@pytest.mark.parametrize(
    "url", ["http://shop.tensorust.com/api/mcp", "ftp://x", "not a url", "https://"]
)
def test_rejects_insecure_urls(url: str) -> None:
    with pytest.raises(ValueError, match="https"):
        TensorustAPIWrapper(base_url=url)


def test_allows_loopback_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENSORUST_API_URL", "http://localhost:3000/api/mcp/")
    assert TensorustAPIWrapper().base_url == "http://localhost:3000/api/mcp"


def test_key_is_secret() -> None:
    api = TensorustAPIWrapper(api_key="tdk_secret")  # type: ignore[arg-type]
    assert "tdk_secret" not in repr(api)
    assert api.has_key


def test_toolkit_shares_client_and_filters() -> None:
    api = TensorustAPIWrapper(api_key="tdk_x")  # type: ignore[arg-type]
    tools = TensorustToolkit(api_wrapper=api).get_tools()
    assert len(tools) == 7
    assert all(t.api_wrapper is api for t in tools)  # type: ignore[attr-defined]
    names = ["tensorust_lender_marks", "tensorust_contractor_credit"]
    assert [t.name for t in TensorustToolkit(include=names).get_tools()] == names
    with pytest.raises(ValueError, match="Unknown"):
        TensorustToolkit(include=["nope"]).get_tools()


def test_mcp_connection_carries_key() -> None:
    api = TensorustAPIWrapper(api_key="tdk_x")  # type: ignore[arg-type]
    conn = TensorustToolkit(api_wrapper=api).mcp_connection()
    assert conn["transport"] == "streamable_http"
    assert conn["headers"]["Authorization"] == "Bearer tdk_x"
    assert TensorustToolkit().mcp_connection()["url"] == DEFAULT_BASE_URL
