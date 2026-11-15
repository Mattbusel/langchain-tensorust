"""HTTP client for the Tensorust Ontology endpoint (JSON-RPC ``tools/call``)."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib.parse import urlsplit

import httpx
from langchain_core.tools import ToolException
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

DEFAULT_BASE_URL = "https://shop.tensorust.com/api/mcp"
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}
_USER_AGENT = "langchain-tensorust"


class TensorustAPIWrapper(BaseModel):
    """Calls the Tensorust Ontology over HTTPS.

    The endpoint speaks MCP's JSON-RPC, so a plain ``tools/call`` POST works without an MCP
    session or SDK. With no API key every tool answers with its free preview; with a
    ``tdk_...`` key (argument ``api_key`` or env ``TENSORUST_API_KEY``) the key is sent as a
    bearer token and tools that support it return the full record.

    Example:
        ```python
        from langchain_tensorust import TensorustAPIWrapper

        api = TensorustAPIWrapper()  # keyless: free previews
        print(api.call("lookup_organization", {"name": "Invitation Homes"}))
        ```
    """

    model_config = ConfigDict(extra="forbid")

    api_key: SecretStr | None = Field(default=None)
    """Tensorust API key (``tdk_...``). Falls back to ``TENSORUST_API_KEY``. Optional."""

    base_url: str = Field(default="")
    """Endpoint URL. Falls back to ``TENSORUST_API_URL``, then the public endpoint."""

    timeout: float = 30.0
    """Request timeout in seconds."""

    @model_validator(mode="before")
    @classmethod
    def _from_env(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        if not values.get("api_key"):
            key = os.environ.get("TENSORUST_API_KEY", "").strip()
            if key:
                values["api_key"] = key
        if not values.get("base_url"):
            values["base_url"] = os.environ.get("TENSORUST_API_URL", "").strip() or DEFAULT_BASE_URL
        return values

    @model_validator(mode="after")
    def _check_url(self) -> TensorustAPIWrapper:
        self.base_url = self.base_url.rstrip("/")
        parsed = urlsplit(self.base_url)
        ok = bool(parsed.hostname) and (
            parsed.scheme == "https" or (parsed.scheme == "http" and parsed.hostname in _LOOPBACK)
        )
        if not ok:
            # The key travels as a bearer token, so never send it over plain http to a remote host.
            msg = f"Tensorust base_url must be an https:// URL with a host, got {self.base_url!r}"
            raise ValueError(msg)
        return self

    @property
    def has_key(self) -> bool:
        """True when an API key is configured (tools then ask for the full record)."""
        return bool(self.api_key and self.api_key.get_secret_value().strip())

    def headers(self) -> dict[str, str]:
        """Request headers, with the bearer token when a key is configured."""
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        }
        if self.has_key and self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key.get_secret_value().strip()}"
        return headers

    def with_full(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Add ``full: true`` when a key is configured; keyless calls get the preview."""
        return {**arguments, "full": True} if self.has_key else arguments

    @staticmethod
    def payload(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """The JSON-RPC body for one ``tools/call``."""
        return {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        }

    def call(self, tool: str, arguments: dict[str, Any]) -> str:
        """Call one Tensorust tool and return its text answer.

        Raises:
            ToolException: on a transport error, an HTTP error or a tool error, with a
                message the agent can act on.
        """
        try:
            response = httpx.post(
                self.base_url,
                json=self.payload(tool, arguments),
                headers=self.headers(),
                timeout=self.timeout,
            )
        except httpx.HTTPError as e:
            msg = f"Tensorust request failed: {e}"
            raise ToolException(msg) from e
        return parse_response(response)

    async def acall(self, tool: str, arguments: dict[str, Any]) -> str:
        """Async :meth:`call`."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    self.base_url, json=self.payload(tool, arguments), headers=self.headers()
                )
        except httpx.HTTPError as e:
            msg = f"Tensorust request failed: {e}"
            raise ToolException(msg) from e
        return parse_response(response)


def parse_response(response: httpx.Response) -> str:
    """Turn a JSON-RPC response into the tool's text, or raise ToolException."""
    if not response.is_success:
        label = {
            401: "Tensorust authentication failed (401): check TENSORUST_API_KEY",
            402: "This Tensorust call needs a paid key or payment (402)",
            429: "Tensorust rate limit exceeded (429)",
        }.get(response.status_code, f"Tensorust API error ({response.status_code})")
        raise ToolException(label)
    try:
        body = response.json()
    except ValueError as e:
        msg = "The Tensorust API returned a non-JSON response."
        raise ToolException(msg) from e
    if not isinstance(body, dict):
        msg = "Unexpected response from the Tensorust API."
        raise ToolException(msg)
    if body.get("error"):
        error = body["error"]
        message = error.get("message") if isinstance(error, dict) else str(error)
        raise ToolException(f"Tensorust API error: {message}")
    result = body.get("result")
    content = result.get("content") if isinstance(result, dict) else None
    if not isinstance(content, list):
        msg = "Unexpected response from the Tensorust API."
        raise ToolException(msg)
    text = "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    if isinstance(result, dict) and result.get("isError"):
        raise ToolException(text or "The Tensorust tool returned an error.")
    return text


def merge_screen(name: str, sanctions: str, vendors: str) -> str:
    """Combine the OFAC search and the restricted-vendor screen into one JSON answer."""
    result: dict[str, Any] = {"name": name}
    try:
        found = json.loads(sanctions)
        result["sanctions"] = {
            "source": "OFAC sanctions lists",
            "total": found.get("total", 0),
            "matches": found.get("items", []),
        }
    except (ValueError, AttributeError):
        result["sanctions"] = {"error": sanctions}
    try:
        screen = json.loads(vendors)
        keep = ("as_of", "lists_pulled", "matched_lines", "by_vendor", "by_rule")
        section = {key: screen[key] for key in keep if key in screen}
        section["flags"] = [
            flag for item in screen.get("items", []) for flag in item.get("flags", [])
        ]
        result["restricted_vendor_lists"] = section
    except (ValueError, AttributeError, TypeError):
        result["restricted_vendor_lists"] = {"error": vendors}
    return json.dumps(result, indent=2)
