"""A fake Tensorust endpoint: every request is recorded and answered without the network."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

Handler = Callable[[str, dict[str, Any]], httpx.Response]


def ok(payload: Any) -> httpx.Response:
    """A successful tools/call answer carrying ``payload`` as its text."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    body = {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": text}]}}
    return httpx.Response(200, json=body)


class FakeEndpoint:
    """Records every request; answers with ``handler(tool, arguments)``."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.handler: Handler = lambda tool, args: ok({"tool": tool, "arguments": args})

    @property
    def calls(self) -> list[tuple[str, dict[str, Any]]]:
        out = []
        for r in self.requests:
            params = json.loads(r.content)["params"]
            out.append((params["name"], params["arguments"]))
        return out

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        params = json.loads(request.content)["params"]
        return self.handler(params["name"], params["arguments"])


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TENSORUST_API_KEY", raising=False)
    monkeypatch.delenv("TENSORUST_API_URL", raising=False)


@pytest.fixture
def endpoint(monkeypatch: pytest.MonkeyPatch) -> FakeEndpoint:
    fake = FakeEndpoint()
    transport = httpx.MockTransport(fake.respond)
    real_client = httpx.Client
    real_async = httpx.AsyncClient

    def post(url: str, **kwargs: Any) -> httpx.Response:
        timeout = kwargs.pop("timeout", None)
        with real_client(transport=transport, timeout=timeout) as client:
            return client.post(url, **kwargs)

    def async_client(**kwargs: Any) -> httpx.AsyncClient:
        return real_async(transport=transport, **kwargs)

    monkeypatch.setattr("langchain_tensorust._client.httpx.post", post)
    monkeypatch.setattr("langchain_tensorust._client.httpx.AsyncClient", async_client)
    return fake
