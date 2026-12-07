"""qstate tools against a fake qstate API: request shape, x402 payment policy, errors."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from langchain_core.tools import BaseTool
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_tensorust import (
    QSTATE_BASE_URL,
    QstateClient,
    QstateNotarize,
    QstateNotarizeBatch,
    QstateSwapQuote,
    QstateSwapReceipt,
    QstateToolkit,
    QstateVerifyReceipt,
)

USDC = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"
PAY_TO = "0x5f2dAbA9EA8B95d86195412A24F3Ab0168791696"
KEY = "0x" + "11" * 32  # throwaway test key; holds nothing on any chain
RECEIPT = {"receipt_format": "qstate-notary/v1", "type": "single", "hash": "ab" * 32}
TX = "0x" + "ab" * 32


def terms(amount: str = "10000", network: str = "eip155:8453", asset: str = USDC) -> dict[str, Any]:
    return {
        "x402Version": 2,
        "error": "Payment required",
        "resource": {"url": f"{QSTATE_BASE_URL}/api/notarize", "mimeType": "application/json"},
        "accepts": [
            {
                "scheme": "exact",
                "network": network,
                "amount": amount,
                "asset": asset,
                "payTo": PAY_TO,
                "maxTimeoutSeconds": 120,
                "extra": {"name": "USD Coin", "version": "2"},
            }
        ],
    }


def payment_required(body: dict[str, Any], error: str | None = None) -> httpx.Response:
    if error:
        body = {**body, "error": error}
    header = base64.b64encode(json.dumps(body).encode()).decode()
    return httpx.Response(402, json=body, headers={"PAYMENT-REQUIRED": header})


class FakeQstate:
    """Records requests; answers from a queue, else with an echo of the body."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.queue: list[httpx.Response] = []

    def body(self, i: int) -> Any:
        return json.loads(self.requests[i].content)

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.queue:
            return self.queue.pop(0)
        return httpx.Response(200, json={"echo": json.loads(request.content)})


@pytest.fixture(autouse=True)
def _no_wallet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QSTATE_WALLET_PRIVATE_KEY", raising=False)


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeQstate:
    fake = FakeQstate()
    transport = httpx.MockTransport(fake.respond)
    real_client = httpx.Client
    real_async = httpx.AsyncClient

    def post(url: str, **kwargs: Any) -> httpx.Response:
        assert kwargs.pop("follow_redirects") is False
        timeout = kwargs.pop("timeout", None)
        with real_client(transport=transport, timeout=timeout) as client:
            return client.post(url, **kwargs)

    def async_client(**kwargs: Any) -> httpx.AsyncClient:
        return real_async(transport=transport, **kwargs)

    monkeypatch.setattr("langchain_tensorust.qstate.httpx.post", post)
    monkeypatch.setattr("langchain_tensorust.qstate.httpx.AsyncClient", async_client)
    return fake


def paid(key: str | None = KEY, cap: str = "0.10") -> QstateClient:
    return QstateClient(wallet_private_key=key, max_payment_usdc=cap)


# Notarize


def test_text_is_hashed_locally(api: FakeQstate) -> None:
    api.queue.append(httpx.Response(200, json=RECEIPT))
    out = QstateNotarize(client=paid()).invoke({"text": "contract v3", "context": "c-118"})
    assert str(api.requests[0].url) == f"{QSTATE_BASE_URL}/api/notarize"
    expected = hashlib.sha256(b"contract v3").hexdigest()
    assert api.body(0) == {"hash": expected, "hash_alg": "sha256", "context": "c-118"}
    assert json.loads(out) == RECEIPT


def test_without_a_wallet_the_price_is_returned_and_nothing_is_paid(api: FakeQstate) -> None:
    api.queue.append(payment_required(terms()))
    out = QstateNotarize().invoke({"hash": "ab" * 32})
    assert "costs 0.01 USDC on Base" in out
    assert len(api.requests) == 1


def test_a_402_is_paid_with_a_usdc_authorization_on_base(api: FakeQstate) -> None:
    api.queue += [payment_required(terms()), httpx.Response(200, json=RECEIPT)]
    out = QstateNotarize(client=paid()).invoke({"hash": "AB" * 32})
    assert len(api.requests) == 2
    assert api.body(1) == {"hash": "ab" * 32, "hash_alg": "sha256"}
    payload = json.loads(base64.b64decode(api.requests[1].headers["payment-signature"]))
    assert payload["accepted"]["network"] == "eip155:8453"
    assert payload["accepted"]["asset"] == USDC
    authorization = payload["payload"]["authorization"]
    assert authorization["to"].lower() == PAY_TO.lower()
    assert authorization["value"] == "10000"
    assert KEY[2:] not in api.requests[1].headers["payment-signature"]
    assert json.loads(out) == RECEIPT


def test_the_wallet_can_come_from_the_environment(
    api: FakeQstate, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QSTATE_WALLET_PRIVATE_KEY", KEY)
    api.queue += [payment_required(terms()), httpx.Response(200, json=RECEIPT)]
    QstateNotarize().invoke({"hash": "ab" * 32})
    assert "payment-signature" in api.requests[1].headers


@pytest.mark.parametrize(
    "offer, message",
    [
        (terms(amount="250000"), "above max_payment_usdc"),
        (terms(network="eip155:1"), "no payment in USDC on Base"),
        (terms(asset="0x" + "00" * 19 + "01"), "no payment in USDC on Base"),
    ],
)
def test_terms_outside_the_policy_are_refused(
    api: FakeQstate, offer: dict[str, Any], message: str
) -> None:
    api.queue.append(payment_required(offer))
    out = QstateNotarize(client=paid()).invoke({"hash": "ab" * 32})
    assert message in out
    assert len(api.requests) == 1


def test_a_rejected_payment_is_reported_without_the_key(api: FakeQstate) -> None:
    api.queue += [payment_required(terms()), payment_required(terms(), "insufficient_funds")]
    out = QstateNotarize(client=paid()).invoke({"hash": "ab" * 32})
    assert "was not accepted: insufficient_funds" in out
    assert KEY[2:] not in out


@pytest.mark.parametrize(
    "args, message",
    [
        ({}, "either text or a hex hash"),
        ({"text": "a", "hash": "ab" * 32}, "either text or a hex hash"),
        ({"hash": "abc"}, "64 hex"),
        ({"hash": "ab" * 32, "hash_alg": "sha512"}, "128 hex"),
        ({"text": "a", "hash_alg": "blake3"}, "hashed with sha256"),
        ({"hash": "ab" * 32, "context": "two\nlines"}, "single line"),
    ],
)
def test_bad_notarize_input_never_reaches_the_api(
    api: FakeQstate, args: dict[str, Any], message: str
) -> None:
    assert message in QstateNotarize(client=paid()).invoke(args)
    assert api.requests == []


def test_bad_wallet_key_is_rejected(api: FakeQstate) -> None:
    api.queue.append(payment_required(terms()))
    out = QstateNotarize(client=paid(key="nope")).invoke({"hash": "ab" * 32})
    assert "32-byte private key" in out


def test_the_cap_is_bounded() -> None:
    with pytest.raises(ValueError):
        QstateClient(max_payment_usdc="5")


# Batch


def test_batch_hashes_texts_and_checks_hashes(api: FakeQstate) -> None:
    QstateNotarizeBatch(client=paid()).invoke({"texts": ["a", "b"], "context": "run-7"})
    QstateNotarizeBatch(client=paid()).invoke({"hashes": ["CD" * 32]})
    sha = [hashlib.sha256(t).hexdigest() for t in (b"a", b"b")]
    assert str(api.requests[0].url) == f"{QSTATE_BASE_URL}/api/notarize/batch"
    assert api.body(0) == {"hashes": sha, "hash_alg": "sha256", "context": "run-7"}
    assert api.body(1) == {"hashes": ["cd" * 32], "hash_alg": "sha256"}
    assert "either texts or hashes" in QstateNotarizeBatch().invoke({})


# Free tools


def test_verify_sends_receipt_and_item(api: FakeQstate) -> None:
    item = {"hash": "ab" * 32, "index": 0, "audit_path": []}
    QstateVerifyReceipt().invoke({"receipt": RECEIPT, "item": item})
    assert str(api.requests[0].url) == f"{QSTATE_BASE_URL}/api/verify"
    assert api.body(0) == {"receipt": RECEIPT, "item": item}


def test_an_invalid_receipt_is_an_answer_not_an_error(api: FakeQstate) -> None:
    api.queue.append(httpx.Response(400, json={"valid": False}))
    assert json.loads(QstateVerifyReceipt().invoke({"receipt": RECEIPT})) == {"valid": False}


async def test_swap_quote_body_and_fee_async(api: FakeQstate) -> None:
    quote = {"fee": {"bps": 85, "recipient": PAY_TO}, "transaction": {"to": "0x1"}}
    api.queue.append(httpx.Response(200, json=quote))
    args = {
        "chain": "base",
        "sell_token": "native",
        "buy_token": USDC,
        "sell_amount": "10000000000000000",
        "taker": "0x" + "1" * 40,
        "slippage_bps": 50,
    }
    out = await QstateSwapQuote().ainvoke(args)
    assert str(api.requests[0].url) == f"{QSTATE_BASE_URL}/api/swap/quote"
    assert api.body(0) == args
    assert json.loads(out) == quote


def test_swap_quote_errors_come_back_as_text(api: FakeQstate) -> None:
    api.queue.append(httpx.Response(451, json={"error": "taker is on the OFAC SDN list"}))
    out = QstateSwapQuote().invoke(
        {
            "chain": "base",
            "sell_token": "native",
            "buy_token": USDC,
            "sell_amount": "1",
            "taker": "x",
        }
    )
    assert out == "qstate error 451: taker is on the OFAC SDN list"


def test_swap_receipt_routes_the_reference(api: FakeQstate) -> None:
    tool = QstateSwapReceipt()
    tool.invoke({"chain": "base", "tx_hash": TX[2:].upper(), "quote_id": "qs_1"})
    tool.invoke({"chain": "ethereum", "tx_hash": "0x" + "cd" * 56})
    tool.invoke({"chain": "solana", "tx_hash": "5" * 88})
    assert api.body(0) == {"chain": "base", "tx_hash": TX, "quote_id": "qs_1"}
    assert api.body(1) == {"chain": "ethereum", "order_uid": "0x" + "cd" * 56}
    assert api.body(2) == {"chain": "solana", "signature": "5" * 88}


def test_toolkit_shares_one_client() -> None:
    client = paid()
    tools = QstateToolkit(client=client).get_tools()
    assert [t.name for t in tools] == [
        "qstate_notarize",
        "qstate_notarize_batch",
        "qstate_verify_receipt",
        "qstate_swap_quote",
        "qstate_swap_receipt",
    ]
    assert all(t.client is client for t in tools)  # type: ignore[attr-defined]


# LangChain standard tests


def _standard(tool: type[BaseTool], example: dict[str, Any]) -> type[ToolsUnitTests]:
    def constructor(self: Any) -> type[BaseTool]:
        return tool

    def params(self: Any) -> dict[str, Any]:
        return example

    attrs: dict[str, Callable[..., Any]] = {
        "tool_constructor": property(constructor),
        "tool_invoke_params_example": property(params),
    }
    return type(f"TestStandard{tool.__name__}", (ToolsUnitTests,), attrs)


TestStandardNotarize = _standard(QstateNotarize, {"text": "hello qstate"})
TestStandardVerify = _standard(QstateVerifyReceipt, {"receipt": RECEIPT})
TestStandardSwapQuote = _standard(
    QstateSwapQuote,
    {
        "chain": "base",
        "sell_token": "native",
        "buy_token": USDC,
        "sell_amount": "1000",
        "taker": "0x" + "1" * 40,
    },
)
