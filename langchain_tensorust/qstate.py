"""LangChain tools for qstate: post-quantum notary receipts and policy-gated swap quotes.

qstate (https://qstate.tensorust.com) is run by Tensorust LLC on the open-source
[qstate](https://github.com/Mattbusel/qstate) crate: hybrid ML-DSA (FIPS 204) + SLH-DSA
(FIPS 205) signatures, checked against NIST ACVP vectors and fuzzed in CI.

- ``QstateNotarize`` and ``QstateNotarizeBatch`` cost 0.01 / 0.10 USDC on Base per call, paid
  over x402 from a wallet you pass in (or ``QSTATE_WALLET_PRIVATE_KEY``). Needs the ``qstate``
  extra: ``pip install "langchain-tensorust[qstate]"``.
- ``QstateVerifyReceipt``, ``QstateSwapQuote`` and ``QstateSwapReceipt`` are free. A swap quote
  includes Tensorust's 0.85% integrator fee, itemised in the result.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

import httpx
from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool, BaseToolkit, ToolException
from pydantic import BaseModel, ConfigDict, Field, SecretStr

QSTATE_BASE_URL = "https://qstate.tensorust.com"
_WALLET_ENV = "QSTATE_WALLET_PRIVATE_KEY"
_USER_AGENT = "langchain-tensorust"
_BASE = "eip155:8453"
_BASE_USDC = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"
_MAX_CAP = Decimal("1.00")
_KEY_RE = re.compile(r"^(0x)?[0-9a-fA-F]{64}$")
_HEX_RE = re.compile(r"^[0-9a-f]+$")

HashAlg = Literal[
    "sha256",
    "sha3-256",
    "blake2s-256",
    "blake3",
    "sha512-256",
    "sha384",
    "sha3-384",
    "sha512",
    "sha3-512",
    "blake2b-512",
]
_HEX_LEN = {
    "sha256": 64,
    "sha3-256": 64,
    "blake2s-256": 64,
    "blake3": 64,
    "sha512-256": 64,
    "sha384": 96,
    "sha3-384": 96,
    "sha512": 128,
    "sha3-512": 128,
    "blake2b-512": 128,
}
Chain = Literal[
    "ethereum",
    "base",
    "arbitrum",
    "optimism",
    "polygon",
    "bsc",
    "avalanche",
    "linea",
    "bitcoin",
    "solana",
]
Source = Literal[
    "best", "0x", "kyberswap", "velora", "cow", "jupiter", "relay", "lifi", "debridge", "thorchain"
]


class QstateClient(BaseModel):
    """HTTPS client for the qstate notary and swap API, with x402 payment for paid calls.

    Paid calls (``/api/notarize`` and ``/api/notarize/batch``) answer 402 with x402 terms. The
    client pays only the ``exact`` scheme in USDC on Base, only up to ``max_payment_usdc`` per
    call, and only when a wallet key is set; otherwise it raises with the price. Redirects are
    not followed.
    """

    model_config = ConfigDict(extra="forbid")

    wallet_private_key: SecretStr | None = Field(default=None)
    """Base wallet key that pays paid calls. Falls back to ``QSTATE_WALLET_PRIVATE_KEY``."""

    max_payment_usdc: Decimal = Field(default=Decimal("0.10"), gt=0, le=_MAX_CAP)
    """The most one call may cost, in USDC."""

    base_url: str = QSTATE_BASE_URL
    timeout: float = 60.0

    def _key(self) -> str:
        key = (
            self.wallet_private_key.get_secret_value()
            if self.wallet_private_key
            else os.environ.get(_WALLET_ENV, "")
        ).strip()
        if key and not _KEY_RE.match(key):
            raise ToolException(f"{_WALLET_ENV} must be a 32-byte private key in hex.")
        return key

    def _headers(self) -> dict[str, str]:
        return {"Accept": "application/json", "User-Agent": _USER_AGENT}

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """POST to a free endpoint."""
        return _answer(self._send(path, body))

    async def apost(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                response = await client.post(
                    self.base_url + path, json=body, headers=self._headers()
                )
            except httpx.HTTPError as error:
                raise ToolException(f"Could not reach qstate ({type(error).__name__}).") from None
        return _answer(response)

    def paid_post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """POST to a paid endpoint, paying the x402 terms within the cap."""
        first = self._send(path, body)
        if first.status_code != 402:
            return _answer(first)
        price = _base_usdc_price(_terms(first))
        if price is None:
            raise ToolException("The notary offered no payment in USDC on Base; nothing was paid.")
        if price > self.max_payment_usdc:
            raise ToolException(
                f"This call costs {price} USDC, above max_payment_usdc ({self.max_payment_usdc})."
            )
        key = self._key()
        if not key:
            raise ToolException(
                f"This call costs {price} USDC on Base over x402. Pass wallet_private_key or set "
                f"{_WALLET_ENV} to a Base wallet holding a few dollars of USDC."
            )
        second = self._send(path, body, self._payment_headers(key, first, self.base_url + path))
        if second.status_code == 402:
            reason = _terms(second).get("error") or "payment not accepted"
            raise ToolException(f"Payment of {price} USDC was not accepted: {str(reason)[:300]}")
        return _answer(second)

    def _send(
        self, path: str, body: dict[str, Any], extra: dict[str, str] | None = None
    ) -> httpx.Response:
        try:
            return httpx.post(
                self.base_url + path,
                json=body,
                headers={**self._headers(), **(extra or {})},
                timeout=self.timeout,
                follow_redirects=False,
            )
        except httpx.HTTPError as error:
            raise ToolException(f"Could not reach qstate ({type(error).__name__}).") from None

    def _payment_headers(self, key: str, response: httpx.Response, url: str) -> dict[str, str]:
        try:
            from eth_account import Account
            from x402 import x402ClientSync
            from x402.http import x402HTTPClientSync
            from x402.mechanisms.evm.exact import register_exact_evm_client
        except ImportError:
            raise ToolException(
                'Paid qstate calls need the x402 SDK: pip install "langchain-tensorust[qstate]"'
            ) from None
        client = x402ClientSync()
        register_exact_evm_client(client, Account.from_key(key), networks=_BASE)
        client.set_spend_controls({"max_amount_per_payment": f"${self.max_payment_usdc}"})
        client.register_policy(_only_base_usdc)
        try:
            headers, _ = x402HTTPClientSync(client).handle_402_response(
                dict(response.headers), response.content, url
            )
        except Exception as error:  # the SDK raises several unrelated error types
            raise ToolException(f"Could not sign the payment ({type(error).__name__}).") from None
        return dict(headers)


def _answer(response: httpx.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        raise ToolException(f"qstate error {response.status_code}: not JSON.") from None
    if not isinstance(data, dict):
        raise ToolException("qstate sent an unexpected answer.")
    if response.status_code >= 400 and "valid" not in data:
        detail = str(data.get("error") or "request failed")[:300]
        raise ToolException(f"qstate error {response.status_code}: {detail}")
    return data


def _terms(response: httpx.Response) -> dict[str, Any]:
    header = response.headers.get("payment-required")
    if header:
        try:
            decoded = json.loads(base64.b64decode(header))
            if isinstance(decoded, dict):
                return decoded
        except ValueError:
            pass
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _base_usdc_price(terms: dict[str, Any]) -> Decimal | None:
    for option in terms.get("accepts") or []:
        if (
            isinstance(option, dict)
            and option.get("scheme") == "exact"
            and option.get("network") == _BASE
            and str(option.get("asset", "")).lower() == _BASE_USDC.lower()
        ):
            try:
                return Decimal(str(option["amount"])) / Decimal(10**6)
            except (KeyError, InvalidOperation):
                return None
    return None


def _only_base_usdc(version: int, requirements: list[Any]) -> list[Any]:
    """x402 policy: keep only the exact scheme in USDC on Base."""
    return [
        r
        for r in requirements
        if getattr(r, "scheme", None) == "exact"
        and getattr(r, "network", None) == _BASE
        and str(getattr(r, "asset", "") or "").lower() == _BASE_USDC.lower()
    ]


def _digest(text: str | None, digest: str | None, hash_alg: str) -> str:
    """The hex digest to notarize: SHA-256 of the text, or the checked hash."""
    if bool(text) == bool(digest):
        raise ToolException("Give either text or a hex hash, not both.")
    if text:
        if hash_alg != "sha256":
            raise ToolException("Text is hashed with sha256; use hash_alg sha256 or send a hash.")
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    value = (digest or "").strip().lower().removeprefix("0x")
    if not _HEX_RE.match(value) or len(value) != _HEX_LEN[hash_alg]:
        raise ToolException(f"A {hash_alg} hash is {_HEX_LEN[hash_alg]} hex characters.")
    return value


def _context(body: dict[str, Any], context: str | None) -> dict[str, Any]:
    if context:
        if "\n" in context or "\r" in context:
            raise ToolException("context must be a single line.")
        body["context"] = context
    return body


def _dump(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


class _QstateTool(BaseTool):
    client: QstateClient = Field(default_factory=QstateClient)
    """qstate client; holds the optional wallet and the per-call payment cap."""

    handle_tool_error: bool = True
    """Return qstate errors (bad input, price above the cap, 4xx) to the agent as text."""


class NotarizeInput(BaseModel):
    """Input for QstateNotarize."""

    text: str | None = Field(
        default=None,
        description="Text to notarize; hashed locally with SHA-256, only the hash is sent.",
    )
    hash: str | None = Field(
        default=None, description="Hex digest of the data instead of text (64 hex for sha256)."
    )
    hash_alg: HashAlg = Field(default="sha256", description="Algorithm of the hash.")
    context: str | None = Field(
        default=None,
        max_length=256,
        description="Optional one-line label signed with the hash (file name, invoice, commit).",
    )


class QstateNotarize(_QstateTool):
    """Get a post-quantum notary receipt for text or a hash. 0.01 USDC on Base per call.

    The receipt is signed with ML-DSA-87 (FIPS 204) and SLH-DSA-SHAKE-256f (FIPS 205) over the
    hash, the notary's UTC time, your context and a nonce; it is valid only if both verify.

    Setup:
        ```bash
        pip install -U "langchain-tensorust[qstate]"
        export QSTATE_WALLET_PRIVATE_KEY="0x..."  # a Base wallet holding a few dollars of USDC
        ```

    Invocation:
        ```python
        from langchain_tensorust import QstateNotarize

        QstateNotarize().invoke({"text": "contract v3, final", "context": "contract-118.pdf"})
        ```
    """

    name: str = "qstate_notarize"
    description: str = (
        "Timestamp and sign text or a hash so anyone can later prove the data existed unchanged "
        "at that time. Returns a qstate notary receipt signed with ML-DSA-87 and SLH-DSA; keep it "
        "exactly as returned. Costs 0.01 USDC on Base, paid from the configured wallet."
    )
    args_schema: type[BaseModel] = NotarizeInput

    def _body(self, **kwargs: Any) -> dict[str, Any]:
        alg = kwargs.get("hash_alg") or "sha256"
        body = {"hash": _digest(kwargs.get("text"), kwargs.get("hash"), alg), "hash_alg": alg}
        return _context(body, kwargs.get("context"))

    def _run(self, run_manager: CallbackManagerForToolRun | None = None, **kwargs: Any) -> str:
        return _dump(self.client.paid_post("/api/notarize", self._body(**kwargs)))


class NotarizeBatchInput(BaseModel):
    """Input for QstateNotarizeBatch."""

    texts: list[str] | None = Field(
        default=None,
        max_length=1000,
        description="Up to 1,000 texts; each is hashed locally with SHA-256.",
    )
    hashes: list[str] | None = Field(
        default=None, max_length=1000, description="Up to 1,000 hex digests, instead of texts."
    )
    hash_alg: HashAlg = Field(default="sha256", description="Algorithm of the hashes.")
    context: str | None = Field(
        default=None, max_length=256, description="Optional one-line label for the batch."
    )


class QstateNotarizeBatch(_QstateTool):
    """One receipt for up to 1,000 items over their RFC 9162 Merkle root. 0.10 USDC on Base.

    Returns the receipt and, per item, ``{index, hash, audit_path}`` for its inclusion proof.

    Invocation:
        ```python
        from langchain_tensorust import QstateNotarizeBatch

        QstateNotarizeBatch().invoke({"texts": ["row 1", "row 2"], "context": "run-7"})
        ```
    """

    name: str = "qstate_notarize_batch"
    description: str = (
        "Notarize up to 1,000 texts or hashes in one receipt signed with ML-DSA-87 and SLH-DSA "
        "over their Merkle root, with an inclusion proof per item. Costs 0.10 USDC on Base, paid "
        "from the configured wallet."
    )
    args_schema: type[BaseModel] = NotarizeBatchInput

    def _body(self, **kwargs: Any) -> dict[str, Any]:
        alg = kwargs.get("hash_alg") or "sha256"
        texts, hashes = kwargs.get("texts"), kwargs.get("hashes")
        if bool(texts) == bool(hashes):
            raise ToolException("Give either texts or hashes, not both.")
        items = [_digest(t, None, alg) for t in texts] if texts else []
        items += [_digest(None, h, alg) for h in hashes or []]
        return _context({"hashes": items, "hash_alg": alg}, kwargs.get("context"))

    def _run(self, run_manager: CallbackManagerForToolRun | None = None, **kwargs: Any) -> str:
        return _dump(self.client.paid_post("/api/notarize/batch", self._body(**kwargs)))


class VerifyReceiptInput(BaseModel):
    """Input for QstateVerifyReceipt."""

    receipt: dict[str, Any] = Field(description="The receipt JSON exactly as issued.")
    item: dict[str, Any] | None = Field(
        default=None, description="Batch only: the item {hash, index, audit_path} to check."
    )


class QstateVerifyReceipt(_QstateTool):
    """Check a qstate notary receipt: both signatures and, for a batch item, its proof. Free.

    Invocation:
        ```python
        from langchain_tensorust import QstateVerifyReceipt

        QstateVerifyReceipt().invoke({"receipt": receipt})
        ```
    """

    name: str = "qstate_verify_receipt"
    description: str = (
        "Check a qstate notary receipt. Reports whether the ML-DSA-87 and SLH-DSA signatures "
        "both verify and the signed fields match, and for a batch item whether its Merkle proof "
        "leads to the signed root. Free."
    )
    args_schema: type[BaseModel] = VerifyReceiptInput

    def _body(self, **kwargs: Any) -> dict[str, Any]:
        body: dict[str, Any] = {"receipt": kwargs["receipt"]}
        if kwargs.get("item"):
            body["item"] = kwargs["item"]
        return body

    def _run(self, run_manager: CallbackManagerForToolRun | None = None, **kwargs: Any) -> str:
        return _dump(self.client.post("/api/verify", self._body(**kwargs)))

    async def _arun(
        self, run_manager: AsyncCallbackManagerForToolRun | None = None, **kwargs: Any
    ) -> str:
        return _dump(await self.client.apost("/api/verify", self._body(**kwargs)))


class SwapQuoteInput(BaseModel):
    """Input for QstateSwapQuote."""

    chain: Chain = Field(description="Chain the taker sells on.")
    sell_token: str = Field(
        description='Token to sell: address (EVM 0x..., Solana mint) or "native".'
    )
    buy_token: str = Field(description='Token to receive: address or "native".')
    sell_amount: str = Field(
        pattern=r"^[0-9]{1,78}$",
        description="Integer amount in the sell token's base units (1000000 = 1 USDC).",
    )
    taker: str = Field(
        description="Wallet that will sign and pay; the transaction is built for it."
    )
    dest_chain: Chain | None = Field(default=None, description="Destination chain (cross-chain).")
    recipient: str | None = Field(default=None, description="Receiver, if not the taker.")
    slippage_bps: int | None = Field(default=None, ge=1, le=1000, description="Default 50.")
    source: Source = Field(default="best", description="best compares the sources for the route.")


class QstateSwapQuote(_QstateTool):
    """Best-price swap quote with an unsigned transaction for the taker's own wallet. Free.

    Compares 0x, KyberSwap, Velora, CoW, Jupiter, Relay, LI.FI, deBridge and THORChain across EVM
    chains, Solana and cross-chain routes (incl. native BTC). The quote includes Tensorust's
    0.85% integrator fee, already deducted and itemised (``fee.amount``, ``fee.recipient``).
    Nothing moves until the taker signs; sanctioned wallets are refused.

    Invocation:
        ```python
        from langchain_tensorust import QstateSwapQuote

        QstateSwapQuote().invoke({
            "chain": "base", "sell_token": "native",
            "buy_token": "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
            "sell_amount": "10000000000000000", "taker": "0x...",
        })
        ```
    """

    name: str = "qstate_swap_quote"
    description: str = (
        "Get a best-price token swap quote and an unsigned transaction for the taker's own wallet "
        "to sign (EVM chains, Solana, cross-chain incl. BTC). Includes Tensorust's 0.85% "
        "integrator fee, itemised in the result. Never moves funds."
    )
    args_schema: type[BaseModel] = SwapQuoteInput

    def _body(self, **kwargs: Any) -> dict[str, Any]:
        return {
            k: v
            for k, v in kwargs.items()
            if v is not None and k != "run_manager" and not (k == "source" and v == "best")
        }

    def _run(self, run_manager: CallbackManagerForToolRun | None = None, **kwargs: Any) -> str:
        return _dump(self.client.post("/api/swap/quote", self._body(**kwargs)))

    async def _arun(
        self, run_manager: AsyncCallbackManagerForToolRun | None = None, **kwargs: Any
    ) -> str:
        return _dump(await self.client.apost("/api/swap/quote", self._body(**kwargs)))


class SwapReceiptInput(BaseModel):
    """Input for QstateSwapReceipt."""

    chain: Chain = Field(description="Chain the swap was sent on.")
    tx_hash: str = Field(
        description="EVM transaction hash, Solana signature, or CoW order uid of the swap."
    )
    quote_id: str | None = Field(default=None, description="quote_id from QstateSwapQuote.")


class QstateSwapReceipt(_QstateTool):
    """Free post-quantum notary receipt for a swap executed from a qstate quote.

    Invocation:
        ```python
        from langchain_tensorust import QstateSwapReceipt

        QstateSwapReceipt().invoke({"chain": "base", "tx_hash": "0x...", "quote_id": "qs_..."})
        ```
    """

    name: str = "qstate_swap_receipt"
    description: str = (
        "After a swap from qstate_swap_quote is sent, get a free notary receipt of the executed "
        "transaction (read from the chain) signed with ML-DSA-87 and SLH-DSA."
    )
    args_schema: type[BaseModel] = SwapReceiptInput

    def _body(self, **kwargs: Any) -> dict[str, Any]:
        chain, ref = kwargs["chain"], str(kwargs["tx_hash"]).strip()
        body: dict[str, Any] = {"chain": chain}
        if chain == "solana":
            body["signature"] = ref
        else:
            ref = "0x" + ref.removeprefix("0x").lower()
            body["order_uid" if len(ref) > 66 else "tx_hash"] = ref
        if kwargs.get("quote_id"):
            body["quote_id"] = kwargs["quote_id"]
        return body

    def _run(self, run_manager: CallbackManagerForToolRun | None = None, **kwargs: Any) -> str:
        return _dump(self.client.post("/api/swap/receipt", self._body(**kwargs)))

    async def _arun(
        self, run_manager: AsyncCallbackManagerForToolRun | None = None, **kwargs: Any
    ) -> str:
        return _dump(await self.client.apost("/api/swap/receipt", self._body(**kwargs)))


_QSTATE_TOOLS = (
    QstateNotarize,
    QstateNotarizeBatch,
    QstateVerifyReceipt,
    QstateSwapQuote,
    QstateSwapReceipt,
)


class QstateToolkit(BaseToolkit):
    """The five qstate tools sharing one client (wallet and payment cap).

    Instantiate:
        ```python
        from langchain_tensorust import QstateClient, QstateToolkit

        tools = QstateToolkit(client=QstateClient(max_payment_usdc="0.10")).get_tools()
        ```
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: QstateClient = Field(default_factory=QstateClient)

    def get_tools(self) -> list[BaseTool]:
        tools: list[BaseTool] = [cls(client=self.client) for cls in _QSTATE_TOOLS]
        return tools
