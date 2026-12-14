"""TensorustApiToolkit: the paid-API tools from the tensorust SDK, without the network."""

from __future__ import annotations

import json
from typing import Any

from tensorust.prices import Prices
from tensorust.tools import Toolbox

from langchain_tensorust import API_TOOL_NAMES, TensorustApiToolkit


class Recorder:
    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.urls: list[str] = []

    def __call__(
        self, method: str, url: str, headers: Any, body: Any, timeout: float
    ) -> tuple[int, bytes]:
        self.urls.append(url)
        return 200, json.dumps(self.payload).encode()


def test_all_tools_listed() -> None:
    names = [t.name for t in TensorustApiToolkit().get_tools()]
    assert tuple(names) == API_TOOL_NAMES


def test_filter_by_product_and_invoke() -> None:
    rec = Recorder({"provider": "openai", "model": "gpt-4o", "input": 2.5})
    tk = TensorustApiToolkit(
        products=["prices"], toolbox=Toolbox(prices=Prices("k", transport=rec))
    )
    tools = {t.name: t for t in tk.get_tools()}
    assert set(tools) == {
        "tensorust_llm_price",
        "tensorust_llm_price_search",
        "tensorust_llm_price_changes",
    }
    out = json.loads(tools["tensorust_llm_price"].invoke({"provider": "openai", "model": "gpt-4o"}))
    assert out["input"] == 2.5
    assert rec.urls == ["https://prices.tensorust.com/v1/prices/openai/gpt-4o"]
