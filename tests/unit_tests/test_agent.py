"""The toolkit inside a real create_agent loop (scripted model, fake endpoint)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from langchain_tensorust import TensorustToolkit

from .conftest import FakeEndpoint

create_agent = pytest.importorskip("langchain.agents").create_agent


class _Scripted(BaseChatModel):
    replies: list[AIMessage]
    bound: list[str] = []
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        message = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        self.bound = [t.name for t in tools if isinstance(t, BaseTool)]
        return self  # type: ignore[return-value]


def test_agent_calls_tensorust_tools(endpoint: FakeEndpoint) -> None:
    model = _Scripted(
        replies=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "tensorust_lender_marks",
                        "args": {"company": "Pluralsight"},
                        "id": "c1",
                        "type": "tool_call",
                    },
                    {
                        "name": "tensorust_lookup_organization",
                        "args": {"name": ""},
                        "id": "c2",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="Lenders mark it at 0.808."),
        ]
    )
    agent = create_agent(model, tools=TensorustToolkit().get_tools())
    result = agent.invoke({"messages": [("user", "How do lenders mark Pluralsight?")]})

    assert len(model.bound) == 7
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert json.loads(str(tool_messages[0].content))["tool"] == "lender_marks"
    # bad input goes back to the model as text; the run does not crash
    assert tool_messages[1].content == "An organization name is required."
    assert endpoint.calls == [("lender_marks", {"name": "Pluralsight"})]
    assert result["messages"][-1].content == "Lenders mark it at 0.808."
