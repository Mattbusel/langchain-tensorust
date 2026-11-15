"""A small KYB / counterparty agent on LangChain v1 with the Tensorust tools.

pip install langchain-tensorust langchain-anthropic
export ANTHROPIC_API_KEY=...
export TENSORUST_API_KEY=tdk_...   # optional: full records instead of previews
python examples/kyb_agent.py "Peraton"
"""

import sys

from langchain.agents import create_agent

from langchain_tensorust import TensorustToolkit

company = sys.argv[1] if len(sys.argv) > 1 else "Peraton"

agent = create_agent(
    "anthropic:claude-sonnet-4-6",
    tools=TensorustToolkit().get_tools(),
    system_prompt=(
        "You are a counterparty analyst. Use the Tensorust tools to find who controls the "
        "company, whether it is on a sanctions or restricted-vendor list, and what its private "
        "credit lenders mark its loan at. Cite the numbers the tools return. A screen is a "
        "starting point for review, not a legal determination."
    ),
)

result = agent.invoke({"messages": [("user", f"Run a counterparty check on {company}.")]})
print(result["messages"][-1].content)
