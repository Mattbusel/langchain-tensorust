"""Load every tool on the Tensorust MCP server (about 40) through langchain-mcp-adapters.

pip install "langchain-tensorust[mcp]"
python examples/all_mcp_tools.py
"""

import asyncio

from langchain_tensorust import TensorustToolkit


async def main() -> None:
    tools = await TensorustToolkit().aget_mcp_tools()
    print(f"{len(tools)} tools")
    for tool in tools:
        print(f"- {tool.name}: {tool.description.splitlines()[0][:90]}")
    rule = next(t for t in tools if t.name == "rule_coverage")
    print(await rule.ainvoke({}))


asyncio.run(main())
