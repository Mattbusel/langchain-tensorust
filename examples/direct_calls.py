"""Call the Tensorust tools directly, no LLM needed. Runs keyless (free previews).

pip install langchain-tensorust
python examples/direct_calls.py
"""

import json

from langchain_tensorust import TensorustToolkit

tools = {tool.name: tool for tool in TensorustToolkit().get_tools()}

card = json.loads(tools["tensorust_lookup_organization"].invoke({"name": "Invitation Homes"}))
subsidiaries = card.get("links", {}).get("~SUBSIDIARY_OF", {}).get("count")
print(f"{card['name']}: {subsidiaries} subsidiaries on record, sources {card['sources']}")

marks = json.loads(tools["tensorust_lender_marks"].invoke({"company": "Pluralsight"}))
print(f"{marks['company']}: lowest lender mark {marks['lowest_mark']} ({marks['lowest_manager']})")

screen = json.loads(tools["tensorust_sanctions_screen"].invoke({"name": "Hikvision"}))
vendors = screen["restricted_vendor_lists"].get("by_vendor", {})
lists = sorted({name for v in vendors.values() for name in v.get("lists", [])})
rules = [flag["rule"] for flag in screen["restricted_vendor_lists"].get("flags", [])]
print(f"Hikvision: {screen['sanctions']['total']} OFAC match(es), lists {lists}, rules {rules}")
