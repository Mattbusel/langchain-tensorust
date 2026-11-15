"""LangChain tools for the Tensorust Ontology: ownership, private credit and compliance lookups."""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field

from langchain_tensorust._client import TensorustAPIWrapper, merge_screen


class _TensorustTool(BaseTool):
    """Shared plumbing: one Tensorust tool call per invocation, sync and async."""

    api_wrapper: TensorustAPIWrapper = Field(default_factory=TensorustAPIWrapper)
    """Client for the Tensorust endpoint. Reads TENSORUST_API_KEY / TENSORUST_API_URL."""

    handle_tool_error: bool = True
    """Return Tensorust errors (bad input, 401, 429) to the agent as text instead of raising."""

    #: Name of the remote tool this class calls.
    remote_tool: str = ""

    def _arguments(self, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError

    def _run(self, run_manager: CallbackManagerForToolRun | None = None, **kwargs: Any) -> str:
        return self.api_wrapper.call(self.remote_tool, self._arguments(**kwargs))

    async def _arun(
        self, run_manager: AsyncCallbackManagerForToolRun | None = None, **kwargs: Any
    ) -> str:
        return await self.api_wrapper.acall(self.remote_tool, self._arguments(**kwargs))


def _required(value: str | None, what: str) -> str:
    value = (value or "").strip()
    if not value:
        raise ToolException(f"{what} is required.")
    return value


class OrganizationInput(BaseModel):
    """Input for TensorustLookupOrganization."""

    name: str = Field(
        description="Organization name, e.g. 'Invitation Homes' or 'Lockheed Martin'."
    )


class TensorustLookupOrganization(_TensorustTool):
    """Find out who owns or controls a US company or organization.

    Resolves a name to its legal entity or control group and returns its data sources, linked
    objects by type (subsidiaries, parent, homes owned, FCC licenses, federal awards, lobbying)
    and the federal rules that apply to it, with other close name matches.

    Setup:
        ```bash
        pip install -U langchain-tensorust
        export TENSORUST_API_KEY="tdk_..."  # optional: without it you get the free preview
        ```

    Invocation:
        ```python
        from langchain_tensorust import TensorustLookupOrganization

        tool = TensorustLookupOrganization()
        tool.invoke({"name": "Invitation Homes"})
        ```
    """

    name: str = "tensorust_lookup_organization"
    description: str = (
        "Look up who owns or controls a US company or organization from public records "
        "(SEC subsidiary lists, state business registries, county property rolls, FCC, "
        "federal awards). Input: the organization name. Returns JSON with the parent or "
        "control group, linked subsidiaries, homes, licenses and awards, and the federal "
        "rules that apply to it."
    )
    args_schema: type[BaseModel] = OrganizationInput
    remote_tool: str = "lookup_organization"

    def _arguments(self, **kwargs: Any) -> dict[str, Any]:
        return self.api_wrapper.with_full(
            {"name": _required(kwargs.get("name"), "An organization name")}
        )


class HomeInput(BaseModel):
    """Input for TensorustWhoOwnsHome."""

    address: str = Field(description="Street address, e.g. '2746 Lofty Elm St'.")
    zip_code: str = Field(description="5-digit ZIP code, e.g. '77494'.")


class TensorustWhoOwnsHome(_TensorustTool):
    """Find the owner of record of a US single-family home and its parent control group.

    Coverage is entity-owned homes in 17 large counties (Houston, Dallas, Fort Worth,
    San Antonio, Austin, Phoenix, Las Vegas, Atlanta, Tampa, Orlando, Jacksonville,
    Charlotte, Memphis and others).

    Invocation:
        ```python
        from langchain_tensorust import TensorustWhoOwnsHome

        TensorustWhoOwnsHome().invoke({"address": "2746 Lofty Elm St", "zip_code": "77494"})
        ```
    """

    name: str = "tensorust_who_owns_home"
    description: str = (
        "Find the owner of record of a US single-family home by street address and ZIP, and, "
        "when the owner is a company, its parent control group, how many homes the group holds "
        "and whether it counts as a large institutional investor (350+ homes)."
    )
    args_schema: type[BaseModel] = HomeInput
    remote_tool: str = "who_owns_home"

    def _arguments(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "address": _required(kwargs.get("address"), "A street address"),
            "zip": _required(kwargs.get("zip_code"), "A ZIP code"),
        }


class CompanyInput(BaseModel):
    """Input for the private credit tools."""

    company: str = Field(description="Company name, e.g. 'Pluralsight'.")


class TensorustLenderMarks(_TensorustTool):
    """See what private credit lenders (BDCs) say a company's first-lien loan is worth.

    Returns the fair value each BDC fund holding the loan reported in its latest 10-Q, as a
    share of par, with the manager and the gap between the lowest and highest mark.

    Invocation:
        ```python
        from langchain_tensorust import TensorustLenderMarks

        TensorustLenderMarks().invoke({"company": "Pluralsight"})
        ```
    """

    name: str = "tensorust_lender_marks"
    description: str = (
        "Get what private credit lenders (BDC funds such as Ares, Blue Owl, Golub) marked a "
        "private company's first-lien loan at in their latest 10-Q filings, as a share of par, "
        "and how far the lenders disagree. A low or widely split mark is an early sign of "
        "credit stress. Input: the borrower's name."
    )
    args_schema: type[BaseModel] = CompanyInput
    remote_tool: str = "lender_marks"

    def _arguments(self, **kwargs: Any) -> dict[str, Any]:
        return self.api_wrapper.with_full(
            {"name": _required(kwargs.get("company"), "A company name")}
        )


class ContractorInput(BaseModel):
    """Input for TensorustContractorCredit."""

    company: str = Field(
        description="Contractor name, 12-character UEI or 9-digit EIN, e.g. 'Peraton'."
    )


class TensorustContractorCredit(_TensorustTool):
    """Check the credit health of a US federal contractor financed by private credit.

    Invocation:
        ```python
        from langchain_tensorust import TensorustContractorCredit

        TensorustContractorCredit().invoke({"company": "Peraton"})
        ```
    """

    name: str = "tensorust_contractor_credit"
    description: str = (
        "Check the credit health of a US federal contractor: its federal obligations by agency, "
        "what each private credit lender marks its loan at and how the mark moved, its "
        "headcount trend and stress signals. Input: contractor name, UEI or EIN."
    )
    args_schema: type[BaseModel] = ContractorInput
    remote_tool: str = "contractor_credit"

    def _arguments(self, **kwargs: Any) -> dict[str, Any]:
        return self.api_wrapper.with_full(
            {"name": _required(kwargs.get("company"), "A contractor name")}
        )


class ScreenInput(BaseModel):
    """Input for TensorustSanctionsScreen."""

    name: str = Field(description="Company or vendor name, e.g. 'Hikvision'.")


class TensorustSanctionsScreen(_TensorustTool):
    """Screen a company or vendor name against OFAC and the US restricted-vendor lists.

    Checks OFAC sanctions and the DoD 1260H, Section 889, FCC Covered List, UFLPA and
    BIOSECURE lists, and returns each hit with the rule and citation. A screen is a starting
    point for review, not a legal determination.

    Invocation:
        ```python
        from langchain_tensorust import TensorustSanctionsScreen

        TensorustSanctionsScreen().invoke({"name": "Hikvision"})
        ```
    """

    name: str = "tensorust_sanctions_screen"
    description: str = (
        "Screen a company or vendor name against the OFAC sanctions lists and the US "
        "restricted-vendor lists (DoD 1260H, Section 889, FCC Covered List, UFLPA, BIOSECURE). "
        "Returns JSON with each match, the rule it triggers and the citation."
    )
    args_schema: type[BaseModel] = ScreenInput
    remote_tool: str = "query_ontology"

    @staticmethod
    def _screen_args(name: str) -> tuple[dict[str, Any], dict[str, Any]]:
        return {"name": name, "type": "Sanction", "limit": 10}, {"lines": [{"vendor": name}]}

    def _run(self, run_manager: CallbackManagerForToolRun | None = None, **kwargs: Any) -> str:
        name = _required(kwargs.get("name"), "A company or vendor name")
        sanctions_args, vendor_args = self._screen_args(name)
        sanctions = self.api_wrapper.call("query_ontology", sanctions_args)
        vendors = self.api_wrapper.call("exposure_screen_purchases", vendor_args)
        return merge_screen(name, sanctions, vendors)

    async def _arun(
        self, run_manager: AsyncCallbackManagerForToolRun | None = None, **kwargs: Any
    ) -> str:
        name = _required(kwargs.get("name"), "A company or vendor name")
        sanctions_args, vendor_args = self._screen_args(name)
        sanctions = await self.api_wrapper.acall("query_ontology", sanctions_args)
        vendors = await self.api_wrapper.acall("exposure_screen_purchases", vendor_args)
        return merge_screen(name, sanctions, vendors)


class IDROfferInput(BaseModel):
    """Input for TensorustIDROffer."""

    code: str = Field(description="CPT or HCPCS code, e.g. '99284'.")
    payer: str | None = Field(
        default=None, description="Payer email domain or common name, e.g. 'uhc.com' or 'Aetna'."
    )
    state: str | None = Field(default=None, description="Two-letter state of service, e.g. 'TX'.")
    qpa: float | None = Field(
        default=None,
        description="Qualifying payment amount in dollars, to get the band in dollars.",
    )


class TensorustIDROffer(_TensorustTool):
    """No Surprises Act arbitration (federal IDR) outcomes for a billing code.

    Invocation:
        ```python
        from langchain_tensorust import TensorustIDROffer

        TensorustIDROffer().invoke({"code": "99284", "payer": "uhc.com", "state": "TX"})
        ```
    """

    name: str = "tensorust_idr_offer"
    description: str = (
        "Look up federal No Surprises Act arbitration (IDR) outcomes from the CMS public use "
        "file: for a CPT/HCPCS code, payer and state, how many disputes were decided, how often "
        "the provider won and which offer band (as multiples of the QPA) won."
    )
    args_schema: type[BaseModel] = IDROfferInput
    remote_tool: str = "idr_offer"

    def _arguments(self, **kwargs: Any) -> dict[str, Any]:
        arguments: dict[str, Any] = {"code": _required(kwargs.get("code"), "A CPT or HCPCS code")}
        payer = (kwargs.get("payer") or "").strip()
        state = (kwargs.get("state") or "").strip()
        if payer:
            arguments["payer"] = payer
        if state:
            arguments["state"] = state.upper()
        if kwargs.get("qpa") is not None:
            arguments["qpa"] = kwargs["qpa"]
        return arguments


class DatasetSearchInput(BaseModel):
    """Input for TensorustDatasetSearch."""

    query: str = Field(
        description="Words to match, e.g. 'going concern', 'E-Rate', 'BDC non-accrual'."
    )
    limit: int = Field(default=10, ge=1, le=50, description="Maximum datasets to return.")


class TensorustDatasetSearch(_TensorustTool):
    """Search the Tensorust catalog of entity-level datasets built from public records.

    Invocation:
        ```python
        from langchain_tensorust import TensorustDatasetSearch

        TensorustDatasetSearch().invoke({"query": "BDC non-accrual"})
        ```
    """

    name: str = "tensorust_dataset_search"
    description: str = (
        "Search a catalog of entity-level datasets built from US public records (SEC, "
        "USAspending, FCC, CMS, EPA, DOL, county rolls): money owed, at risk, unclaimed or "
        "about to expire, one row per organization. Returns each dataset's name, row count, "
        "page and free sample CSV link."
    )
    args_schema: type[BaseModel] = DatasetSearchInput
    remote_tool: str = "list_datasets"

    def _arguments(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "query": _required(kwargs.get("query"), "A search query"),
            "limit": int(kwargs.get("limit") or 10),
        }
