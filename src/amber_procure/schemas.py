"""Shared data formats for every Amber Procure specialist.

Every specialist returns an `AgentResult` envelope. Inside it, every finding carries
`SourceRef`s pointing at the exact document / page / line / row it came from, plus a
confidence score. One specialist's output is designed to be another's input
(e.g. BidLevelingResult.recommendation.vendor -> which submittal to check ->
which PO line to watch for delivery risk).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

SCHEMA_VERSION = "amber-procure/1.0"


class SourceRef(BaseModel):
    """Where a fact came from. `verified` is set by code, never by the LLM: it is
    True only if `quote` was found in the source document."""

    doc_id: str = Field(description="Document identifier (file name)")
    locator: str = Field(description="Human-readable position, e.g. 'page 1, line 14' or 'row 5'")
    page: Optional[int] = None
    line: Optional[int] = None
    row: Optional[int] = None
    quote: str = Field(default="", description="Verbatim text from the source")
    verified: bool = Field(default=False, description="Quote located in source by code")


class ReviewFlag(BaseModel):
    code: str
    message: str
    severity: Literal["info", "warning", "critical"] = "warning"
    refs: list[SourceRef] = Field(default_factory=list)


class RunStats(BaseModel):
    provider: str
    model: str
    llm_calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    est_cost_usd: float = Field(0.0, description="Paid-tier equivalent cost; free tier = $0")


class AgentResult(BaseModel):
    """Envelope returned by every specialist."""

    schema_version: str = SCHEMA_VERSION
    agent: str
    run_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    confidence: float = Field(ge=0, le=1, description="Overall confidence in this result")
    needs_human_review: bool
    review_reasons: list[str] = Field(default_factory=list)
    flags: list[ReviewFlag] = Field(default_factory=list)
    stats: Optional[RunStats] = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- bid leveling


ScopeStatus = Literal["included", "excluded", "optional_adder", "not_mentioned", "unverified"]


class ScopeCell(BaseModel):
    scope_id: str
    status: ScopeStatus
    price: Optional[float] = Field(None, description="Separately stated price for this item, if any")
    adjustment: Optional[float] = Field(None, description="Amount added to level this bid (None = unknown)")
    adjustment_basis: str = ""
    note: str = ""
    refs: list[SourceRef] = Field(default_factory=list)


class Qualification(BaseModel):
    text: str
    category: str
    risk: Literal["low", "medium", "high"]
    refs: list[SourceRef] = Field(default_factory=list)


class LeveledBid(BaseModel):
    vendor: str
    doc_id: str
    base_price: Optional[float]
    currency: str = "USD"
    leveled_total: Optional[float]
    leveling_complete: bool
    lead_time_weeks_min: Optional[float] = None
    lead_time_weeks_max: Optional[float] = None
    meets_schedule: Optional[bool] = None
    valid_until: Optional[str] = None
    scope: list[ScopeCell]
    qualifications: list[Qualification] = Field(default_factory=list)
    refs: list[SourceRef] = Field(default_factory=list)
    extraction_confidence: float = 0.0
    rank: Optional[int] = None


class AwardRecommendation(BaseModel):
    vendor: Optional[str]
    doc_id: Optional[str]
    leveled_total: Optional[float]
    reasons: list[str]
    runner_up: Optional[str] = None
    margin_pct: Optional[float] = None
    provisional: bool = False
    confidence: float


# --------------------------------------------------------------------------- spec compliance


ComplianceStatus = Literal["complies", "deviates", "missing", "unclear"]


class Requirement(BaseModel):
    req_id: str
    section: str
    parameter: str
    text: str
    operator: Literal[">=", "<=", "=", "in", "present"] = "present"
    value: Optional[float] = None
    unit: Optional[str] = None
    value_text: Optional[str] = None
    criticality: Literal["critical", "major", "minor"] = "major"
    refs: list[SourceRef] = Field(default_factory=list)


class ComplianceItem(BaseModel):
    req_id: str
    section: str
    parameter: str
    requirement: str
    status: ComplianceStatus
    criticality: str
    submitted_value: Optional[str] = None
    explanation: str
    numeric_check: Optional[str] = Field(None, description="Result of the code-side unit-aware comparison")
    confidence: float
    spec_refs: list[SourceRef] = Field(default_factory=list)
    submittal_refs: list[SourceRef] = Field(default_factory=list)
    reviewer_comment: Optional[str] = None


# --------------------------------------------------------------------------- delivery risk


class RiskItem(BaseModel):
    rank: int
    equipment_tag: str
    item: str
    vendor: str
    po_number: str
    need_on_site: Optional[str]
    projected_arrival: Optional[str]
    arrival_range: Optional[tuple[str, str]] = None
    slack_days: Optional[int]
    total_float_days: Optional[int]
    on_critical_path: bool
    risk_score: int = Field(ge=0, le=100)
    risk_level: Literal["critical", "high", "medium", "low"]
    drivers: list[str]
    recommended_actions: list[str]
    confidence: float
    refs: list[SourceRef] = Field(default_factory=list)
