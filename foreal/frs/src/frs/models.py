from __future__ import annotations

from datetime import datetime
from typing import Annotated, List, Literal, Optional
from uuid import UUID

from pydantic import AnyUrl, BaseModel, Field, field_validator


ZeroToOne = Annotated[float, Field(ge=0.0, le=1.0)]


class Condition(BaseModel):
    text: str
    likelihood: Optional[ZeroToOne] = None


class PredictedTime(BaseModel):
    when: Optional[datetime] = None
    horizon: Optional[str] = None

    @field_validator("horizon")
    @classmethod
    def _validate_iso8601_duration(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        # Accept week-based (PnW) or detailed duration PnYnMnDTnHnMnS
        import re

        if re.fullmatch(r"P\d+W", v):
            return v
        pattern = (
            r"^P(?!$)(?:"  # Starts with P, not empty
            r"(?:\d+Y)?(?:\d+M)?(?:\d+D)?"  # Date part
            r")(?:T(?:"  # Time part begins with T
            r"(?:\d+H)?(?:\d+M)?(?:\d+S)?"  # Hours, minutes, seconds
            r"))?$"
        )
        if re.fullmatch(pattern, v):
            return v
        raise ValueError("horizon must be an ISO 8601 duration (e.g., P2W, P3DT4H)")


class PredictedAttributes(BaseModel):
    actors: List[str] = Field(default_factory=list)
    locations: List[str] = Field(default_factory=list)
    outcome: Optional[str] = None
    consequences: List[str] = Field(default_factory=list)
    time: PredictedTime


class PredictedEvent(BaseModel):
    summary: str
    type: str
    canonical_event: Optional[str] = None


class Modality(BaseModel):
    marker: str  # e.g., "will", "likely", "might"
    confidence: Optional[ZeroToOne] = None


class FRSRecord(BaseModel):
    id: UUID
    source_url: AnyUrl
    source_title: str
    genre: Literal["news", "web", "social", "forecast_platform", "report"]
    source_credibility: ZeroToOne
    statement_timestamp: datetime
    predicted_event: PredictedEvent
    predicted_attributes: PredictedAttributes
    conditions: List[Condition] = Field(default_factory=list)
    rationale: Optional[str] = None
    modality: Modality
    extraction_confidence: ZeroToOne
    provenance: Optional[dict] = None
    ground_truth: Optional[Literal["Yes", "No"]] = None
    ground_truth_time: Optional[datetime] = None
    
    class EvidenceItem(BaseModel):
        url: AnyUrl
        title: Optional[str] = None
        published: Optional[datetime] = None
        source_domain: Optional[str] = None
        summary: Optional[str] = None
        summary_llm: Optional[str] = None

    evidence: List[EvidenceItem] = Field(default_factory=list)

# Convenient alias for external imports
FRS = FRSRecord

__all__ = [
    "FRS",
    "FRSRecord",
    "PredictedEvent",
    "PredictedAttributes",
    "PredictedTime",
    "Condition",
    "Modality",
]
