from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AnyUrl, BaseModel, Field

ZeroToOne = Annotated[float, Field(ge=0.0, le=1.0)]


class Condition(BaseModel):
    text: str
    likelihood: ZeroToOne | None = None


class PredictedTime(BaseModel):
    when: datetime | None = None
    horizon: str | None = None  # ISO8601 duration string


class PredictedAttributes(BaseModel):
    actors: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    outcome: str | None = None
    consequences: list[str] = Field(default_factory=list)
    time: PredictedTime


class PredictedEvent(BaseModel):
    summary: str
    type: str
    canonical_event: str | None = None


class Modality(BaseModel):
    marker: Literal[
        "will",
        "likely",
        "may",
        "might",
        "plans_to",
        "aims_to",
        "expects",
        "hopes_to",
        "announces",
    ]
    confidence: ZeroToOne | None = None


class Provenance(BaseModel):
    code_commit: str
    input_hashes: list[str]
    component_versions: dict[str, str]


class FRSRecord(BaseModel):
    id: UUID
    source_url: AnyUrl
    source_title: str
    genre: Literal["news", "web", "social", "forecast_platform", "report"]
    source_credibility: ZeroToOne
    statement_timestamp: datetime
    doc_published: datetime | None = None
    predicted_event: PredictedEvent
    predicted_attributes: PredictedAttributes
    conditions: list[Condition] = Field(default_factory=list)
    rationale: str | None = None
    modality: Modality
    extraction_confidence: ZeroToOne
    method_tags: list[str] = Field(default_factory=list)
    provenance: Provenance


# Convenient alias
FRS = FRSRecord

__all__ = [
    "FRS",
    "FRSRecord",
    "PredictedEvent",
    "PredictedAttributes",
    "PredictedTime",
    "Condition",
    "Modality",
    "Provenance",
]
