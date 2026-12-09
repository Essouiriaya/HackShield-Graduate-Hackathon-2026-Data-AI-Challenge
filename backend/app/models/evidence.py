
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class Evidence(BaseModel):
    
    model_config = ConfigDict(extra="allow")

    evidence_id: str = Field(
        pattern=r"^ev-[a-z0-9-]+$"
    )

    source_type: Literal[
        "form",
        "image",
        "pdf",
        "contract"
    ]

    source_ref: str | None = None

    claim: str

    confidence: float = Field(
        ge=0.0,
        le=1.0
    )

    attributes: dict = Field(default_factory=dict)


class FraudAnalysis(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    signals: list[str]


class ConsistencyAnalysis(BaseModel):
    status: Literal[
        "consistent",
        "ambiguous",
        "inconsistent"
    ]

    issues: list[str]


class EvidenceStore(BaseModel):
    """Central structure gathering all agent outputs."""

    model_config = ConfigDict(extra="allow")

    claim_id: str
    domain: Literal["auto"] = "auto"

    evidences: list[Evidence]

    fraud: FraudAnalysis

    consistency: ConsistencyAnalysis
