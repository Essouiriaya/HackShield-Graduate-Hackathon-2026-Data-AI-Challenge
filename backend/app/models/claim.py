
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ClaimIncident(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: date
    location: str
    description: str
    estimated_amount_eur: float = Field(ge=0)


class ClaimPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: str
    coverage: str
    deductible_eur: float = Field(ge=0)


class ClaimAttachment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["image", "pdf"]
    path: str


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    domain: Literal["auto"]
    declared_at: datetime

    incident: ClaimIncident
    policy: ClaimPolicy

    attachments: list[ClaimAttachment]
