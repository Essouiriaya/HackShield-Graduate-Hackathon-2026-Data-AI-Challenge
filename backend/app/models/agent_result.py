from typing import Literal
from pydantic import BaseModel, Field

from app.models.evidence import Evidence


class AgentResult(BaseModel):
    agent: Literal[
        "image_agent",
        "pdf_agent",
        "form_agent"
    ]

    status: Literal[
        "success",
        "partial",
        "error"
    ]

    evidences: list[Evidence] = Field(default_factory=list)

    errors: list[str] = Field(default_factory=list)
