
from pathlib import Path
import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.orchestrator.workflow import WorkflowOrchestrator
from app.services.claim_loader import (
    ClaimNotFoundError,
    InvalidClaimError,
    find_claim,
)
from app.agents.pdf_agent import PDFAgent
from app.agents.form_agent import FormAgent
from app.agents.image_agent import ImageAgent


logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="VeriClaim API",
    description="Automated automobile insurance claim analysis",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize workflow and register all three agents
orchestrator = WorkflowOrchestrator()

orchestrator.register_image_agent(ImageAgent())
orchestrator.register_pdf_agent(PDFAgent())
orchestrator.register_form_agent(FormAgent())


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "service": "VeriClaim API",
    }


@app.get("/claims/{claim_id}", tags=["Claims"])
def get_claim(claim_id: str):
    try:
        loaded = find_claim(claim_id)

        return {
            "claim": loaded.claim.model_dump(mode="json"),
            "attachments": [
                {
                    "path": attachment.path,
                    "exists": path.is_file(),
                }
                for attachment, path in zip(
                    loaded.claim.attachments,
                    loaded.attachments,
                )
            ],
        }

    except ClaimNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    except InvalidClaimError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/claims/{claim_id}/analyze", tags=["Analysis"])
def analyze_claim(claim_id: str):
    try:
        return orchestrator.run_claim(claim_id)

    except ClaimNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    except InvalidClaimError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/analyze/sample", tags=["Analysis"])
def analyze_sample():
    claim_file = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "sample-claim"
        / "claim.json"
    )

    try:
        return orchestrator.run_file(claim_file)

    except ClaimNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    except InvalidClaimError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
