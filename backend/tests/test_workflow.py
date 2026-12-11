
from pathlib import Path
import json

from app.models.evidence import Evidence
from app.orchestrator.workflow import WorkflowOrchestrator
from app.services.claim_loader import (
    LoadedClaim,
    InvalidClaimError,
    load_sample_claim,
    load_claim_file
)


class DummyImageAgent:

    def analyze_claim(self, claim, base_dir):

        return {
            "agent": "image_agent",
            "status": "success",
            "needs_human_review": False,
            "analyses": [],
            "evidences": [],
            "errors": []
        }


def test_workflow_runs_without_pdf_and_form_agents():

    claim, attachments = load_sample_claim()

    claim_dir = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "sample-claim"
    )

    loaded = LoadedClaim(
        claim=claim,
        claim_dir=claim_dir,
        claim_file=claim_dir / "claim.json",
        attachments=attachments
    )

    orchestrator = WorkflowOrchestrator(
        image_agent=DummyImageAgent()
    )

    result = orchestrator.run_loaded(loaded)

    assert result["claim_id"] == "CLM-DEMO-001"

    assert result["summary"]["evidences_collected"] >= 7

    assert result["evidence_store"]["domain"] == "auto"

    assert result["status"] in {
        "partial",
        "needs_human_review",
        "completed"
    }


def test_consistency_checker_detects_amount_mismatch():

    from app.services.consistency_checker import check_consistency
    from app.services.evidence_store import create_evidence_store, add_evidence

    claim, _ = load_sample_claim()

    store = create_evidence_store(
        claim.claim_id
    )

    evidence = Evidence(
        evidence_id="ev-pdf-test-amount",
        source_type="pdf",
        source_ref="repair-estimate.pdf",
        claim="Extracted amount: 2000 EUR",
        confidence=0.95,
        attributes={
            "amount_eur": 2000
        }
    )

    add_evidence(store, evidence)

    result = check_consistency(
        claim,
        store
    )

    assert result.status == "inconsistent"
    assert len(result.issues) > 0


def test_claim_loader_rejects_path_traversal(tmp_path):

    claim_data = {
        "claim_id": "CLM-TRAVERSAL",
        "domain": "auto",
        "declared_at": "2026-11-18T09:30:00Z",
        "incident": {
            "date": "2026-11-17",
            "location": "Test location",
            "description": "Test incident",
            "estimated_amount_eur": 100
        },
        "policy": {
            "policy_id": "POL-001",
            "coverage": "collision",
            "deductible_eur": 0
        },
        "attachments": [
            {
                "type": "image",
                "path": "../outside.png"
            }
        ]
    }

    claim_file = tmp_path / "claim.json"

    claim_file.write_text(
        json.dumps(claim_data),
        encoding="utf-8"
    )

    try:

        load_claim_file(claim_file)

        assert False, "Path traversal should be rejected"

    except InvalidClaimError:

        assert True
