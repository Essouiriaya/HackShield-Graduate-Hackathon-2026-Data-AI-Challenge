
from app.models.evidence import Evidence, EvidenceStore


def create_evidence_store(claim_id: str) -> EvidenceStore:

    return EvidenceStore(
        claim_id=claim_id,
        domain="auto",
        evidences=[],
        fraud={
            "score": 0.0,
            "signals": []
        },
        consistency={
            "status": "consistent",
            "issues": []
        }
    )


def add_evidence(
    store: EvidenceStore,
    evidence: Evidence
) -> EvidenceStore:
    """Add an evidence produced by an agent."""

    if any(
        item.evidence_id == evidence.evidence_id
        for item in store.evidences
    ):
        raise ValueError(
            f"Duplicate evidence ID: {evidence.evidence_id}"
        )

    store.evidences.append(evidence)

    return store


def export_evidence_store(store: EvidenceStore) -> dict:
    """Export the EvidenceStore as a JSON-compatible dictionary."""

    return store.model_dump(mode="json")
