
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
            "status": "ambiguous",
            "issues": [
                "Consistency analysis not performed yet."
            ]
        }
    )


def add_evidence(
    store: EvidenceStore,
    evidence: Evidence
) -> EvidenceStore:

    existing_ids = {
        item.evidence_id
        for item in store.evidences
    }

    if evidence.evidence_id in existing_ids:
        raise ValueError(
            f"Duplicate evidence ID: {evidence.evidence_id}"
        )

    store.evidences.append(evidence)

    return store


def add_many(
    store: EvidenceStore,
    evidences: list[Evidence]
) -> list[str]:

    errors = []

    for evidence in evidences:
        try:
            add_evidence(store, evidence)

        except ValueError as exc:
            errors.append(str(exc))

    return errors


def export_evidence_store(
    store: EvidenceStore
) -> dict:

    return store.model_dump(mode="json")
