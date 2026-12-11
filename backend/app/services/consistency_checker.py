
from app.models.claim import Claim
from app.models.evidence import (
    ConsistencyAnalysis,
    EvidenceStore
)


def check_consistency(
    claim: Claim,
    store: EvidenceStore
) -> ConsistencyAnalysis:

    issues = []

    pdf_amounts = []
    pdf_dates = []

    for evidence in store.evidences:

        attributes = evidence.attributes or {}

        if evidence.source_type == "pdf":

            amount = attributes.get("amount_eur")

            if isinstance(amount, (int, float)):
                pdf_amounts.append(
                    (float(amount), evidence.evidence_id)
                )

            document_date = attributes.get("document_date")

            if isinstance(document_date, str):
                pdf_dates.append(
                    (document_date, evidence.evidence_id)
                )

    # Compare declared amount with document amount.

    declared_amount = float(
        claim.incident.estimated_amount_eur
    )

    for amount, evidence_id in pdf_amounts:

        if abs(amount - declared_amount) > 0.01:

            issues.append(
                f"Declared amount ({declared_amount:.2f} EUR) "
                f"differs from extracted amount "
                f"({amount:.2f} EUR), evidence: {evidence_id}."
            )

    # Compare incident date with extracted document date.

    declared_date = claim.incident.date.isoformat()

    for date_value, evidence_id in pdf_dates:

        if date_value[:10] != declared_date:

            issues.append(
                f"Declared incident date ({declared_date}) "
                f"differs from extracted date "
                f"({date_value}), evidence: {evidence_id}."
            )

    # No evidence means insufficient information.

    if not store.evidences:

        return ConsistencyAnalysis(
            status="ambiguous",
            issues=[
                "No evidence available for consistency analysis."
            ]
        )

    if issues:

        return ConsistencyAnalysis(
            status="inconsistent",
            issues=issues
        )

    # Evidence exists but no comparable extracted fields.

    if not pdf_amounts and not pdf_dates:

        return ConsistencyAnalysis(
            status="ambiguous",
            issues=[
                "Available evidence is insufficient "
                "to confirm all declared information."
            ]
        )

    return ConsistencyAnalysis(
        status="consistent",
        issues=[]
    )
