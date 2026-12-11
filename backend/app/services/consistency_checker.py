
import re

from app.models.claim import Claim
from app.models.evidence import (
    ConsistencyAnalysis,
    EvidenceStore
)


def extract_amount(value: str):
    """Extract a numeric amount and currency from text."""

    match = re.search(
        r"(\d+(?:[.,]\d{1,2})?)\s*(EUR|€|USD|\$|MAD)?",
        value,
        re.IGNORECASE
    )

    if not match:
        return None, None

    amount = float(match.group(1).replace(",", "."))
    currency = match.group(2)

    if currency:
        currency = currency.upper()
        if currency == "€":
            currency = "EUR"
        elif currency == "$":
            currency = "USD"

    return amount, currency


def check_consistency(
    claim: Claim,
    store: EvidenceStore
) -> ConsistencyAnalysis:

    issues = []
    comparable_amounts = []

    declared_amount = float(
        claim.incident.estimated_amount_eur
    )

    for evidence in store.evidences:

        if evidence.source_type != "pdf":
            continue

        attributes = evidence.attributes or {}
        label = str(attributes.get("label", "")).lower()

        # Only compare entities explicitly classified as repair costs.
        if label != "repair cost":
            continue

        amount, currency = extract_amount(evidence.claim)

        if amount is None:
            continue

        # The claim amount is expressed in EUR.
        if currency not in (None, "EUR"):
            continue

        comparable_amounts.append(evidence)

        if abs(amount - declared_amount) > 0.01:
            issues.append(
                f"Declared amount ({declared_amount:.2f} EUR) "
                f"differs from extracted repair cost "
                f"({amount:.2f} EUR). "
                f"Source: {evidence.source_ref}, "
                f"evidence: {evidence.evidence_id}. "
                f"Manual verification is recommended."
            )

    if issues:
        return ConsistencyAnalysis(
            status="inconsistent",
            issues=issues
        )

    if not comparable_amounts:
        return ConsistencyAnalysis(
            status="ambiguous",
            issues=[
                "No comparable repair cost was extracted "
                "from the available PDF evidence."
            ]
        )

    return ConsistencyAnalysis(
        status="consistent",
        issues=[]
    )
