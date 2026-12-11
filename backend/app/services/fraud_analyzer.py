
from app.models.claim import Claim
from app.models.evidence import (
    EvidenceStore,
    FraudAnalysis
)


def analyze_fraud_signals(
    claim: Claim,
    store: EvidenceStore
) -> FraudAnalysis:

    signals = []
    score = 0.0

    # No collected evidence.

    if not store.evidences:

        signals.append(
            "No usable evidence was collected."
        )

        score += 0.10

    # Low-confidence evidence.

    low_confidence = [
        evidence
        for evidence in store.evidences
        if evidence.confidence < 0.50
    ]

    if low_confidence:

        signals.append(
            f"{len(low_confidence)} evidence item(s) "
            "have confidence below 0.50."
        )

        score += min(
            0.20,
            0.05 * len(low_confidence)
        )

    # Repeated source references.

    source_refs = {}

    for evidence in store.evidences:

        if evidence.source_ref:

            source_refs[evidence.source_ref] = (
                source_refs.get(evidence.source_ref, 0) + 1
            )

    repeated_sources = [
        ref
        for ref, count in source_refs.items()
        if count > 1
    ]

    if repeated_sources:

        signals.append(
            "Multiple evidence items reference "
            "the same source attachment."
        )

        score += 0.10

    # Consistency issues.

    if store.consistency.status == "inconsistent":

        signals.append(
            "Document inconsistencies require investigation."
        )

        score += 0.25

    elif store.consistency.status == "ambiguous":

        signals.append(
            "Available information is insufficient "
            "to fully verify the claim."
        )

        score += 0.05

    # Agent review requests.

    for evidence in store.evidences:

        attributes = evidence.attributes or {}

        if attributes.get("needs_human_review") is True:

            signals.append(
                "At least one evidence item requires human review."
            )

            score += 0.05
            break

    return FraudAnalysis(
        score=min(round(score, 3), 1.0),
        signals=signals
    )
