
import json
from pathlib import Path

from app.models.claim import Claim


def test_load_sample_claim():
    claim_path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "sample-claim"
        / "claim.json"
    )

    with claim_path.open(encoding="utf-8") as file:
        data = json.load(file)

    claim = Claim.model_validate(data)

    assert claim.claim_id == "CLM-DEMO-001"
    assert claim.domain == "auto"

    assert claim.incident.date.isoformat() == "2026-11-17"
    assert claim.incident.estimated_amount_eur == 1850

    assert claim.policy.policy_id == "POL-SYN-001"
    assert claim.policy.deductible_eur == 300

    assert len(claim.attachments) == 4
    assert all(
        attachment.type in ["image", "pdf"]
        for attachment in claim.attachments
    )
