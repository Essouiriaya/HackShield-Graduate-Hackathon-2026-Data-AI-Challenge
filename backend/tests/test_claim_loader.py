
from app.services.claim_loader import load_sample_claim


def test_load_sample_claim_and_attachments():
    claim, attachment_paths = load_sample_claim()

    assert claim.claim_id == "CLM-DEMO-001"
    assert len(attachment_paths) == 4

    assert all(path.is_file() for path in attachment_paths)

    filenames = {path.name for path in attachment_paths}

    assert "damage-left-side.svg" in filenames
    assert "damage-front-bumper.svg" in filenames
    assert "damage-rear-view.svg" in filenames
    assert "repair-estimate.txt" in filenames
