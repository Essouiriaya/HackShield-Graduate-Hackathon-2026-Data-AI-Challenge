
import json
from pathlib import Path

from app.models.claim import Claim


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_sample_claim() -> tuple[Claim, list[Path]]:
    """
    Load the sample claim and verify that all attachments exist.
    """

    sample_dir = PROJECT_ROOT / "data" / "sample-claim"
    claim_file = sample_dir / "claim.json"

    if not claim_file.is_file():
        raise FileNotFoundError(
            f"Claim file not found: {claim_file}"
        )

    with claim_file.open(encoding="utf-8") as file:
        data = json.load(file)

    claim = Claim.model_validate(data)

    attachment_paths = []

    for attachment in claim.attachments:
        file_path = (sample_dir / attachment.path).resolve()

        # Prevent paths from escaping the sample-claim directory.
        if not file_path.is_relative_to(sample_dir.resolve()):
            raise ValueError(
                f"Invalid attachment path: {attachment.path}"
            )

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Attachment not found: {attachment.path}"
            )

        attachment_paths.append(file_path)

    return claim, attachment_paths
