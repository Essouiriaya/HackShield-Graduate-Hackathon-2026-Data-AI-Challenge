
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from app.models.claim import Claim


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


class ClaimNotFoundError(FileNotFoundError):
    pass


class InvalidClaimError(ValueError):
    pass


@dataclass
class LoadedClaim:
    claim: Claim
    claim_dir: Path
    claim_file: Path
    attachments: list[Path]


def _safe_child(base_dir: Path, relative_path: str) -> Path:
    base = base_dir.resolve()
    candidate = (base / relative_path).resolve()

    if not candidate.is_relative_to(base):
        raise InvalidClaimError(
            f"Attachment path escapes claim directory: {relative_path}"
        )

    return candidate


def load_claim_file(claim_file: str | Path) -> LoadedClaim:
    file_path = Path(claim_file).resolve()

    if not file_path.is_file():
        raise ClaimNotFoundError(
            f"Claim file not found: {file_path}"
        )

    try:
        data = json.loads(
            file_path.read_text(encoding="utf-8")
        )
        claim = Claim.model_validate(data)

    except (
        json.JSONDecodeError,
        UnicodeDecodeError,
        ValidationError,
        TypeError
    ) as exc:
        raise InvalidClaimError(
            f"Invalid claim file: {exc}"
        ) from exc

    claim_dir = file_path.parent.resolve()
    attachment_paths = []

    for attachment in claim.attachments:

        path = _safe_child(
            claim_dir,
            attachment.path
        )

        if not path.is_file():
            raise InvalidClaimError(
                f"Attachment not found: {attachment.path}"
            )

        suffix = path.suffix.lower()

        if attachment.type == "image":
            allowed = {
                ".jpg", ".jpeg", ".png",
                ".webp", ".bmp", ".svg"
            }

        else:
            allowed = {".pdf", ".txt"}

        if suffix not in allowed:
            raise InvalidClaimError(
                f"Unsupported attachment extension: {attachment.path}"
            )

        attachment_paths.append(path)

    return LoadedClaim(
        claim=claim,
        claim_dir=claim_dir,
        claim_file=file_path,
        attachments=attachment_paths
    )


def find_claim(
    claim_id: str,
    data_dir: str | Path = DEFAULT_DATA_DIR
) -> LoadedClaim:

    if (
        not claim_id
        or Path(claim_id).name != claim_id
        or claim_id in {".", ".."}
    ):
        raise InvalidClaimError("Invalid claim identifier.")

    directory = Path(data_dir).resolve()
    matches = []

    if directory.is_dir():

        for candidate in directory.glob("*/claim.json"):

            try:
                data = json.loads(
                    candidate.read_text(encoding="utf-8")
                )
            except Exception:
                continue

            if data.get("claim_id") == claim_id:
                matches.append(candidate)

    if not matches:
        raise ClaimNotFoundError(
            f"Claim '{claim_id}' was not found."
        )

    if len(matches) > 1:
        raise InvalidClaimError(
            f"Multiple claim files found for '{claim_id}'."
        )

    return load_claim_file(matches[0])


def load_sample_claim():
    loaded = load_claim_file(
        DEFAULT_DATA_DIR
        / "sample-claim"
        / "claim.json"
    )

    return loaded.claim, loaded.attachments
