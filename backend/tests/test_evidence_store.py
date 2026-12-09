
import pytest
from pydantic import ValidationError

import json
from pathlib import Path
from jsonschema import validate

from app.models.evidence import Evidence
from app.services.evidence_store import (
    create_evidence_store,
    add_evidence,
    export_evidence_store
)


def test_create_and_add_evidence():
    store = create_evidence_store("CLM-DEMO-001")

    evidence = Evidence(
        evidence_id="ev-image-left-side-damage",
        source_type="image",
        source_ref="damage-left-side.svg#left-door",
        claim="L'image montre un dommage sur la portière avant gauche.",
        confidence=0.90,
        attributes={
            "zone": "portière avant gauche",
            "severity": "moderate"
        }
    )

    add_evidence(store, evidence)

    result = export_evidence_store(store)

    assert result["claim_id"] == "CLM-DEMO-001"
    assert result["domain"] == "auto"
    assert len(result["evidences"]) == 1
    assert result["evidences"][0]["confidence"] == 0.90


def test_audio_is_not_supported():
    with pytest.raises(ValidationError):
        Evidence(
            evidence_id="ev-audio-test",
            source_type="audio",
            claim="Audio evidence",
            confidence=0.9
        )


def test_evidence_store_matches_official_json_schema():
    project_root = Path(__file__).resolve().parents[2]

    schema_path = (
        project_root / "contracts" / "evidence-store.schema.json"
    )

    with schema_path.open(encoding="utf-8") as file:
        schema = json.load(file)

    store = create_evidence_store("CLM-DEMO-001")

    evidence = Evidence(
        evidence_id="ev-image-front-damage",
        source_type="image",
        source_ref="damage-front-bumper.svg",
        claim="Damage detected on the front bumper.",
        confidence=0.95,
        attributes={
            "zone": "front_bumper",
            "severity": "moderate"
        }
    )

    add_evidence(store, evidence)

    exported_data = export_evidence_store(store)

    validate(
        instance=exported_data,
        schema=schema
    )
