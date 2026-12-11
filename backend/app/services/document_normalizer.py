
import re
from typing import Any


LABEL_MAPPING = {
    "claimant name": "claimant_name",
    "policy number": "policy_number",
    "insurance company": "insurance_company",
    "incident date": "incident_date",
    "incident location": "incident_location",
    "accident type": "accident_type",
    "vehicle model": "vehicle_model",
    "vehicle registration number": "vehicle_registration",
    "damaged vehicle component": "damaged_components",
    "damage description": "damage_description",
    "repair cost": "repair_cost",
    "insurance deductible": "insurance_deductible",
    "witness name": "witness_name",
    "police report number": "police_report_number",
    "medical expense": "medical_expense",
}


def parse_amount(value: str) -> dict[str, Any]:
    """Extract a numeric amount and currency from an entity."""

    normalized = value.strip().replace(" ", "")

    match = re.search(
        r"(\d+(?:[.,]\d{1,2})?)",
        normalized
    )

    if not match:
        return {
            "amount": None,
            "currency": None
        }

    amount = float(match.group(1).replace(",", "."))

    currency_match = re.search(
        r"\b(EUR|USD|MAD|GBP|€|\$)\b|€|\$",
        value,
        re.IGNORECASE
    )

    currency = currency_match.group(0) if currency_match else None

    currency_map = {
        "€": "EUR",
        "$": "USD",
    }

    if currency:
        currency = currency_map.get(currency, currency.upper())

    return {
        "amount": amount,
        "currency": currency
    }


def normalize_documents(evidences: list[dict]) -> dict:
    """
    Convert GLiNER evidence objects into structured claim information.

    Original evidence and provenance are preserved.
    """

    fields = {}
    damaged_components = []
    unrecognized = []

    for evidence in evidences:

        attributes = evidence.get("attributes", {})
        original_label = attributes.get("label", "")
        entity_value = evidence.get("claim", "").strip()

        if not entity_value:
            continue

        normalized_label = LABEL_MAPPING.get(
            original_label.lower()
        )

        if normalized_label is None:
            unrecognized.append(evidence)
            continue

        item = {
            "value": entity_value,
            "confidence": evidence.get("confidence", 0.0),
            "source_ref": evidence.get("source_ref"),
            "source_type": evidence.get("source_type"),
            "page": attributes.get("page"),
            "start": attributes.get("start"),
            "end": attributes.get("end"),
            "original_label": original_label,
            "model": attributes.get("model"),
        }

        if normalized_label == "damaged_components":
            damaged_components.append(item)

        elif normalized_label in ("repair_cost", "insurance_deductible",
                                  "medical_expense"):
            item.update(parse_amount(entity_value))
            fields[normalized_label] = item

        else:
            # Keep the highest-confidence prediction if a field
            # appears more than once.
            existing = fields.get(normalized_label)

            if (
                existing is None
                or item["confidence"] > existing["confidence"]
            ):
                fields[normalized_label] = item

    return {
        "fields": fields,
        "damaged_components": damaged_components,
        "unrecognized_entities": unrecognized,
        "entity_count": len(fields) + len(damaged_components),
    }
