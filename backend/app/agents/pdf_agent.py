
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import fitz
import torch
from gliner import GLiNER

from app.models.agent_result import AgentResult


MODEL_DIR = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "gliner_general_ner"
)

THRESHOLD = 0.4
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200

INSURANCE_LABELS = {
    "claimant name": "The full name of the person submitting or making an insurance claim.",
    "policy number": "An insurance policy identifier or reference number.",
    "insurance company": "The name of an insurance provider or insurer.",
    "incident date": "The date on which an accident, incident, or loss occurred.",
    "incident location": "The geographical place where the accident or incident occurred.",
    "accident type": "The type or classification of an accident, collision, or incident.",
    "vehicle model": "The make and model of a vehicle involved in an incident.",
    "vehicle registration number": "The license plate or registration identifier of a vehicle.",
    "damaged vehicle component": "A specific part or component of a vehicle that was damaged.",
    "damage description": "A description of the physical damage sustained by a vehicle or object.",
    "repair cost": "The estimated or actual monetary cost of repairing damage.",
    "insurance deductible": "The amount the insured person must pay before insurance coverage applies.",
    "witness name": "The name of a person who witnessed the incident.",
    "police report number": "The reference or identification number of an official police report.",
    "medical expense": "A monetary expense related to medical treatment or healthcare.",
}


def split_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk_text = text[start:end]

        if chunk_text.strip():
            chunks.append({
                "text": chunk_text,
                "start": start,
                "end": end,
            })

        if end >= len(text):
            break

        next_start = max(start + 1, end - overlap)

        while next_start < len(text) and not text[next_start - 1].isspace():
            next_start += 1

        start = next_start

    return chunks


class PDFAgent:
    def __init__(self, model_dir: str | Path = MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.model = None

    def _load_model(self):
        if self.model is not None:
            return

        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"GLiNER model directory not found: {self.model_dir}"
            )

        weights = self.model_dir / "model.safetensors"

        if not weights.exists():
            raise FileNotFoundError(
                f"GLiNER weights not found: {weights}"
            )

        self.model = GLiNER.from_pretrained(str(self.model_dir))
        self.model.to("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()

    @staticmethod
    def _read_pdf(pdf_path: Path) -> list[dict[str, Any]]:
        pages = []

        with fitz.open(pdf_path) as document:
            for page_number, page in enumerate(document, start=1):
                text = page.get_text("text").strip()

                if text:
                    pages.append({
                        "page": page_number,
                        "text": text,
                    })

        return pages

    @staticmethod
    def _read_text(text_path: Path) -> list[dict[str, Any]]:
        text = text_path.read_text(encoding="utf-8").strip()

        if not text:
            return []

        return [{"page": 1, "text": text}]

    def _extract_page_entities(
        self,
        page_text: str,
        page_number: int,
    ) -> list[dict[str, Any]]:
        results = []

        for chunk_number, chunk in enumerate(
            split_into_chunks(page_text),
            start=1,
        ):
            predictions = self.model.predict_entities(
                chunk["text"],
                list(INSURANCE_LABELS.keys()),
                threshold=THRESHOLD,
            )

            for entity in predictions:
                start = chunk["start"] + int(entity["start"])
                end = chunk["start"] + int(entity["end"])

                results.append({
                    "text": str(entity["text"]).strip(),
                    "label": str(entity["label"]),
                    "confidence": float(entity["score"]),
                    "start": start,
                    "end": end,
                    "page": page_number,
                    "chunk": chunk_number,
                })

        unique = {}

        for entity in results:
            key = (
                entity["start"],
                entity["end"],
                entity["label"],
            )

            if (
                key not in unique
                or entity["confidence"] > unique[key]["confidence"]
            ):
                unique[key] = entity

        return sorted(unique.values(), key=lambda item: item["start"])

    def analyze_claim(self, claim, claim_dir: str | Path) -> dict:
        evidences = []
        errors = []

        try:
            self._load_model()
        except Exception as exc:
            return AgentResult(
                agent="pdf_agent",
                status="error",
                evidences=[],
                errors=[f"Could not load GLiNER: {exc}"],
            ).model_dump()

        claim_dir = Path(claim_dir)

        document_attachments = [
            attachment
            for attachment in claim.attachments
            if attachment.type == "pdf"
            or Path(attachment.path).suffix.lower() == ".txt"
        ]

        for attachment in document_attachments:
            document_path = (claim_dir / attachment.path).resolve()

            try:
                if not document_path.is_file():
                    raise FileNotFoundError(
                        f"Document not found: {document_path}"
                    )

                suffix = document_path.suffix.lower()

                if suffix == ".pdf":
                    pages = self._read_pdf(document_path)
                elif suffix == ".txt":
                    pages = self._read_text(document_path)
                else:
                    continue

                if not pages:
                    errors.append(
                        f"{attachment.path}: no extractable text found."
                    )
                    continue

                for page in pages:
                    entities = self._extract_page_entities(
                        page["text"],
                        page["page"],
                    )

                    for entity in entities:
                        if not entity["text"]:
                            continue

                        raw_id = (
                            f"{attachment.path}|{page['page']}|"
                            f"{entity['start']}|{entity['end']}|"
                            f"{entity['label']}"
                        )
                        evidence_id = hashlib.sha1(
                            raw_id.encode("utf-8")
                        ).hexdigest()[:16]

                        evidences.append({
                            "evidence_id": f"ev-pdf-{evidence_id}",
                            "source_type": "pdf",
                            "source_ref": (
                                f"{attachment.path}#page={page['page']}"
                                if suffix == ".pdf"
                                else attachment.path
                            ),
                            "claim": entity["text"],
                            "confidence": max(
                                0.0,
                                min(1.0, entity["confidence"]),
                            ),
                            "attributes": {
                                "label": entity["label"],
                                "page": entity["page"],
                                "start": entity["start"],
                                "end": entity["end"],
                                "chunk": entity["chunk"],
                                "model": "GLiNER",
                            },
                        })

            except Exception as exc:
                errors.append(
                    f"{attachment.path}: {type(exc).__name__}: {exc}"
                )

        status = (
            "success" if evidences and not errors
            else "partial" if evidences or errors
            else "success"
        )

        return AgentResult(
            agent="pdf_agent",
            status=status,
            evidences=evidences,
            errors=errors,
        ).model_dump()
