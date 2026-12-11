
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import fitz
import torch
from transformers import AutoModelForTokenClassification, AutoProcessor

from app.models.agent_result import AgentResult


MODEL_DIR = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "layoutlmv3_funsd"
)

BASE_PROCESSOR = "microsoft/layoutlmv3-base"
MAX_LENGTH = 512


class FormAgent:
    def __init__(self, model_dir: str | Path = MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.processor = None
        self.model = None
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def _load_model(self):
        if self.model is not None and self.processor is not None:
            return

        if not (self.model_dir / "model.safetensors").exists():
            raise FileNotFoundError(
                f"LayoutLMv3 weights not found in {self.model_dir}"
            )

        # The checkpoint folder does not contain all processor assets.
        # Load the matching base processor; load trained weights locally.
        self.processor = AutoProcessor.from_pretrained(
            BASE_PROCESSOR,
            apply_ocr=False,
        )

        self.model = AutoModelForTokenClassification.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        )

        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _extract_words(page) -> tuple[list[str], list[list[int]]]:
        words = []
        boxes = []

        page_width = page.rect.width
        page_height = page.rect.height

        for item in page.get_text("words", sort=True):
            x0, y0, x1, y1, word = item[:5]

            word = str(word).strip()
            if not word:
                continue

            # LayoutLMv3 expects normalized boxes in the 0-1000 range.
            box = [
                max(0, min(1000, int(1000 * x0 / page_width))),
                max(0, min(1000, int(1000 * y0 / page_height))),
                max(0, min(1000, int(1000 * x1 / page_width))),
                max(0, min(1000, int(1000 * y1 / page_height))),
            ]

            words.append(word)
            boxes.append(box)

        return words, boxes

    def _predict_page(
        self,
        page,
        page_number: int,
    ) -> list[dict[str, Any]]:
        words, boxes = self._extract_words(page)

        if not words:
            return []

        # Render the page as the visual input expected by LayoutLMv3.
        pixmap = page.get_pixmap(
            matrix=fitz.Matrix(1.5, 1.5),
            alpha=False,
        )

        from PIL import Image
        import io

        image = Image.open(
            io.BytesIO(pixmap.tobytes("png"))
        ).convert("RGB")

        encoding = self.processor(
            image,
            words,
            boxes=boxes,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        word_ids = encoding.word_ids(batch_index=0)

        model_inputs = {
            key: value.to(self.device)
            for key, value in encoding.items()
        }

        with torch.inference_mode():
            outputs = self.model(**model_inputs)

        probabilities = torch.softmax(outputs.logits, dim=-1)[0]
        predicted_ids = probabilities.argmax(dim=-1).cpu().tolist()
        confidence_values = probabilities.max(dim=-1).values.cpu().tolist()

        id2label = {
            int(key): value
            for key, value in self.model.config.id2label.items()
        }

        word_predictions = {}

        # Keep the prediction for the first subtoken of each word,
        # matching the inference approach in the training notebook.
        for token_index, word_id in enumerate(word_ids):
            if word_id is None or word_id in word_predictions:
                continue

            label = id2label.get(
                predicted_ids[token_index],
                "O",
            )

            word_predictions[word_id] = {
                "label": label,
                "confidence": float(confidence_values[token_index]),
            }

        predictions = []

        for word_index, word in enumerate(words):
            prediction = word_predictions.get(word_index)

            if not prediction:
                continue

            label = prediction["label"]

            if label == "O":
                continue

            predictions.append({
                "text": word,
                "label": label,
                "confidence": prediction["confidence"],
                "box": boxes[word_index],
                "word_index": word_index,
                "page": page_number,
            })

        return predictions

    def analyze_claim(self, claim, claim_dir: str | Path) -> dict:
        evidences = []
        errors = []

        try:
            self._load_model()
        except Exception as exc:
            return AgentResult(
                agent="form_agent",
                status="error",
                evidences=[],
                errors=[f"Could not load LayoutLMv3: {exc}"],
            ).model_dump()

        claim_dir = Path(claim_dir)

        pdf_attachments = [
            attachment
            for attachment in claim.attachments
            if attachment.type == "pdf"
        ]

        for attachment in pdf_attachments:
            pdf_path = (claim_dir / attachment.path).resolve()

            try:
                with fitz.open(pdf_path) as document:
                    for page_number, page in enumerate(
                        document,
                        start=1,
                    ):
                        predictions = self._predict_page(
                            page,
                            page_number,
                        )

                        for prediction in predictions:
                            raw_id = (
                                f"{attachment.path}|{page_number}|"
                                f"{prediction['word_index']}|"
                                f"{prediction['label']}"
                            )

                            evidence_id = hashlib.sha1(
                                raw_id.encode("utf-8")
                            ).hexdigest()[:16]

                            evidences.append({
                                "evidence_id": f"ev-form-{evidence_id}",
                                "source_type": "form",
                                "source_ref": (
                                    f"{attachment.path}#page={page_number}"
                                ),
                                "claim": prediction["text"],
                                "confidence": max(
                                    0.0,
                                    min(1.0, prediction["confidence"]),
                                ),
                                "attributes": {
                                    "label": prediction["label"],
                                    "page": page_number,
                                    "word_index": prediction["word_index"],
                                    "bounding_box": prediction["box"],
                                    "model": "LayoutLMv3-FUNSD",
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
            agent="form_agent",
            status=status,
            evidences=evidences,
            errors=errors,
        ).model_dump()
