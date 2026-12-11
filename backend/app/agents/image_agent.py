from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import logging
import os
import re
import sys
import threading
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.models.claim import Claim
from app.models.evidence import Evidence

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "image_agent"
RASTER_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
RASTER_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MASK_CHANNELS = 32
SVG_RASTER_SIDE = 1280

class ImageAgentError(Exception):
    code = "image_agent_error"
    state = "extraction_failed"


class ImageNotFoundError(ImageAgentError):
    code = "file_not_found"
    state = "invalid_input"


class UnsupportedFormatError(ImageAgentError):
    code = "unsupported_format"
    state = "invalid_input"


class InvalidImageError(ImageAgentError):
    code = "invalid_image"
    state = "invalid_input"


class LowQualityImageError(ImageAgentError):
    code = "low_quality_image"
    state = "low_quality"


class ModelUnavailableError(ImageAgentError):
    code = "model_unavailable"
    state = "extraction_failed"


class InferenceError(ImageAgentError):
    code = "inference_failed"
    state = "extraction_failed"


# --------------------------------------------------------------------------- #
# Structures de données
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DamageClass:
    id: int
    key: str
    label_fr: str
    vehide_class: str


@dataclass(frozen=True)
class ModelInfo:
    name: str
    version: str
    input_size: int
    classes: tuple[DamageClass, ...]
    conf_threshold: float
    iou_threshold: float
    model_sha256: str | None = None


@dataclass(frozen=True)
class Detection:
    class_id: int
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]  # pixels de l'image orientée
    polygon: tuple[tuple[float, float], ...] = ()
    mask_area_ratio: float | None = None


@dataclass(frozen=True)
class LoadedImage:
    pixels: np.ndarray  # RGB uint8, HxWx3
    sha256: str
    width: int
    height: int
    rasterized_from_svg: bool = False


@dataclass(frozen=True)
class ImageAnalysis:
    source_ref: str
    status: str  # "damage_detected" | "no_detection"
    image_sha256: str
    width: int
    height: int
    detections: list[Detection]
    review_reasons: list[str]


@dataclass(frozen=True)
class AgentIssue:
    source_ref: str
    code: str
    state: str
    message: str



@dataclass
class ImageAgentResult:
    analyses: list[ImageAnalysis] = field(default_factory=list)
    evidences: list[Evidence] = field(default_factory=list)
    errors: list[AgentIssue] = field(default_factory=list)

    @property
    def agent(self) -> str:
        return "image_agent"

    @property
    def status(self) -> str:
        if self.errors:
            if self.analyses or self.evidences:
                return "partial"
            return "error"
        return "success"

    @property
    def needs_human_review(self) -> bool:
        return bool(self.errors) or any(
            analysis.review_reasons
            for analysis in self.analyses
        )

    def to_dict(self) -> dict:
        return {
            "agent": self.agent,
            "status": self.status,
            "needs_human_review": self.needs_human_review,
            "analyses": [asdict(a) for a in self.analyses],
            "evidences": [
                evidence.model_dump(mode="json")
                for evidence in self.evidences
            ],
            "errors": [asdict(error) for error in self.errors],
        }



class Detector(Protocol):
    info: ModelInfo

    def predict(
        self, pixels: np.ndarray, conf: float, iou: float
    ) -> list[Detection]: ...


# --------------------------------------------------------------------------- #
# Prétraitement / post-traitement
# --------------------------------------------------------------------------- #
def letterbox(pixels: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Redimensionne sans déformation puis complète en gris (comme Ultralytics)."""
    height, width = pixels.shape[:2]
    ratio = min(size / height, size / width)
    new_w, new_h = max(1, round(width * ratio)), max(1, round(height * ratio))
    if (new_w, new_h) != (width, height):
        pixels = cv2.resize(pixels, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (size - new_w) / 2, (size - new_h) / 2
    left, top = round(pad_w - 0.1), round(pad_h - 0.1)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = pixels
    return canvas, ratio, left, top


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def non_max_suppression(
    boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou: float
) -> list[int]:
    """NMS par classe. Retourne les indices conservés, scores décroissants."""
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        overlap = _iou(boxes[best], boxes[rest])
        order = rest[(overlap <= iou) | (class_ids[rest] != class_ids[best])]
    return keep


class OnnxSegmentationDetector:
    """Détecteur YOLO-seg exporté en ONNX.

    Deux formats de sortie sont acceptés :
      * brut      : (1, 4 + nc + 32, ancres), boîtes cx,cy,w,h -> NMS requise ;
      * NMS-free  : (1, K, 6 + 32), lignes x1,y1,x2,y2,score,classe,coefficients.
    La seconde sortie contient les prototypes de masques (1, 32, h, w).
    """

    def __init__(self, session: Any, info: ModelInfo, max_detections: int = 100):
        self.session = session
        self.info = info
        self.max_detections = max_detections
        self._input_name = session.get_inputs()[0].name

    @classmethod
    def from_directory(cls, model_dir: Path) -> "OnnxSegmentationDetector":
        model_path = model_dir / "model.onnx"
        metadata_path = model_dir / "model_metadata.json"
        for path in (model_path, metadata_path):
            if not path.is_file():
                raise ModelUnavailableError(
                    f"Artefact manquant : {path.name} (voir docs/IMAGE_AGENT.md)."
                )
        info = load_model_info(metadata_path)
        if info.model_sha256 and _file_sha256(model_path) != info.model_sha256:
            raise ModelUnavailableError(
                "model.onnx ne correspond pas à l'empreinte de model_metadata.json."
            )
        try:
            import onnxruntime as ort

            session = ort.InferenceSession(
                str(model_path), providers=["CPUExecutionProvider"]
            )
            _check_embedded_names(session, info)
        except ModelUnavailableError:
            raise
        except Exception as exc:  # bibliothèque absente ou modèle corrompu
            raise ModelUnavailableError(
                f"Impossible de charger le modèle ONNX ({type(exc).__name__})."
            ) from exc
        return cls(session, info)

    def predict(self, pixels: np.ndarray, conf: float, iou: float) -> list[Detection]:
        size = self.info.input_size
        canvas, ratio, left, top = letterbox(pixels, size)
        tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        try:
            outputs = self.session.run(None, {self._input_name: tensor})
        except Exception as exc:
            raise InferenceError(f"Échec de l'inférence ({type(exc).__name__}).") from exc
        if len(outputs) < 2 or outputs[0].ndim != 3 or outputs[1].ndim != 4:
            raise InferenceError("Sorties inattendues : modèle de segmentation requis.")

        boxes, scores, class_ids, coefs = self._decode(outputs[0][0], conf, iou)
        if not len(scores):
            return []

        protos = outputs[1][0]
        channels, proto_h, proto_w = protos.shape
        logits = (coefs @ protos.reshape(channels, -1)).reshape(-1, proto_h, proto_w)

        height, width = pixels.shape[:2]
        new_w, new_h = max(1, round(width * ratio)), max(1, round(height * ratio))
        detections = []
        for box, score, class_id, logit in zip(boxes, scores, class_ids, logits):
            x1 = float(np.clip((box[0] - left) / ratio, 0, width))
            y1 = float(np.clip((box[1] - top) / ratio, 0, height))
            x2 = float(np.clip((box[2] - left) / ratio, 0, width))
            y2 = float(np.clip((box[3] - top) / ratio, 0, height))
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            polygon, area_ratio = _mask_to_polygon(
                logit, box, size, (left, top, new_w, new_h), ratio, (width, height)
            )
            detections.append(
                Detection(
                    class_id=int(class_id),
                    confidence=float(np.clip(score, 0.0, 1.0)),
                    bbox_xyxy=(x1, y1, x2, y2),
                    polygon=polygon,
                    mask_area_ratio=area_ratio,
                )
            )
        return detections

    def _decode(self, output: np.ndarray, conf: float, iou: float):
        """Retourne (boîtes xyxy letterbox, scores, classes, coefficients)."""
        nc = len(self.info.classes)
        raw_channels = 4 + nc + MASK_CHANNELS
        if output.shape[0] == raw_channels and output.shape[1] != 6 + MASK_CHANNELS:
            rows = output.T
            class_scores = rows[:, 4 : 4 + nc]
            class_ids = class_scores.argmax(axis=1)
            scores = class_scores[np.arange(len(rows)), class_ids]
            mask = scores >= conf
            rows, scores, class_ids = rows[mask], scores[mask], class_ids[mask]
            cx, cy, w, h = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
            boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
            coefs = rows[:, 4 + nc :]
            keep = non_max_suppression(boxes, scores, class_ids, iou)
        elif output.shape[1] == 6 + MASK_CHANNELS:
            rows = output[output[:, 4] >= conf]
            boxes, scores = rows[:, :4], rows[:, 4]
            class_ids = rows[:, 5].round().astype(int)
            coefs = rows[:, 6:]
            if np.any((class_ids < 0) | (class_ids >= nc)):
                raise InferenceError("Identifiant de classe hors du référentiel.")
            keep = [int(i) for i in np.argsort(-scores, kind="stable")]
        else:
            raise InferenceError(
                f"Forme de sortie {output.shape} incompatible avec {nc} classes."
            )
        keep = keep[: self.max_detections]
        return boxes[keep], scores[keep], class_ids[keep], coefs[keep]


def _mask_to_polygon(logit, box, size, content, ratio, original):
    """Masque prototype -> plus grand contour en coordonnées de l'image."""
    left, top, new_w, new_h = content
    width, height = original
    full = cv2.resize(logit, (size, size), interpolation=cv2.INTER_LINEAR)
    x1, y1 = (max(0, int(np.floor(v))) for v in box[:2])
    x2, y2 = (min(size, int(np.ceil(v))) for v in box[2:])
    binary = np.zeros((size, size), dtype=np.uint8)
    binary[y1:y2, x1:x2] = full[y1:y2, x1:x2] > 0
    binary = binary[top : top + new_h, left : left + new_w]
    area_ratio = float(binary.sum()) / float(new_w * new_h)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return (), area_ratio
    contour = max(contours, key=cv2.contourArea)
    contour = cv2.approxPolyDP(contour, 1.0, True).reshape(-1, 2)
    if len(contour) < 3:
        return (), area_ratio
    polygon = tuple(
        (
            round(float(min(max(x / ratio, 0), width)), 1),
            round(float(min(max(y / ratio, 0), height)), 1),
        )
        for x, y in contour
    )
    return polygon, area_ratio


# --------------------------------------------------------------------------- #
# Métadonnées du modèle
# --------------------------------------------------------------------------- #
def load_model_info(path: Path) -> ModelInfo:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        classes = tuple(
            DamageClass(
                id=int(c["id"]),
                key=str(c["key"]),
                label_fr=str(c["label_fr"]),
                vehide_class=str(c["vehide_class"]),
            )
            for c in sorted(data["classes"], key=lambda c: int(c["id"]))
        )
        info = ModelInfo(
            name=str(data["model_name"]),
            version=str(data["model_version"]),
            input_size=int(data["input_size"]),
            classes=classes,
            conf_threshold=float(data["conf_threshold"]),
            iou_threshold=float(data["iou_threshold"]),
            model_sha256=data.get("model_sha256"),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ModelUnavailableError("model_metadata.json illisible ou incomplet.") from exc
    if [c.id for c in info.classes] != list(range(len(info.classes))) or not classes:
        raise ModelUnavailableError("Les identifiants de classes doivent être 0..n-1.")
    if not (0 < info.conf_threshold < 1 and 0 < info.iou_threshold <= 1):
        raise ModelUnavailableError("Seuils invalides dans model_metadata.json.")
    return info


def _check_embedded_names(session: Any, info: ModelInfo) -> None:
    """Refuse un modèle dont l'ordre des classes contredit les métadonnées."""
    raw = session.get_modelmeta().custom_metadata_map.get("names")
    if not raw:
        return
    names = ast.literal_eval(raw)
    embedded = [names[i] for i in sorted(names)]
    if embedded != [c.key for c in info.classes]:
        raise ModelUnavailableError(
            "Les classes du modèle ONNX diffèrent de model_metadata.json."
        )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slug(text: str, limit: int = 40) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    return slug[:limit].strip("-") or "image"


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
@dataclass
class ImageAgentConfig:
    model_dir: Path = DEFAULT_MODEL_DIR
    conf_threshold: float | None = None  # None -> valeur des métadonnées
    review_threshold: float = 0.5
    allow_svg: bool = True  # nécessaire au sample claim (dessins synthétiques)
    max_file_bytes: int = 25 * 1024 * 1024
    max_pixels: int = 60_000_000
    min_side: int = 64

    @classmethod
    def from_env(cls) -> "ImageAgentConfig":
        config = cls()
        if model_dir := os.getenv("VERICLAIM_IMAGE_MODEL_DIR"):
            config.model_dir = Path(model_dir)
        if threshold := os.getenv("VERICLAIM_IMAGE_CONF_THRESHOLD"):
            try:
                value = float(threshold)
            except ValueError as exc:
                raise ValueError("VERICLAIM_IMAGE_CONF_THRESHOLD invalide.") from exc
            if not 0 < value < 1:
                raise ValueError("VERICLAIM_IMAGE_CONF_THRESHOLD doit être entre 0 et 1.")
            config.conf_threshold = value
        return config


class ImageAgent:
    """Analyse des photographies d'un sinistre et produit des ``Evidence``."""

    def __init__(
        self,
        config: ImageAgentConfig | None = None,
        detector: Detector | None = None,
    ):
        self.config = config or ImageAgentConfig.from_env()
        self._detector = detector
        self._lock = threading.Lock()

    def load_model(self) -> Detector:
        """Charge le modèle une seule fois (chargement paresseux)."""
        with self._lock:
            if self._detector is None:
                self._detector = OnnxSegmentationDetector.from_directory(
                    Path(self.config.model_dir)
                )
                logger.info("Modèle image chargé : %s", self._detector.info.name)
        return self._detector

    # -- Chargement des images --------------------------------------------- #
    def load_image(
        self, path: str | Path, base_dir: str | Path | None = None
    ) -> LoadedImage:
        file_path = Path(path)
        if base_dir is not None:
            root = Path(base_dir).resolve()
            file_path = (root / file_path).resolve()
            if not file_path.is_relative_to(root):
                raise InvalidImageError("Chemin en dehors du dossier du sinistre.")
        if not file_path.is_file():
            raise ImageNotFoundError("Fichier image introuvable.")

        suffix = file_path.suffix.lower()
        is_svg = suffix == ".svg" and self.config.allow_svg
        if suffix not in RASTER_SUFFIXES and not is_svg:
            raise UnsupportedFormatError(
                f"Format non supporté : '{suffix or 'sans extension'}'."
            )
        try:
            size = file_path.stat().st_size
            if size == 0:
                raise InvalidImageError("Fichier vide.")
            if size > self.config.max_file_bytes:
                raise InvalidImageError("Fichier trop volumineux.")
            data = file_path.read_bytes()
        except OSError as exc:
            raise InvalidImageError("Fichier illisible.") from exc

        pixels = self._rasterize_svg(data) if is_svg else self._decode_raster(data)
        height, width = pixels.shape[:2]
        if min(height, width) < self.config.min_side:
            raise LowQualityImageError("Image trop petite pour être analysée.")
        if float(pixels.std()) < 2.0:
            raise LowQualityImageError("Image quasi uniforme (noire, blanche ou vide).")
        return LoadedImage(
            pixels=pixels,
            sha256=hashlib.sha256(data).hexdigest(),
            width=width,
            height=height,
            rasterized_from_svg=is_svg,
        )

    def _decode_raster(self, data: bytes) -> np.ndarray:
        try:
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in RASTER_FORMATS:
                    raise UnsupportedFormatError(
                        f"Format réel non supporté : {image.format}."
                    )
                if image.width * image.height > self.config.max_pixels:
                    raise InvalidImageError("Image trop grande (nombre de pixels).")
                image.load()
                oriented = ImageOps.exif_transpose(image)
                return np.asarray(oriented.convert("RGB"), dtype=np.uint8)
        except ImageAgentError:
            raise
        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            OSError,
            ValueError,
            SyntaxError,
        ) as exc:
            raise InvalidImageError("Image corrompue ou illisible.") from exc

    def _rasterize_svg(self, data: bytes) -> np.ndarray:
        try:
            import pymupdf

            with pymupdf.open(stream=data, filetype="svg") as document:
                page = document[0]
                longest = max(page.rect.width, page.rect.height)
                scale = min(1.0, SVG_RASTER_SIDE / max(longest, 1))
                pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                array = np.frombuffer(pix.samples, dtype=np.uint8)
                return array.reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
        except Exception as exc:  # PyMuPDF lève plusieurs types d'exceptions
            raise InvalidImageError("SVG illisible.") from exc

    # -- Analyse ------------------------------------------------------------ #
    def analyze_image(
        self, path: str | Path, base_dir: str | Path | None = None
    ) -> ImageAnalysis:
        """Analyse une image. Lève ``ImageAgentError`` en cas d'échec."""
        return self._analyze_loaded(
            self.load_image(path, base_dir), self._source_ref(path, base_dir)
        )

    def analyze(
        self,
        paths: str | Path | Sequence[str | Path],
        base_dir: str | Path | None = None,
    ) -> ImageAgentResult:
        """Analyse une ou plusieurs images ; une erreur n'arrête pas les autres."""
        if isinstance(paths, (str, Path)):
            paths = [paths]
        result = ImageAgentResult()
        if not paths:
            result.errors.append(
                AgentIssue("", "no_image", "invalid_input", "Aucune image fournie.")
            )
            return result

        seen: dict[str, str] = {}
        for path in paths:
            ref = self._source_ref(path, base_dir)
            try:
                image = self.load_image(path, base_dir)
                if image.sha256 in seen:
                    result.errors.append(
                        AgentIssue(
                            ref,
                            "duplicate_image",
                            "needs_human_review",
                            f"Contenu identique à '{seen[image.sha256]}'.",
                        )
                    )
                    continue
                seen[image.sha256] = ref
                analysis = self._analyze_loaded(image, ref)
                evidences = self._to_evidences(analysis)
            except ImageAgentError as exc:
                logger.warning("Image Agent [%s] %s: %s", ref, exc.code, exc)
                result.errors.append(AgentIssue(ref, exc.code, exc.state, str(exc)))
                continue
            result.analyses.append(analysis)
            result.evidences.extend(evidences)
        return result

    def analyze_claim(self, claim: Claim, base_dir: str | Path) -> ImageAgentResult:
        """Point d'entrée de l'orchestrateur : pièces de type ``image`` du dossier."""
        paths = [a.path for a in claim.attachments if a.type == "image"]
        return self.analyze(paths, base_dir=base_dir)

    def _analyze_loaded(self, image: LoadedImage, source_ref: str) -> ImageAnalysis:
        detector = self.load_model()
        conf = self.config.conf_threshold or detector.info.conf_threshold
        try:
            detections = detector.predict(image.pixels, conf, detector.info.iou_threshold)
        except ImageAgentError:
            raise
        except Exception as exc:
            logger.exception("Erreur d'inférence")
            raise InferenceError(f"Échec de l'analyse ({type(exc).__name__}).") from exc
        detections = sorted(detections, key=lambda d: -d.confidence)

        reasons = []
        if not detections:
            reasons.append("no_detection")
        if any(d.confidence < self.config.review_threshold for d in detections):
            reasons.append("low_confidence_detection")
        if image.rasterized_from_svg:
            reasons.append("out_of_training_domain_svg")
        return ImageAnalysis(
            source_ref=source_ref,
            status="damage_detected" if detections else "no_detection",
            image_sha256=image.sha256,
            width=image.width,
            height=image.height,
            detections=detections,
            review_reasons=reasons,
        )

    # -- Evidence ----------------------------------------------------------- #
    def _to_evidences(self, analysis: ImageAnalysis) -> list[Evidence]:
        info = self.load_model().info
        prefix = (
            f"ev-image-{_slug(Path(analysis.source_ref).stem)}-"
            f"{analysis.image_sha256[:10]}"
        )
        common = {
            "status": analysis.status,
            "image_sha256": analysis.image_sha256,
            "image_width": analysis.width,
            "image_height": analysis.height,
            "model_name": info.name,
            "model_version": info.version,
            "model_sha256": info.model_sha256,
            "confidence_threshold": self.config.conf_threshold or info.conf_threshold,
            # Aucune annotation VehiDE ne permet de renseigner ces champs.
            "zone": "not_assessed",
            "vehicle_part": "not_assessed",
            "severity": "not_assessed",
        }
        if not analysis.detections:
            return [
                Evidence(
                    evidence_id=f"{prefix}-none",
                    source_type="image",
                    source_ref=analysis.source_ref,
                    claim=(
                        "Aucun dommage détecté par le modèle au seuil utilisé ; "
                        "cela ne prouve pas l'absence de dommage."
                    ),
                    # 0.0 : l'agent n'affirme rien sur l'état du véhicule.
                    confidence=0.0,
                    attributes={
                        **common,
                        "needs_human_review": True,
                        "review_reasons": analysis.review_reasons,
                    },
                )
            ]

        evidences = []
        for index, detection in enumerate(analysis.detections, start=1):
            damage = info.classes[detection.class_id]
            x1, y1, x2, y2 = (round(v, 1) for v in detection.bbox_xyxy)
            reasons = [
                r for r in analysis.review_reasons if r != "low_confidence_detection"
            ]
            if detection.confidence < self.config.review_threshold:
                reasons.append("low_confidence_detection")
            evidences.append(
                Evidence(
                    evidence_id=f"{prefix}-{index:02d}",
                    source_type="image",
                    source_ref=f"{analysis.source_ref}#bbox={x1},{y1},{x2},{y2}",
                    claim=(
                        f"Le modèle détecte un dommage visible de type "
                        f"« {damage.label_fr} » sur l'image."
                    ),
                    confidence=round(detection.confidence, 4),
                    attributes={
                        **common,
                        "damage_type": damage.key,
                        "damage_label_fr": damage.label_fr,
                        "vehide_class": damage.vehide_class,
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "bbox_normalized": [
                            round(x1 / analysis.width, 4),
                            round(y1 / analysis.height, 4),
                            round(x2 / analysis.width, 4),
                            round(y2 / analysis.height, 4),
                        ],
                        "polygon": [list(p) for p in detection.polygon],
                        # Surface dans la photo : dépend du cadrage, PAS une sévérité.
                        "image_area_ratio": (
                            None
                            if detection.mask_area_ratio is None
                            else round(detection.mask_area_ratio, 5)
                        ),
                        "needs_human_review": bool(reasons),
                        "review_reasons": reasons,
                    },
                )
            )
        return evidences

    @staticmethod
    def _source_ref(path: str | Path, base_dir: str | Path | None) -> str:
        """Référence traçable sans exposer les chemins absolus de la machine."""
        file_path = Path(path)
        if base_dir is not None:
            root = Path(base_dir).resolve()
            resolved = (root / file_path).resolve()
            if resolved.is_relative_to(root):
                return resolved.relative_to(root).as_posix()
        return file_path.name


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VeriClaim Image Agent")
    parser.add_argument("images", nargs="+", help="chemins des images")
    parser.add_argument("--model-dir", type=Path, help="dossier des artefacts")
    args = parser.parse_args(argv)
    config = ImageAgentConfig.from_env()
    if args.model_dir:
        config.model_dir = args.model_dir
    result = ImageAgent(config).analyze(args.images)
    # ensure_ascii : évite les erreurs d'encodage de la console Windows.
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=True))
    return 1 if result.errors else 0


if __name__ == "__main__":
    sys.exit(main())
