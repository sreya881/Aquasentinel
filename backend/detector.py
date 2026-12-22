"""YOLOv8 inference helper supporting AquaSentinel's 4-class, 19-class debris, and COCO webcam models."""

from pathlib import Path
import os
import re
import threading
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
# Original 19-class marine debris model preserved untouched at backend/best.pt.
BACKUP_MODEL_PATH = BASE_DIR / "best.pt"
# Primary 4-class underwater model (phone, jewelry, glasses, human_body).
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best.pt"
MODEL_PATH = Path(os.getenv("AQUASENTINEL_MODEL_PATH") or str(DEFAULT_MODEL_PATH))
# Secondary 19-class marine debris model.
DEBRIS_MODEL_PATH = Path(os.getenv("AQUASENTINEL_DEBRIS_MODEL_PATH") or str(BACKUP_MODEL_PATH))
# Optional general-purpose pretrained COCO model for indoor/webcam demos (not underwater-trained).
COCO_MODEL_PATH = Path(
    os.getenv("AQUASENTINEL_COCO_MODEL_PATH") or str(BASE_DIR / "models" / "yolov8n_coco.pt")
)
# Lightweight pretrained OpenCV YuNet face detector (used only inside Webcam (COCO) mode).
FACE_MODEL_PATH = Path(
    os.getenv("AQUASENTINEL_FACE_MODEL_PATH")
    or str(BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx")
)
DUAL_MODEL_ENABLED = (
    os.getenv("AQUASENTINEL_DUAL_MODEL", "1").strip().lower() not in {"0", "false", "no"}
    and MODEL_PATH.resolve() != DEBRIS_MODEL_PATH.resolve()
)
RESULTS_DIR = BASE_DIR / "results"

DEFAULT_IMAGE_SIZE = int(os.getenv("AQUASENTINEL_IMGSZ") or "416")
DEBRIS_IMAGE_SIZE = int(os.getenv("AQUASENTINEL_DEBRIS_IMGSZ") or "640")
COCO_IMAGE_SIZE = int(os.getenv("AQUASENTINEL_COCO_IMGSZ") or "640")
DEFAULT_CONFIDENCE = 0.50
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_MODES = {"all", "items", "debris", "coco"}

# Generic debris labels that can collide with specific 4-class items (e.g. phone vs Plastic_Debris).
GENERIC_DEBRIS_LABELS = {"Metal_Debris", "Plastic_Debris", "Plastic_Bag", "Packaging_Bag"}
GENERIC_SUPPRESS_IOU = 0.50
CONFLICT_SUPPRESS_IOU = 0.65

# Distinct BGR box colors.
PRIMARY_BOX_COLORS = {
    0: (255, 200, 0),   # phone (cyan-blue)
    1: (0, 215, 255),   # jewelry (gold)
    2: (100, 255, 80),  # glasses (bright green)
    3: (60, 80, 255),   # human_body (coral-red)
}
DEBRIS_BOX_COLOR = (0, 140, 255)   # marine debris (amber-orange)
COCO_BOX_COLOR = (230, 120, 255)   # general-purpose pretrained COCO (violet)
FACE_BOX_COLOR = (80, 230, 255)    # face-based person detection in COCO mode (bright yellow-cyan)
FACE_CONTAIN_THRESHOLD = 0.65


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded as a valid image."""


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested before the YOLOv8 model is loaded."""


class InferenceError(RuntimeError):
    """Raised when YOLOv8 inference or saving the annotated image fails."""


def sanitize_stem(filename: str) -> str:
    """Create a filesystem-safe stem from an uploaded filename."""
    raw_stem = Path(filename or "upload").stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_stem).strip("_")
    return (cleaned or "upload")[:50]


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into an OpenCV BGR image array."""
    if not image_bytes:
        raise InvalidImageError("The uploaded file is empty.")

    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)

    if image is None or image.size == 0:
        raise InvalidImageError("Could not decode the uploaded file as a valid image.")

    return image


def _names_list(model: YOLO | None) -> list[str]:
    if model is None or not hasattr(model, "names"):
        return []
    names = model.names
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names.keys())]
    return [str(n) for n in names]


def _box_iou(a: dict[str, float], b: dict[str, float]) -> float:
    """Compute IoU between two {x1, y1, x2, y2} bounding boxes."""
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    area_b = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def suppress_debris_overlaps(
    primary_dets: list[dict[str, Any]],
    debris_dets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Suppress conflicting debris boxes overlapping specific 4-class detections.

    - Generic debris labels overlapping a 4-class item (IoU >= 0.50) are dropped.
    - Any other debris box overlapping a higher-confidence 4-class item (IoU >= 0.65) is dropped.
    - Separate non-overlapping objects are always preserved.
    """
    if not primary_dets or not debris_dets:
        return debris_dets

    kept: list[dict[str, Any]] = []
    for deb in debris_dets:
        is_generic = deb["class_name"] in GENERIC_DEBRIS_LABELS
        suppressed = False
        for pri in primary_dets:
            iou = _box_iou(pri["bbox"], deb["bbox"])
            if is_generic and iou >= GENERIC_SUPPRESS_IOU:
                suppressed = True
                break
            if iou >= CONFLICT_SUPPRESS_IOU and pri["confidence"] >= deb["confidence"]:
                suppressed = True
                break
        if not suppressed:
            kept.append(deb)
    return kept


def _containment_ratio(inner: dict[str, float], outer: dict[str, float]) -> float:
    """Fraction of `inner` box area covered by `outer` box."""
    ix1 = max(inner["x1"], outer["x1"])
    iy1 = max(inner["y1"], outer["y1"])
    ix2 = min(inner["x2"], outer["x2"])
    iy2 = min(inner["y2"], outer["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_inner = max(0.0, inner["x2"] - inner["x1"]) * max(0.0, inner["y2"] - inner["y1"])
    return inter / area_inner if area_inner > 0.0 else 0.0


def merge_coco_and_face_detections(
    coco_dets: list[dict[str, Any]],
    face_dets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine COCO detections with YuNet face detections (mapped to `person`) without duplicates.

    - If a single face sits inside a COCO `person` box (>= 65% contained), keep only the COCO box.
    - If two or more faces sit inside one merged COCO `person` box, keep each individual face box
      and drop the merged `person` box so every visible face is counted separately as `person`.
    - Faces outside all COCO `person` boxes (e.g. close-up face-only shots) are kept as `person`.
    """
    if not face_dets:
        return coco_dets

    person_indices = [i for i, d in enumerate(coco_dets) if d["class_name"] == "person"]
    faces_per_person: dict[int, list[int]] = {pi: [] for pi in person_indices}
    face_matched_person: dict[int, list[int]] = {fi: [] for fi in range(len(face_dets))}

    for fi, fd in enumerate(face_dets):
        # Assign each face to the smallest COCO `person` box that contains it (>= 65%)
        # so a background person's face isn't falsely claimed by a larger foreground box.
        candidates = []
        for pi in person_indices:
            pb = coco_dets[pi]["bbox"]
            if _containment_ratio(fd["bbox"], pb) >= FACE_CONTAIN_THRESHOLD:
                area = max(0.0, pb["x2"] - pb["x1"]) * max(0.0, pb["y2"] - pb["y1"])
                candidates.append((area, pi))
        if candidates:
            _, best_pi = min(candidates, key=lambda t: t[0])
            faces_per_person[best_pi].append(fi)
            face_matched_person[fi].append(best_pi)

    drop_person_indices: set[int] = set()
    kept_face_indices: set[int] = set()

    for pi, fis in faces_per_person.items():
        if len(fis) >= 2:
            # Merged person box covers multiple faces -> expose each face separately as `person`.
            drop_person_indices.add(pi)
            kept_face_indices.update(fis)

    for fi, pis in face_matched_person.items():
        if not pis:
            # Close-up / face-only detection missed by COCO body detector -> keep as `person`.
            kept_face_indices.add(fi)
        elif any(pi in drop_person_indices for pi in pis):
            kept_face_indices.add(fi)

    merged = [d for i, d in enumerate(coco_dets) if i not in drop_person_indices]
    for fi in sorted(kept_face_indices):
        merged.append(face_dets[fi])
    return merged


def _draw_detection(
    canvas: np.ndarray,
    bbox: dict[str, float],
    label: str,
    color: tuple[int, int, int],
) -> None:
    """Draw a clean, legible bounding box and label pill onto the canvas."""
    h, w = canvas.shape[:2]
    pt1 = (max(0, min(w - 1, int(round(bbox["x1"])))), max(0, min(h - 1, int(round(bbox["y1"])))))
    pt2 = (max(0, min(w - 1, int(round(bbox["x2"])))), max(0, min(h - 1, int(round(bbox["y2"])))))
    thickness = max(2, int(round(min(h, w) / 320)))
    font_scale = max(0.45, min(0.85, min(h, w) / 900))
    text_thickness = max(1, thickness - 1)

    cv2.rectangle(canvas, pt1, pt2, color, thickness)
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
    pad = 4
    bg_y1 = max(0, pt1[1] - th - baseline - pad * 2)
    bg_y2 = bg_y1 + th + baseline + pad * 2
    bg_x2 = min(w - 1, pt1[0] + tw + pad * 2)

    cv2.rectangle(canvas, (pt1[0], bg_y1), (bg_x2, bg_y2), color, -1)
    cv2.putText(
        canvas,
        label,
        (pt1[0] + pad, bg_y2 - baseline - pad),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 0, 0),
        text_thickness,
        cv2.LINE_AA,
    )


class AquaSentinelDetector:
    """Wraps the 4-class underwater, 19-class debris, and optional pretrained COCO webcam models."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        debris_model_path: Path = DEBRIS_MODEL_PATH,
        coco_model_path: Path = COCO_MODEL_PATH,
        face_model_path: Path = FACE_MODEL_PATH,
        results_dir: Path = RESULTS_DIR,
        imgsz: int = DEFAULT_IMAGE_SIZE,
        debris_imgsz: int = DEBRIS_IMAGE_SIZE,
        coco_imgsz: int = COCO_IMAGE_SIZE,
        enable_dual_model: bool = DUAL_MODEL_ENABLED,
    ) -> None:
        self.model_path = Path(model_path)
        self.debris_model_path = Path(debris_model_path)
        self.coco_model_path = Path(coco_model_path)
        self.face_model_path = Path(face_model_path)
        self.results_dir = Path(results_dir)
        self.imgsz = imgsz
        self.debris_imgsz = debris_imgsz
        self.coco_imgsz = coco_imgsz
        self.enable_dual_model = enable_dual_model
        self.device: int | str = 0 if torch.cuda.is_available() else "cpu"
        self.model: YOLO | None = None
        self.debris_model: YOLO | None = None
        self.coco_model: YOLO | None = None
        self.face_detector: Any = None
        # Guard shared model.predict() calls when multiple requests run in worker threads.
        self._predict_lock = threading.Lock()

        self.results_dir.mkdir(parents=True, exist_ok=True)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def has_debris_model(self) -> bool:
        return self.debris_model is not None

    @property
    def has_coco_model(self) -> bool:
        return self.coco_model is not None

    @property
    def device_label(self) -> str:
        return f"cuda:{self.device}" if isinstance(self.device, int) else self.device

    @property
    def class_names(self) -> list[str]:
        if self.model is None:
            return []
        combined = list(_names_list(self.model))
        if self.debris_model is not None:
            for name in _names_list(self.debris_model):
                if name not in combined:
                    combined.append(name)
        return combined

    @property
    def available_modes(self) -> list[str]:
        modes: list[str] = []
        if self.model is not None and self.debris_model is not None:
            modes.append("all")
        if self.model is not None:
            modes.append("items")
        if self.debris_model is not None:
            modes.append("debris")
        if self.coco_model is not None:
            modes.append("coco")
        return modes

    def models_info(self) -> dict[str, dict[str, Any]]:
        return {
            "items_4class": {
                "name": self.model_path.name,
                "loaded": self.model is not None,
                "class_count": len(_names_list(self.model)),
                "imgsz": self.imgsz,
                "description": "AquaSentinel underwater 4-class model (phone, jewelry, glasses, human_body)",
            },
            "debris_19class": {
                "name": self.debris_model_path.name,
                "loaded": self.debris_model is not None,
                "class_count": len(_names_list(self.debris_model)),
                "imgsz": self.debris_imgsz,
                "description": "Original AquaSentinel underwater 19-class marine debris model",
            },
            "webcam_coco": {
                "name": self.coco_model_path.name,
                "loaded": self.coco_model is not None,
                "class_count": len(_names_list(self.coco_model)),
                "imgsz": self.coco_imgsz,
                "description": "General-purpose pretrained COCO YOLOv8n (not underwater-trained)",
            },
            "webcam_face": {
                "name": self.face_model_path.name,
                "loaded": self.face_detector is not None,
                "class_count": 1 if self.face_detector is not None else 0,
                "imgsz": 0,
                "description": "OpenCV YuNet pretrained face detector (Webcam COCO mode, mapped to person)",
            },
        }

    def load(self) -> None:
        """Load the primary 4-class, secondary 19-class debris, COCO webcam, and YuNet face models."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        self.model = YOLO(str(self.model_path))

        if self.enable_dual_model and self.debris_model_path.exists():
            self.debris_model = YOLO(str(self.debris_model_path))
        else:
            self.debris_model = None

        if self.coco_model_path.exists():
            self.coco_model = YOLO(str(self.coco_model_path))
        else:
            self.coco_model = None

        if self.face_model_path.exists() and hasattr(cv2, "FaceDetectorYN"):
            self.face_detector = cv2.FaceDetectorYN.create(
                model=str(self.face_model_path),
                config="",
                input_size=(640, 480),
                score_threshold=DEFAULT_CONFIDENCE,
                nms_threshold=0.3,
                top_k=5000,
            )
        else:
            self.face_detector = None

    def _run_face_detector(
        self,
        image: np.ndarray,
        conf: float,
    ) -> list[dict[str, Any]]:
        if self.face_detector is None:
            return []
        h, w = image.shape[:2]
        if w <= 0 or h <= 0:
            return []
        self.face_detector.setInputSize((w, h))
        self.face_detector.setScoreThreshold(float(conf))
        _, faces = self.face_detector.detect(image)
        if faces is None or len(faces) == 0:
            return []

        found: list[dict[str, Any]] = []
        for face in faces:
            fx, fy, fw, fh = (float(v) for v in face[:4])
            score = float(face[14])
            if fw <= 1.0 or fh <= 1.0:
                continue
            x1 = round(max(0.0, fx), 2)
            y1 = round(max(0.0, fy), 2)
            x2 = round(min(float(w), fx + fw), 2)
            y2 = round(min(float(h), fy + fh), 2)
            if x2 <= x1 or y2 <= y1:
                continue
            found.append(
                {
                    "class_id": 0,  # Same class ID as COCO `person`.
                    "class_name": "person",
                    "confidence": round(max(0.0, min(1.0, score)), 4),
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "_color": FACE_BOX_COLOR,
                    "_label_prefix": "person (face)",
                }
            )
        return found

    def _run_model(
        self,
        model: YOLO,
        image: np.ndarray,
        imgsz: int,
        conf: float,
        id_offset: int,
        color_for_class,
    ) -> list[dict[str, Any]]:
        results = model.predict(
            source=image,
            imgsz=imgsz,
            conf=conf,
            device=self.device,
            verbose=False,
        )
        if not results:
            raise InferenceError("Model returned no results.")

        result = results[0]
        found: list[dict[str, Any]] = []
        if result.boxes is not None:
            for box in result.boxes:
                raw_cls = int(box.cls.item())
                confidence = float(box.conf.item())
                class_name = str(result.names[raw_cls])
                x1, y1, x2, y2 = (round(float(coord), 2) for coord in box.xyxy[0].tolist())

                found.append(
                    {
                        "class_id": raw_cls + id_offset,
                        "class_name": class_name,
                        "confidence": round(confidence, 4),
                        "bbox": {
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                        },
                        "_color": color_for_class(raw_cls),
                    }
                )
        return found

    def detect_bytes(
        self,
        image_bytes: bytes,
        filename: str,
        conf: float = DEFAULT_CONFIDENCE,
        mode: str = "all",
        persist_file: bool = True,
    ) -> dict[str, Any]:
        """Run YOLOv8 detection on uploaded image bytes and save an annotated result.

        mode:
          - "all": runs both 4-class and 19-class underwater models with overlap suppression
          - "items": runs only the 4-class underwater model
          - "debris": runs only the 19-class marine debris model
          - "coco": runs the general-purpose pretrained COCO YOLOv8n model (webcam demo)
        persist_file:
          - True: saves a uniquely named result JPEG (for uploads & history)
          - False: overwrites a single live_latest.jpg (prevents disk bloat during webcam detection)
        """
        if self.model is None:
            raise ModelNotLoadedError("YOLOv8 model is not loaded.")

        selected_mode = mode if mode in ALLOWED_MODES else "all"
        if selected_mode == "coco" and self.coco_model is None:
            raise ModelNotLoadedError("COCO webcam model is not loaded.")

        image = decode_image(image_bytes)
        height, width = image.shape[:2]
        annotated = image.copy()
        primary_count = len(_names_list(self.model))
        kept_dets: list[dict[str, Any]] = []

        try:
            with self._predict_lock:
                if selected_mode == "coco":
                    assert self.coco_model is not None
                    coco_dets = self._run_model(
                        model=self.coco_model,
                        image=image,
                        imgsz=self.coco_imgsz,
                        conf=conf,
                        id_offset=0,
                        color_for_class=lambda _cid: COCO_BOX_COLOR,
                    )
                    face_dets = self._run_face_detector(image=image, conf=conf)
                    kept_dets = merge_coco_and_face_detections(coco_dets, face_dets)
                else:
                    primary_dets: list[dict[str, Any]] = []
                    debris_dets: list[dict[str, Any]] = []

                    if selected_mode in {"all", "items"}:
                        primary_dets = self._run_model(
                            model=self.model,
                            image=image,
                            imgsz=self.imgsz,
                            conf=conf,
                            id_offset=0,
                            color_for_class=lambda cid: PRIMARY_BOX_COLORS.get(cid, (0, 255, 100)),
                        )
                    if selected_mode in {"all", "debris"} and self.debris_model is not None:
                        debris_dets = self._run_model(
                            model=self.debris_model,
                            image=image,
                            imgsz=self.debris_imgsz,
                            conf=conf,
                            id_offset=primary_count,
                            color_for_class=lambda _cid: DEBRIS_BOX_COLOR,
                        )

                    if selected_mode == "all":
                        debris_dets = suppress_debris_overlaps(primary_dets, debris_dets)

                    kept_dets = primary_dets + debris_dets

            # Highest confidence first so UI / history reads cleanly.
            kept_dets.sort(key=lambda d: d["confidence"], reverse=True)

            # Draw only kept (non-suppressed) detections onto the annotated image.
            detections: list[dict[str, Any]] = []
            for det in kept_dets:
                prefix = det.get("_label_prefix", det["class_name"])
                label = f"{prefix} {det['confidence'] * 100:.0f}%"
                _draw_detection(annotated, det["bbox"], label, det["_color"])
                detections.append(
                    {
                        "class_id": det["class_id"],
                        "class_name": det["class_name"],
                        "confidence": det["confidence"],
                        "bbox": det["bbox"],
                    }
                )

            output_filename = (
                f"{sanitize_stem(filename)}_{uuid4().hex[:8]}_result.jpg"
                if persist_file
                else "live_latest.jpg"
            )
            output_path = self.results_dir / output_filename

            self.results_dir.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(output_path), annotated):
                raise InferenceError("Could not save the annotated image.")

            return {
                "filename": Path(filename).name if filename else "upload",
                "image_width": width,
                "image_height": height,
                "confidence_threshold": conf,
                "device": self.device_label,
                "detection_count": len(detections),
                "detections": detections,
                "annotated_image_filename": output_filename,
                "annotated_image_url": f"/results/{output_filename}",
            }

        except (InvalidImageError, ModelNotLoadedError, InferenceError):
            raise
        except Exception as error:
            raise InferenceError(f"YOLOv8 inference failed: {error}") from error
