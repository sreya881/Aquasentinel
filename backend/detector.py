"""YOLOv8 inference helper supporting AquaSentinel's 4-class and 19-class debris models."""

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
# Primary 4-class model (phone, jewelry, glasses, human_body).
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best.pt"
MODEL_PATH = Path(os.getenv("AQUASENTINEL_MODEL_PATH") or str(DEFAULT_MODEL_PATH))
# Secondary 19-class debris model (enabled automatically unless overridden off).
DEBRIS_MODEL_PATH = Path(os.getenv("AQUASENTINEL_DEBRIS_MODEL_PATH") or str(BACKUP_MODEL_PATH))
DUAL_MODEL_ENABLED = (
    os.getenv("AQUASENTINEL_DUAL_MODEL", "1").strip().lower() not in {"0", "false", "no"}
    and MODEL_PATH.resolve() != DEBRIS_MODEL_PATH.resolve()
)
RESULTS_DIR = BASE_DIR / "results"

DEFAULT_IMAGE_SIZE = int(os.getenv("AQUASENTINEL_IMGSZ") or "416")
DEBRIS_IMAGE_SIZE = int(os.getenv("AQUASENTINEL_DEBRIS_IMGSZ") or "640")
DEFAULT_CONFIDENCE = 0.25
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_MODES = {"all", "items", "debris"}

# Distinct BGR box colors: primary 4-class (bright cyan/green/gold/red), debris 19-class (orange).
PRIMARY_BOX_COLORS = {
    0: (255, 200, 0),   # phone (cyan-blue)
    1: (0, 215, 255),   # jewelry (gold)
    2: (100, 255, 80),  # glasses (bright green)
    3: (60, 80, 255),   # human_body (coral-red)
}
DEBRIS_BOX_COLOR = (0, 140, 255)  # marine debris (amber-orange)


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


def _draw_detection(
    canvas: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str,
    color: tuple[int, int, int],
) -> None:
    """Draw a clean, legible bounding box and label pill onto the canvas."""
    h, w = canvas.shape[:2]
    pt1 = (max(0, min(w - 1, int(round(x1)))), max(0, min(h - 1, int(round(y1)))))
    pt2 = (max(0, min(w - 1, int(round(x2)))), max(0, min(h - 1, int(round(y2)))))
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
    """Wraps the 4-class personal/human model and optional 19-class marine debris model."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        debris_model_path: Path = DEBRIS_MODEL_PATH,
        results_dir: Path = RESULTS_DIR,
        imgsz: int = DEFAULT_IMAGE_SIZE,
        debris_imgsz: int = DEBRIS_IMAGE_SIZE,
        enable_dual_model: bool = DUAL_MODEL_ENABLED,
    ) -> None:
        self.model_path = Path(model_path)
        self.debris_model_path = Path(debris_model_path)
        self.results_dir = Path(results_dir)
        self.imgsz = imgsz
        self.debris_imgsz = debris_imgsz
        self.enable_dual_model = enable_dual_model
        self.device: int | str = 0 if torch.cuda.is_available() else "cpu"
        self.model: YOLO | None = None
        self.debris_model: YOLO | None = None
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

    def load(self) -> None:
        """Load the primary 4-class model and (if enabled and present) the 19-class debris model."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        self.model = YOLO(str(self.model_path))

        if self.enable_dual_model and self.debris_model_path.exists():
            self.debris_model = YOLO(str(self.debris_model_path))
        else:
            self.debris_model = None

    def _run_model(
        self,
        model: YOLO,
        image: np.ndarray,
        imgsz: int,
        conf: float,
        id_offset: int,
        color_for_class,
        annotated: np.ndarray,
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

                label = f"{class_name} {confidence * 100:.0f}%"
                _draw_detection(annotated, x1, y1, x2, y2, label, color_for_class(raw_cls))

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
          - "all": runs both 4-class and 19-class debris models (default, 23 classes)
          - "items": runs only the 4-class model (phone, jewelry, glasses, human_body)
          - "debris": runs only the 19-class marine debris model
        persist_file:
          - True: saves a uniquely named result JPEG (for uploads & history)
          - False: overwrites a single live_latest.jpg (prevents disk bloat during webcam detection)
        """
        if self.model is None:
            raise ModelNotLoadedError("YOLOv8 model is not loaded.")

        selected_mode = mode if mode in ALLOWED_MODES else "all"
        image = decode_image(image_bytes)
        height, width = image.shape[:2]
        annotated = image.copy()
        detections: list[dict[str, Any]] = []
        primary_count = len(_names_list(self.model))

        try:
            with self._predict_lock:
                if selected_mode in {"all", "items"}:
                    detections.extend(
                        self._run_model(
                            model=self.model,
                            image=image,
                            imgsz=self.imgsz,
                            conf=conf,
                            id_offset=0,
                            color_for_class=lambda cid: PRIMARY_BOX_COLORS.get(cid, (0, 255, 100)),
                            annotated=annotated,
                        )
                    )
                if selected_mode in {"all", "debris"} and self.debris_model is not None:
                    detections.extend(
                        self._run_model(
                            model=self.debris_model,
                            image=image,
                            imgsz=self.debris_imgsz,
                            conf=conf,
                            id_offset=primary_count,
                            color_for_class=lambda _cid: DEBRIS_BOX_COLOR,
                            annotated=annotated,
                        )
                    )

            # Highest confidence first so UI / history reads cleanly.
            detections.sort(key=lambda d: d["confidence"], reverse=True)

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
