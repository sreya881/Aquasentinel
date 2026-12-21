"""YOLOv8 inference helper reused from aquasentinel_live_demo.py (without Tkinter)."""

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
# Original 19-class backup preserved untouched at backend/best.pt.
BACKUP_MODEL_PATH = BASE_DIR / "best.pt"
# Active default: trained 3-class YOLOv8n model (phone, jewelry, glasses).
DEFAULT_MODEL_PATH = Path(r"A:\AquaSentinel_Training\runs\baseline_yolov8n\weights\best.pt")
MODEL_PATH = Path(os.getenv("AQUASENTINEL_MODEL_PATH") or str(DEFAULT_MODEL_PATH))
RESULTS_DIR = BASE_DIR / "results"

DEFAULT_IMAGE_SIZE = int(os.getenv("AQUASENTINEL_IMGSZ") or "416")
DEFAULT_CONFIDENCE = 0.25
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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


class AquaSentinelDetector:
    """Wraps the trained YOLOv8 model for HTTP-based marine debris detection."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        results_dir: Path = RESULTS_DIR,
        imgsz: int = DEFAULT_IMAGE_SIZE,
    ) -> None:
        self.model_path = Path(model_path)
        self.results_dir = Path(results_dir)
        self.imgsz = imgsz
        self.device: int | str = 0 if torch.cuda.is_available() else "cpu"
        self.model: YOLO | None = None
        # Guard shared model.predict() calls when multiple requests run in worker threads.
        self._predict_lock = threading.Lock()

        self.results_dir.mkdir(parents=True, exist_ok=True)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def device_label(self) -> str:
        return f"cuda:{self.device}" if isinstance(self.device, int) else self.device

    @property
    def class_names(self) -> list[str]:
        if self.model is None or not hasattr(self.model, "names"):
            return []
        names = self.model.names
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names.keys())]
        return [str(n) for n in names]

    def load(self) -> None:
        """Load best.pt from disk into memory."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        self.model = YOLO(str(self.model_path))

    def detect_bytes(
        self,
        image_bytes: bytes,
        filename: str,
        conf: float = DEFAULT_CONFIDENCE,
    ) -> dict[str, Any]:
        """Run YOLOv8 detection on uploaded image bytes and save an annotated result."""
        if self.model is None:
            raise ModelNotLoadedError("YOLOv8 model is not loaded.")

        image = decode_image(image_bytes)
        height, width = image.shape[:2]

        try:
            # Same prediction settings as aquasentinel_live_demo.py
            with self._predict_lock:
                results = self.model.predict(
                    source=image,
                    imgsz=self.imgsz,
                    conf=conf,
                    device=self.device,
                    verbose=False,
                )

            if not results:
                raise InferenceError("Model returned no results.")

            result = results[0]
            annotated = result.plot()

            output_filename = f"{sanitize_stem(filename)}_{uuid4().hex[:8]}_result.jpg"
            output_path = self.results_dir / output_filename

            self.results_dir.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(output_path), annotated):
                raise InferenceError("Could not save the annotated image.")

            detections: list[dict[str, Any]] = []
            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls.item())
                    confidence = float(box.conf.item())
                    class_name = str(result.names[class_id])
                    x1, y1, x2, y2 = (round(float(coord), 2) for coord in box.xyxy[0].tolist())

                    detections.append(
                        {
                            "class_id": class_id,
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
