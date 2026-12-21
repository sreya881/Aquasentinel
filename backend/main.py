"""FastAPI backend for AquaSentinel image-based YOLOv8 marine debris detection.

This service currently handles:
- GET /health  -> backend and model availability check
- POST /detect -> YOLOv8 inference on an uploaded image
- GET /results/{filename} -> serves saved annotated detection images

It does NOT implement live camera streaming, sensor telemetry, or ESP32 communication.
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

if __package__:
    from .detector import (
        ALLOWED_EXTENSIONS,
        DEFAULT_CONFIDENCE,
        RESULTS_DIR,
        AquaSentinelDetector,
        InferenceError,
        InvalidImageError,
        ModelNotLoadedError,
    )
    from .schemas import DetectionResponse, HealthResponse
else:
    from detector import (
        ALLOWED_EXTENSIONS,
        DEFAULT_CONFIDENCE,
        RESULTS_DIR,
        AquaSentinelDetector,
        InferenceError,
        InvalidImageError,
        ModelNotLoadedError,
    )
    from schemas import DetectionResponse, HealthResponse

logger = logging.getLogger("aquasentinel.backend")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

# Single detector instance shared across requests.
detector = AquaSentinelDetector()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the YOLOv8 model once when the server starts."""
    if not detector.is_loaded:
        try:
            detector.load()
            logger.info(
                "Loaded YOLOv8 model %s on %s",
                detector.model_path,
                detector.device_label,
            )
        except Exception as error:
            logger.warning("Could not load YOLOv8 model at startup: %s", error)
    yield


app = FastAPI(
    title="AquaSentinel Detection API",
    description=(
        "FastAPI backend that runs YOLOv8 (best.pt) marine debris detection "
        "on uploaded images and serves annotated outputs."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# Allow the existing SvelteKit dev and preview servers to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure output folder exists before mounting static files.
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


def validate_upload(file: UploadFile, content: bytes) -> None:
    """Validate uploaded filename, extension, content type, and size."""
    filename = file.filename or ""
    extension = Path(filename).suffix.lower()

    if extension and extension not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{extension}'. Allowed: {allowed}.",
        )

    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{file.content_type}'. Please upload an image file.",
        )

    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds the maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Check whether the backend is running and best.pt is loaded."""
    return HealthResponse(
        status="ok" if detector.is_loaded else "degraded",
        model_loaded=detector.is_loaded,
        model_name=detector.model_path.name,
        device=detector.device_label,
        classes=detector.class_names,
    )


@app.post("/detect", response_model=DetectionResponse, tags=["Detection"])
async def detect_objects(
    file: UploadFile = File(..., description="Image file to analyze with YOLOv8."),
    conf: float = Query(
        default=DEFAULT_CONFIDENCE,
        ge=0.01,
        le=1.0,
        description="Minimum confidence threshold for detections (default 0.25).",
    ),
) -> DetectionResponse:
    """Run YOLOv8 marine debris detection on an uploaded image."""
    content = await file.read()
    validate_upload(file, content)

    try:
        output = detector.detect_bytes(
            image_bytes=content,
            filename=file.filename or "upload.jpg",
            conf=conf,
        )
        return DetectionResponse(**output)
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except ModelNotLoadedError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except InferenceError as error:
        logger.exception("Detection failed for %s", file.filename)
        raise HTTPException(status_code=500, detail=str(error)) from error
