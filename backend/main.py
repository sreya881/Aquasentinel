"""FastAPI backend for AquaSentinel image-based YOLOv8 marine debris detection.

This service currently handles:
- GET /health  -> backend and model availability check
- POST /detect -> YOLOv8 inference on an uploaded image (chunked upload + worker thread)
- GET /history -> SQLite-backed detection history (newest first)
- GET /results/{filename} -> serves saved annotated detection images

It does NOT implement live camera streaming, sensor telemetry, or ESP32 communication.
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

if __package__:
    from .database import DetectionHistoryDB
    from .detector import (
        ALLOWED_EXTENSIONS,
        DEFAULT_CONFIDENCE,
        RESULTS_DIR,
        AquaSentinelDetector,
        InferenceError,
        InvalidImageError,
        ModelNotLoadedError,
    )
    from .schemas import DetectionResponse, HealthResponse, HistoryResponse
else:
    from database import DetectionHistoryDB
    from detector import (
        ALLOWED_EXTENSIONS,
        DEFAULT_CONFIDENCE,
        RESULTS_DIR,
        AquaSentinelDetector,
        InferenceError,
        InvalidImageError,
        ModelNotLoadedError,
    )
    from schemas import DetectionResponse, HealthResponse, HistoryResponse

logger = logging.getLogger("aquasentinel.backend")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB chunks

# Single detector and SQLite history database instances shared across requests.
detector = AquaSentinelDetector()
history_db = DetectionHistoryDB()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite storage and load the YOLOv8 model once on startup."""
    history_db.init_db()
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


def validate_upload_metadata(file: UploadFile) -> None:
    """Validate uploaded filename extension and content type before reading bytes."""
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


async def read_upload_in_chunks(file: UploadFile) -> bytes:
    """Read an uploaded file in chunks while enforcing MAX_UPLOAD_BYTES."""
    chunks: list[bytes] = []
    total_bytes = 0

    try:
        while True:
            chunk = await file.read(UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        "Image exceeds the maximum allowed size of "
                        f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
                    ),
                )
            chunks.append(chunk)
    finally:
        await file.close()

    if total_bytes == 0:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    return b"".join(chunks)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Check whether the backend is running and report all configured models and modes."""
    return HealthResponse(
        status="ok" if detector.is_loaded else "degraded",
        model_loaded=detector.is_loaded,
        model_name=detector.model_path.name,
        device=detector.device_label,
        classes=detector.class_names,
        default_confidence=DEFAULT_CONFIDENCE,
        modes=detector.available_modes,
        models={k: v for k, v in detector.models_info().items()},
    )


@app.get("/history", response_model=HistoryResponse, tags=["Detection"])
def get_detection_history(
    limit: int = Query(
        default=50,
        ge=1,
        le=500,
        description="Maximum number of records to return (default 50).",
    ),
    offset: int = Query(
        default=0,
        ge=0,
        description="Number of newest records to skip (default 0).",
    ),
) -> HistoryResponse:
    """Return previous YOLOv8 detection records from SQLite (newest first)."""
    total = history_db.count()
    records = history_db.get_history(limit=limit, offset=offset)
    return HistoryResponse(total=total, limit=limit, offset=offset, records=records)


@app.post("/detect", response_model=DetectionResponse, tags=["Detection"])
async def detect_objects(
    file: UploadFile = File(..., description="Image file to analyze with YOLOv8."),
    conf: float = Query(
        default=DEFAULT_CONFIDENCE,
        ge=0.01,
        le=1.0,
        description="Minimum confidence threshold for detections (default 0.25).",
    ),
    mode: str = Query(
        default="all",
        pattern="^(all|items|debris|coco)$",
        description="Which models to run: 'all' (23 underwater), 'items' (4 underwater), 'debris' (19 underwater), or 'coco' (general-purpose pretrained webcam demo).",
    ),
    save_history: bool = Query(
        default=True,
        description="Whether to persist unique result images and SQLite history rows (set false for live webcam frames).",
    ),
) -> DetectionResponse:
    """Run YOLOv8 detection on an uploaded image (both 4-class and 19-class debris models by default)."""
    validate_upload_metadata(file)
    content = await read_upload_in_chunks(file)

    try:
        # Run synchronous YOLOv8 inference in a worker thread so the event loop stays responsive.
        output = await run_in_threadpool(
            detector.detect_bytes,
            image_bytes=content,
            filename=file.filename or "upload.jpg",
            conf=conf,
            mode=mode,
            persist_file=save_history,
        )
        if save_history:
            await run_in_threadpool(
                history_db.record_detections,
                image_filename=output["filename"],
                detections=output["detections"],
                annotated_image_filename=output["annotated_image_filename"],
            )
        return DetectionResponse(**output)
    except InvalidImageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except ModelNotLoadedError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except InferenceError as error:
        logger.exception("Detection failed for %s", file.filename)
        raise HTTPException(status_code=500, detail=str(error)) from error
