"""Pydantic response models for the AquaSentinel detection API."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(description="Overall backend status: 'ok' or 'degraded'.")
    model_loaded: bool = Field(description="Whether the YOLOv8 model is loaded and ready.")
    model_name: str = Field(description="Filename of the YOLOv8 weights file.")
    device: str = Field(description="Inference device ('cuda:0' or 'cpu').")
    classes: list[str] = Field(
        default_factory=list,
        description="Object class names supported by the loaded model.",
    )


class BoundingBox(BaseModel):
    x1: float = Field(description="Left pixel coordinate.")
    y1: float = Field(description="Top pixel coordinate.")
    x2: float = Field(description="Right pixel coordinate.")
    y2: float = Field(description="Bottom pixel coordinate.")


class Detection(BaseModel):
    class_id: int = Field(description="Numeric class ID predicted by YOLOv8.")
    class_name: str = Field(description="Human-readable object label.")
    confidence: float = Field(ge=0.0, le=1.0, description="Detection confidence (0 to 1).")
    bbox: BoundingBox = Field(description="Bounding box coordinates in pixels.")


class DetectionResponse(BaseModel):
    filename: str = Field(description="Original uploaded image filename.")
    image_width: int = Field(description="Uploaded image width in pixels.")
    image_height: int = Field(description="Uploaded image height in pixels.")
    confidence_threshold: float = Field(description="Confidence threshold used for inference.")
    device: str = Field(description="Device used to run inference.")
    detection_count: int = Field(description="Total number of detected objects.")
    detections: list[Detection] = Field(description="List of detected objects.")
    annotated_image_filename: str = Field(description="Filename of the saved annotated image.")
    annotated_image_url: str = Field(
        description="Relative URL where the frontend can load the annotated image."
    )


class HistoryRecord(BaseModel):
    id: int = Field(description="Unique database record ID.")
    timestamp: str = Field(description="UTC ISO-8601 timestamp when the detection was logged.")
    object_name: str = Field(description="Detected object class name.")
    confidence: float = Field(ge=0.0, le=1.0, description="Detection confidence (0 to 1).")
    image_filename: str = Field(description="Original uploaded image filename.")
    annotated_image_filename: str | None = Field(
        default=None,
        description="Saved annotated image filename served under /results/.",
    )


class HistoryResponse(BaseModel):
    total: int = Field(description="Total number of stored detection records.")
    limit: int = Field(description="Maximum records returned in this response.")
    offset: int = Field(description="Number of newest records skipped.")
    records: list[HistoryRecord] = Field(description="Stored detection records (newest first).")

