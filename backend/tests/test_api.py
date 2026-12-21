"""Unit tests for the AquaSentinel FastAPI backend."""

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main as backend_main  # noqa: E402
from detector import InferenceError, RESULTS_DIR  # noqa: E402

SAMPLE_IMAGES_DIR = BACKEND_DIR / "sample_images"


@pytest.fixture(scope="module")
def client():
    """Provide a TestClient with the real YOLOv8 model loaded via lifespan."""
    with TestClient(backend_main.app) as test_client:
        yield test_client


@pytest.fixture()
def created_files():
    """Track and clean up annotated images generated during a test."""
    paths: list[Path] = []
    yield paths
    for path in paths:
        if path.exists():
            path.unlink()


def test_health_endpoint(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_name"] == "best.pt"
    assert data["device"] in {"cpu", "cuda:0"}
    assert isinstance(data["classes"], list)
    assert len(data["classes"]) > 0


def test_health_when_model_not_loaded(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(backend_main.detector, "model", None)

    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "degraded"
    assert data["model_loaded"] is False
    assert data["classes"] == []


def test_detect_real_sample_image(client: TestClient, created_files: list[Path]):
    sample_images = sorted(SAMPLE_IMAGES_DIR.glob("*.jpg"))
    assert sample_images, "Expected sample images in backend/sample_images/"
    sample_path = sample_images[0]

    with sample_path.open("rb") as img_file:
        response = client.post(
            "/detect",
            files={"file": (sample_path.name, img_file, "image/jpeg")},
        )

    assert response.status_code == 200
    data = response.json()

    assert data["filename"] == sample_path.name
    assert data["image_width"] > 0
    assert data["image_height"] > 0
    assert data["confidence_threshold"] == 0.25
    assert data["detection_count"] == len(data["detections"])
    assert data["annotated_image_url"].startswith("/results/")

    for detection in data["detections"]:
        assert isinstance(detection["class_id"], int)
        assert isinstance(detection["class_name"], str)
        assert 0.0 <= detection["confidence"] <= 1.0
        bbox = detection["bbox"]
        assert bbox["x2"] >= bbox["x1"]
        assert bbox["y2"] >= bbox["y1"]

    saved_path = RESULTS_DIR / data["annotated_image_filename"]
    created_files.append(saved_path)
    assert saved_path.exists()

    # Verify the annotated image is accessible over HTTP for the frontend.
    image_response = client.get(data["annotated_image_url"])
    assert image_response.status_code == 200
    assert image_response.headers["content-type"] == "image/jpeg"
    assert len(image_response.content) > 0


def test_detect_synthetic_blank_image(client: TestClient, created_files: list[Path]):
    blank = np.zeros((320, 320, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", blank)
    assert ok

    response = client.post(
        "/detect",
        files={"file": ("blank.png", encoded.tobytes(), "image/png")},
    )
    assert response.status_code == 200

    data = response.json()
    assert data["image_width"] == 320
    assert data["image_height"] == 320
    assert data["detection_count"] == len(data["detections"])

    created_files.append(RESULTS_DIR / data["annotated_image_filename"])


def test_detect_rejects_unsupported_extension(client: TestClient):
    response = client.post(
        "/detect",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert response.status_code == 400
    assert "Unsupported" in response.json()["detail"]


def test_detect_rejects_empty_file(client: TestClient):
    response = client.post(
        "/detect",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_detect_rejects_corrupted_image_bytes(client: TestClient):
    response = client.post(
        "/detect",
        files={"file": ("corrupt.jpg", b"not-actually-an-image", "image/jpeg")},
    )
    assert response.status_code == 400
    assert "decode" in response.json()["detail"].lower()


def test_detect_rejects_invalid_confidence(client: TestClient):
    response = client.post(
        "/detect?conf=1.5",
        files={"file": ("sample.jpg", b"fake", "image/jpeg")},
    )
    assert response.status_code == 422


def test_detect_returns_503_when_model_missing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(backend_main.detector, "model", None)

    blank = np.zeros((64, 64, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", blank)
    assert ok

    response = client.post(
        "/detect",
        files={"file": ("test.jpg", encoded.tobytes(), "image/jpeg")},
    )
    assert response.status_code == 503
    assert "not loaded" in response.json()["detail"].lower()


def test_detect_returns_500_on_inference_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def failing_detect(*_args, **_kwargs):
        raise InferenceError("Simulated inference crash")

    monkeypatch.setattr(backend_main.detector, "detect_bytes", failing_detect)

    blank = np.zeros((64, 64, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", blank)
    assert ok

    response = client.post(
        "/detect",
        files={"file": ("test.jpg", encoded.tobytes(), "image/jpeg")},
    )
    assert response.status_code == 500
    assert "Simulated inference crash" in response.json()["detail"]
