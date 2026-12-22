"""Unit tests for the AquaSentinel FastAPI backend."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main as backend_main  # noqa: E402
from database import DetectionHistoryDB  # noqa: E402
from detector import InferenceError, RESULTS_DIR  # noqa: E402

SAMPLE_IMAGES_DIR = BACKEND_DIR / "sample_images"


def make_encoded_image(ext: str, size: int = 128) -> bytes:
    """Create a valid encoded image in memory for the requested format."""
    image = np.zeros((size, size, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(ext, image)
    assert ok, f"Failed to encode image as {ext}"
    return encoded.tobytes()


@pytest.fixture(scope="module")
def client():
    """Provide a TestClient with the real YOLOv8 model loaded via lifespan."""
    with TestClient(backend_main.app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def isolated_history_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Give every test a fresh temporary SQLite database."""
    test_db = DetectionHistoryDB(db_path=tmp_path / "test_detections.db")
    test_db.init_db()
    monkeypatch.setattr(backend_main, "history_db", test_db)
    return test_db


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
    assert data["confidence_threshold"] == 0.5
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
    encoded = make_encoded_image(".png", size=320)

    response = client.post(
        "/detect",
        files={"file": ("blank.png", encoded, "image/png")},
    )
    assert response.status_code == 200

    data = response.json()
    assert data["image_width"] == 320
    assert data["image_height"] == 320
    assert data["detection_count"] == len(data["detections"])

    created_files.append(RESULTS_DIR / data["annotated_image_filename"])


@pytest.mark.parametrize(
    ("ext", "content_type"),
    [
        (".jpeg", "image/jpeg"),
        (".png", "image/png"),
        (".bmp", "image/bmp"),
        (".webp", "image/webp"),
    ],
)
def test_detect_supported_image_formats(
    client: TestClient,
    created_files: list[Path],
    ext: str,
    content_type: str,
):
    encoded = make_encoded_image(ext, size=96)
    response = client.post(
        "/detect",
        files={"file": (f"sample{ext}", encoded, content_type)},
    )
    assert response.status_code == 200

    data = response.json()
    assert data["filename"] == f"sample{ext}"
    assert data["image_width"] == 96
    assert data["image_height"] == 96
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


def test_detect_rejects_file_over_size_limit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(backend_main, "MAX_UPLOAD_BYTES", 1024)
    monkeypatch.setattr(backend_main, "UPLOAD_CHUNK_SIZE", 256)

    oversized = b"x" * 2048
    response = client.post(
        "/detect",
        files={"file": ("huge.jpg", oversized, "image/jpeg")},
    )
    assert response.status_code == 413
    assert "exceeds" in response.json()["detail"].lower()


def test_chunked_reader_stops_early_when_limit_exceeded(monkeypatch: pytest.MonkeyPatch):
    """Verify read_upload_in_chunks stops reading once MAX_UPLOAD_BYTES is passed."""
    monkeypatch.setattr(backend_main, "MAX_UPLOAD_BYTES", 10)
    monkeypatch.setattr(backend_main, "UPLOAD_CHUNK_SIZE", 4)

    class FakeUploadFile:
        def __init__(self) -> None:
            self.reads = 0
            self.closed = False

        async def read(self, _size: int = -1) -> bytes:
            self.reads += 1
            return b"abcd"  # 4 bytes per chunk; would be infinite if not stopped

        async def close(self) -> None:
            self.closed = True

    fake_file = FakeUploadFile()

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(backend_main.read_upload_in_chunks(fake_file))  # type: ignore[arg-type]

    assert exc_info.value.status_code == 413
    assert fake_file.reads == 3  # 4 + 4 + 4 = 12 > 10
    assert fake_file.closed is True


@pytest.mark.parametrize("conf", [0.01, 1.0])
def test_detect_accepts_confidence_boundaries(
    client: TestClient, created_files: list[Path], conf: float
):
    encoded = make_encoded_image(".jpg", size=64)
    response = client.post(
        f"/detect?conf={conf}",
        files={"file": ("boundary.jpg", encoded, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["confidence_threshold"] == conf
    created_files.append(RESULTS_DIR / data["annotated_image_filename"])


@pytest.mark.parametrize("conf", [-0.1, 0.0, 1.5])
def test_detect_rejects_invalid_confidence(client: TestClient, conf: float):
    response = client.post(
        f"/detect?conf={conf}",
        files={"file": ("sample.jpg", b"fake", "image/jpeg")},
    )
    assert response.status_code == 422


def test_detect_returns_503_when_model_missing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(backend_main.detector, "model", None)

    encoded = make_encoded_image(".jpg", size=64)
    response = client.post(
        "/detect",
        files={"file": ("test.jpg", encoded, "image/jpeg")},
    )
    assert response.status_code == 503
    assert "not loaded" in response.json()["detail"].lower()


def test_detect_returns_500_on_inference_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def failing_detect(*_args, **_kwargs):
        raise InferenceError("Simulated inference crash")

    monkeypatch.setattr(backend_main.detector, "detect_bytes", failing_detect)

    encoded = make_encoded_image(".jpg", size=64)
    response = client.post(
        "/detect",
        files={"file": ("test.jpg", encoded, "image/jpeg")},
    )
    assert response.status_code == 500
    assert "Simulated inference crash" in response.json()["detail"]
    # Failed inference must not create fake history rows.
    assert client.get("/history").json()["total"] == 0


def test_detect_multiple_requests_produce_unique_outputs(
    client: TestClient, created_files: list[Path]
):
    sample_images = sorted(SAMPLE_IMAGES_DIR.glob("*.jpg"))[:2]
    assert len(sample_images) >= 2

    def send_image(path: Path):
        return client.post(
            "/detect",
            files={"file": (path.name, path.read_bytes(), "image/jpeg")},
        )

    # Run identical and distinct uploads across multiple threads.
    paths = [sample_images[0], sample_images[0], sample_images[1]]
    with ThreadPoolExecutor(max_workers=3) as pool:
        responses = list(pool.map(send_image, paths))

    output_filenames = set()
    for response in responses:
        assert response.status_code == 200
        data = response.json()
        output_filenames.add(data["annotated_image_filename"])
        created_files.append(RESULTS_DIR / data["annotated_image_filename"])

    assert len(output_filenames) == 3


def test_history_empty_initially(client: TestClient):
    response = client.get("/history")
    assert response.status_code == 200

    data = response.json()
    assert data["total"] == 0
    assert data["records"] == []
    assert data["limit"] == 50
    assert data["offset"] == 0


def test_history_records_detections_and_supports_pagination(
    client: TestClient, created_files: list[Path]
):
    phone_sample = Path(
        r"A:\AquaSentinel_Training\test\images\fadilah_Phone1400003_jpg.rf.43601b2d1c9b1ae64e405808040412f0.jpg"
    )
    sample_path = (
        phone_sample if phone_sample.exists() else sorted(SAMPLE_IMAGES_DIR.glob("*.jpg"))[0]
    )
    detect_response = client.post(
        "/detect",
        files={"file": (sample_path.name, sample_path.read_bytes(), "image/jpeg")},
    )
    assert detect_response.status_code == 200
    detect_data = detect_response.json()
    created_files.append(RESULTS_DIR / detect_data["annotated_image_filename"])

    assert detect_data["detection_count"] > 0

    history_response = client.get("/history")
    assert history_response.status_code == 200
    history_data = history_response.json()

    assert history_data["total"] == detect_data["detection_count"]
    assert len(history_data["records"]) == detect_data["detection_count"]

    first_record = history_data["records"][0]
    assert isinstance(first_record["id"], int)
    assert first_record["timestamp"]
    assert first_record["image_filename"] == sample_path.name
    assert first_record["annotated_image_filename"] == detect_data["annotated_image_filename"]
    assert 0.0 <= first_record["confidence"] <= 1.0
    assert first_record["object_name"] in {
        d["class_name"] for d in detect_data["detections"]
    }

    # Verify pagination parameters.
    page_response = client.get("/history?limit=1&offset=1")
    assert page_response.status_code == 200
    page_data = page_response.json()
    assert page_data["total"] == detect_data["detection_count"]
    assert page_data["limit"] == 1
    assert page_data["offset"] == 1
    assert len(page_data["records"]) == min(1, max(0, detect_data["detection_count"] - 1))


def test_history_does_not_store_fake_rows_for_blank_image(
    client: TestClient, created_files: list[Path]
):
    encoded = make_encoded_image(".png", size=128)
    response = client.post(
        "/detect",
        files={"file": ("blank_history.png", encoded, "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    created_files.append(RESULTS_DIR / data["annotated_image_filename"])

    assert data["detection_count"] == 0
    history_data = client.get("/history").json()
    assert history_data["total"] == 0
    assert history_data["records"] == []


@pytest.mark.parametrize("query", ["limit=0", "limit=501", "offset=-1"])
def test_history_rejects_invalid_pagination(client: TestClient, query: str):
    response = client.get(f"/history?{query}")
    assert response.status_code == 422


def test_health_reports_models_modes_and_default_confidence(client: TestClient):
    data = client.get("/health").json()
    assert data["default_confidence"] == 0.5
    assert "all" in data["modes"]
    assert "items" in data["modes"]
    assert "debris" in data["modes"]
    assert "coco" in data["modes"]
    assert data["models"]["items_4class"]["loaded"] is True
    assert data["models"]["debris_19class"]["loaded"] is True
    assert data["models"]["webcam_coco"]["loaded"] is True
    assert data["models"]["webcam_face"]["loaded"] is True


def test_merge_coco_and_face_detections_deduplicates_and_keeps_face_only():
    from detector import merge_coco_and_face_detections

    # 1. Single face inside a COCO person box -> keep only COCO person (no duplicate)
    coco = [{"class_id": 0, "class_name": "person", "confidence": 0.88, "bbox": {"x1": 100.0, "y1": 50.0, "x2": 300.0, "y2": 450.0}}]
    face_inside = [{"class_id": 0, "class_name": "person", "confidence": 0.94, "bbox": {"x1": 160.0, "y1": 70.0, "x2": 230.0, "y2": 150.0}}]
    merged = merge_coco_and_face_detections(coco, face_inside)
    assert len(merged) == 1
    assert merged[0]["confidence"] == 0.88

    # 2. Close-up face with NO COCO person -> keep face mapped as `person`
    face_only = [{"class_id": 0, "class_name": "person", "confidence": 0.91, "bbox": {"x1": 20.0, "y1": 20.0, "x2": 200.0, "y2": 220.0}}]
    merged2 = merge_coco_and_face_detections([], face_only)
    assert len(merged2) == 1
    assert merged2[0]["class_name"] == "person"
    assert merged2[0]["confidence"] == 0.91

    # 3. Two faces inside ONE merged COCO person box -> expose each face separately as `person`
    two_faces = [
        {"class_id": 0, "class_name": "person", "confidence": 0.92, "bbox": {"x1": 120.0, "y1": 70.0, "x2": 180.0, "y2": 140.0}},
        {"class_id": 0, "class_name": "person", "confidence": 0.89, "bbox": {"x1": 210.0, "y1": 75.0, "x2": 270.0, "y2": 145.0}},
    ]
    merged3 = merge_coco_and_face_detections(coco, two_faces)
    assert len(merged3) == 2
    assert all(d["class_name"] == "person" for d in merged3)


def test_suppress_debris_overlaps_removes_conflicting_generic_box():
    from detector import suppress_debris_overlaps

    primary = [
        {"class_name": "phone", "confidence": 0.81, "bbox": {"x1": 10.0, "y1": 10.0, "x2": 100.0, "y2": 100.0}}
    ]
    debris = [
        # Overlapping generic box -> must be suppressed
        {"class_name": "Plastic_Debris", "confidence": 0.76, "bbox": {"x1": 12.0, "y1": 12.0, "x2": 98.0, "y2": 98.0}},
        # Separate genuine object -> must be preserved
        {"class_name": "Bottle", "confidence": 0.65, "bbox": {"x1": 200.0, "y1": 200.0, "x2": 260.0, "y2": 320.0}},
    ]
    kept = suppress_debris_overlaps(primary, debris)
    assert [d["class_name"] for d in kept] == ["Bottle"]
