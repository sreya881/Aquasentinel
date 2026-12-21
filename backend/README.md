# AquaSentinel Backend (FastAPI + YOLOv8)

This folder contains a beginner-friendly Python FastAPI backend that runs YOLOv8 inference using the existing `best.pt` model. It replaces the Tkinter file picker from `aquasentinel_live_demo.py` with HTTP endpoints while preserving the original demo script untouched.

> **Current scope:** This backend only performs YOLOv8 image detection on uploaded images. Live camera streaming, underwater sensor readings, and ESP32/Ethernet hardware communication are **not** implemented here.

## Folder Structure

```text
backend/
├── main.py                    # FastAPI app (/health, /detect, /history), CORS, /results static files
├── detector.py                # YOLOv8 model wrapper reused from aquasentinel_live_demo.py
├── database.py                # SQLite detection history helper (detections.db)
├── schemas.py                 # Pydantic JSON response models
├── requirements.txt           # Python dependencies
├── best.pt                    # Trained YOLOv8 weights
├── aquasentinel_live_demo.py  # Original Tkinter demo script (preserved untouched)
├── sample_images/             # Sample underwater images for testing
├── results/                   # Saved annotated detection outputs (served at /results/<file>)
└── tests/
    └── test_api.py            # Automated tests for /health, /detect, and /history
```

## Setup (optional virtual environment)

```powershell
cd backend
python -m pip install -r requirements.txt
```

## Run the Server

From the `backend` folder:

```powershell
uvicorn main:app --reload --port 8000
```

Or from the `Aquasentinel` project root:

```powershell
uvicorn backend.main:app --reload --port 8000
```

Interactive API docs will be available at:
- Swagger UI: `http://127.0.0.1:8000/docs`

## Endpoints

### `GET /health`
Checks whether the backend is running and `best.pt` is loaded.

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "best.pt",
  "device": "cpu",
  "classes": ["..."]
}
```

### `POST /detect`
Accepts an uploaded image (`multipart/form-data`, field name `file`) and an optional query parameter `conf` (`0.01`–`1.0`, default `0.25`).

Supported extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp` (max 20 MB).

Example with `curl`:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/detect" -F "file=@sample_images/image_216.jpg"
```

Returns JSON with `detections` (`class_id`, `class_name`, `confidence`, and `bbox` with `x1`, `y1`, `x2`, `y2`), image dimensions, `detection_count`, and `annotated_image_url` (for example `/results/image_216_a1b2c3d4_result.jpg`).

Uploads are read in 1 MB chunks (rejecting files over 20 MB early with HTTP `413`), and synchronous YOLOv8 inference runs in a worker thread (`run_in_threadpool`) guarded by a thread lock. Each detected object is saved to SQLite (`backend/detections.db`).

### `GET /history`
Retrieves stored detection records ordered from newest to oldest. Supports optional query parameters `limit` (`1`–`500`, default `50`) and `offset` (`>= 0`, default `0`).

```powershell
curl.exe "http://127.0.0.1:8000/history?limit=10"
```

### `GET /results/{filename}`
Serves the saved annotated `.jpg` image directly so the frontend can display it (for example `http://127.0.0.1:8000/results/<filename>`).

## Run Tests

From the `backend` folder:

```powershell
pytest -v
```
