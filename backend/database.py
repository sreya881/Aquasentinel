"""SQLite storage for AquaSentinel detection history.

Uses Python's built-in sqlite3 module so no extra packages are needed.
"""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "detections.db"


class DetectionHistoryDB:
    """Stores and retrieves YOLOv8 detection records in a SQLite database."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.db_path))
        connection.row_factory = sqlite3.Row
        return connection

    def init_db(self) -> None:
        """Create the detections table if it does not already exist."""
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    object_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    image_filename TEXT NOT NULL,
                    annotated_image_filename TEXT
                )
                """
            )
            connection.commit()

    def record_detections(
        self,
        image_filename: str,
        detections: list[dict[str, Any]],
        annotated_image_filename: str | None = None,
        timestamp: str | None = None,
    ) -> int:
        """Insert one row per detected object. Returns the number of rows inserted."""
        if not detections:
            return 0

        self.init_db()
        recorded_at = timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")
        safe_filename = Path(image_filename).name if image_filename else "upload"

        rows = [
            (
                recorded_at,
                str(det["class_name"]),
                float(det["confidence"]),
                safe_filename,
                annotated_image_filename,
            )
            for det in detections
        ]

        with self._connect() as connection:
            connection.executemany(
                """
                INSERT INTO detections (
                    timestamp,
                    object_name,
                    confidence,
                    image_filename,
                    annotated_image_filename
                ) VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
            connection.commit()

        return len(rows)

    def count(self) -> int:
        """Return total number of stored detection rows."""
        self.init_db()
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS total FROM detections").fetchone()
        return int(row["total"]) if row is not None else 0

    def get_history(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        """Return stored detection records ordered from newest to oldest."""
        self.init_db()
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    id,
                    timestamp,
                    object_name,
                    confidence,
                    image_filename,
                    annotated_image_filename
                FROM detections
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()

        return [
            {
                "id": int(row["id"]),
                "timestamp": str(row["timestamp"]),
                "object_name": str(row["object_name"]),
                "confidence": float(row["confidence"]),
                "image_filename": str(row["image_filename"]),
                "annotated_image_filename": row["annotated_image_filename"],
            }
            for row in rows
        ]
